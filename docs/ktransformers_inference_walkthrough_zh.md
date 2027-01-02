# KTransformers（`v0.7.3`）默认配置下的推理行为与源码导读

> **阅读目标**：用通俗直白的语言讲清楚——在当前最新默认配置（[`Qwen3.5-122B-A10B_H20_default_config.json`](../test_ktrans/configs/Qwen3.5-122B-A10B_H20_default_config.json)）下，一条请求从进入引擎到吐出每个 token，**Prefill 阶段、Decode 阶段、以及 `defer = 0` 和 `defer = 2` 到底是怎么跑的**，并附上精确的调用栈与源码行号，方便你直接跳进源码阅读。
>
> **源码根目录简称（下文引用均基于这两个目录）**：
> - `<sglang>` = `/dockerdata/lumine/pyenv/ktrans/lib/python3.12/site-packages/sglang`
> - `<kt>` = `/cfs_cloud_code/luminezhang/llm_infra/moe_offload/ktransformers/kt-kernel`

---

## 1. 先用大白话看懂整体分工

KTransformers 现在的推理是由**两个组件配合**完成的：
1. **SGLang（`sglang-kt`）管大局**：接收请求、凑批、管理显存和 KV Cache、算完 12 层普通注意力 + 36 层线性注意力 + Shared Expert + Router，以及算完放在 GPU 里的那 **70 个常驻专家**。
2. **`kt-kernel` 只干一件事**：每层剩下的 **186 个路由专家**放在主机内存（RAM）里，由 `kt-kernel` 用 **80 个 CPU 线程**（2 个 NUMA 节点各 40 线程）并行算完，再把结果拷回 GPU 和 GPU 那边的结果相加。

把默认配置里最影响执行路径的几个开关翻译成人话：
- `kt_num_gpu_experts = 70` + `kt_expert_placement_strategy = "frequency"`：每层挑历史上最常被选中的 70 个专家常驻 GPU，其余 186 个留 CPU 内存。
- `chunked_prefill_size = 131072` + `max_prefill_tokens = 131072`：只要整批总 token 数 `B × P ≤ 128K`，**Prefill 一次性算完，既不切块、也不拆批**。
- `kt_gpu_prefill_token_threshold = 16385`：Prefill 时如果总 token 数 `≤ 16384`，走**CPU+GPU 混合算**；如果 `≥ 16385`（比如 `32K/64K/128K`），自动改成**逐层把 CPU 专家临时搬进 GPU 一起算**。
- `disable_overlap_schedule = true`：调度器走最简单直观的**同步主循环**——算完一步、立刻把结果吐出来，再算下一步，不搞前后两步交叉。
- `kt_max_deferred_experts_per_token = 0`（或 `2`）：`0` 表示每层 CPU 专家必须算完才进下一层；`2` 表示允许每个 token 把 2 个得分最低的 CPU 专家推迟到下一层再合并结果。

---

## 2. 启动时做了哪些准备？

引擎初始化（`sgl.Engine(...)`）时会一次性把“人、地、缓冲区”都准备好：
1. **权重落位**：所有非路由权重（Embedding、Attention、线性注意力、Shared Expert、LM Head 等约 `12.29 GiB`）+ 每层 70 个热门专家（`59.06 GiB`）常驻 GPU；剩下 186 个专家按 2 个 NUMA 节点切分留在内存里，并启动 80 个常驻 CPU 工作线程。
2. **创建 3 块关键缓冲区**：
   - **GPU 中转区 `SharedStagingBuffer`**（`768 MiB`，全模型 48 层共用）：用来在把输入发给 CPU 前先拷一份出来，防止 GPU 算自己那 70 个专家时把原始输入改掉或互相卡住（`<sglang>/srt/layers/moe/kt_ep_wrapper.py:568-601, 5274`）。
   - **CPU 锁页双槽缓冲 `KExpertsCPUBuffer`**（分 `slot 0` 给偶数层、`slot 1` 给奇数层）：GPU 和 CPU 之间交换输入、专家编号、路由权重、输出都走这两块锁页内存，支持异步拷贝（`<kt>/python/experts_base.py:560-588`）。
   - **独立 CUDA 流 `_cpu_stream`**：专门用来挂 CPU 提交、等待和拷回操作，让它和 GPU 算常驻专家的“主流”真正并行（`<sglang>/srt/layers/moe/kt_ep_wrapper.py:5270-5271`）。
3. **录制 Decode CUDA Graph**：提前把当前 `batch_size = B` 的 Decode 前向整条录成一张静态图（含 48 层计算和 CPU 回调节点），正式 Decode 时直接重放，大幅减少 Python 调度开销。

---

## 3. Prefill 阶段怎么跑？（两条路径）

当一批 `B` 条、每条长 `P` 的请求进来后，调度器走同步主循环 `event_loop_normal`（`<sglang>/srt/managers/scheduler.py:1119-1144`），因为 `chunked_prefill_size` 和 `max_prefill_tokens` 都是 `131072`，全批 `B × P` 个 token **一次打包**进入 `ModelRunner.forward_extend`（`<sglang>/srt/model_executor/model_runner.py:2403-2441`，Prefill 走普通动态执行，不走 CUDA Graph）。

进入模型 48 层循环（`<sglang>/srt/models/qwen3_5.py:1156-1166`）：
- 每层先做 RMSNorm + 注意力计算（每 4 层里有 3 层走 `Qwen3_5GatedDeltaNet` 线性注意力，1 层走 `Qwen3_5AttentionDecoderLayer` 全注意力）；
- 然后进入 MoE 块 `Qwen2MoeSparseMoeBlock.forward`（`<sglang>/srt/models/qwen2_moe.py:304-336`）：先在 GPU 上算完 `shared_expert`，再过 Router 选出每个 token 的 Top-8 路由专家，最后把 `(hidden_states, topk_output)` 交给核心入口 **`KTEPWrapperMethod.apply`**（`<sglang>/srt/layers/moe/kt_ep_wrapper.py:5636`）。

在 `KTEPWrapperMethod.apply` 第 `5751` 行，引擎按当前总 token 数决定走哪条路：

### 路径 A：`B × P ≤ 16384` → CPU + GPU 混合计算（Hybrid Prefill）

当总 token 数小于 `16385` 时，执行下面 4 步（`<sglang>/srt/layers/moe/kt_ep_wrapper.py:5889-6008`）：

1. **派活给 CPU（不阻塞 GPU）**：
   - 主流先把当前层的输入 `x` 异步拷进 `SharedStagingBuffer`；
   - `_cpu_stream` 等拷贝完成后，调用 `submit_forward` 把输入、Top-8 专家 ID 和权重从 GPU 异步拷到 CPU 锁页内存，并往 `_cpu_stream` 上挂一个 `cudaLaunchHostFunc` 回调，通知 CPU 线程池开算（注：CPU 侧会自动跳过已在 GPU 上的那 70 个专家）。
2. **筛出 GPU 专家编号**：
   - 主流不傻等 CPU，立刻调用 `mask_and_remap_expert_ids`：把落在 CPU 的专家 ID 改成 `-1`，把落在 GPU 的专家 ID 映射成 `0..69` 的局部编号。
3. **GPU 并行算自己的 70 个常驻专家**：
   - 主流立刻调用 `self.gpu_method.apply(...)`（Triton FusedMoE）在 GPU 上算出常驻专家的部分和 `output`。**这一步和 CPU 线程池算剩下 186 个专家是同时进行的**。
4. **等 CPU 算完并汇总**：
   - `_cpu_stream` 上挂一个等待回调 `sync_with_cuda_stream`，等 CPU 算完后把结果 `output_cpu` 异步拷回 GPU，记录一个 CUDA Event；
   - 主流等这个 Event 完成，直接执行 `output = output + cpu_output`，最后在外部加上 `shared_output` 进入残差连接。

### 路径 B：`B × P ≥ 32768` → 逐层全 GPU 计算（Layerwise GPU Prefill）

当总 token 数达到或超过 `16385`（本实验里即 `32K / 64K / 128K` 的 6 个点），因为 token 太多、CPU 算力已经严重吃紧，引擎改走逐层全 GPU 路径（`<sglang>/srt/layers/moe/kt_ep_wrapper.py:5796-5887`）：

1. **首次触发懒分配 `4.5 GiB` 单层复用区**：调用 `_build_full_context(layer)` 创建全局唯一的 `SharedFullContext`（只占 1 个完整 MoE 层的显存，全模型 48 层轮流覆盖复用）。
2. **把当前层全部 256 个专家拼齐到 GPU**（`_prepare_weight_bf16`，`<sglang>/srt/layers/moe/kt_ep_wrapper.py:2526-2676`）：
   - 已在 GPU 的 70 个专家：直接 GPU 卡内高速拷贝到位；
   - 在内存里的 186 个专家：用双缓冲流水线（`copy_stream` + `post_stream`）一边从内存整理权重、一边通过 PCIe 拷到 GPU。
3. **256 个专家全在 GPU 上一次算完**：直接调 `ctx.gpu_method.apply(ctx.gpu_layer, dispatch_output)`，**完全绕过 CPU 专家计算**。因为不需要 CPU 算矩阵乘法，实测 `32K` 点 Prefill 吞吐从 `~1,900 tok/s` 直接跳升到 `3,300–3,580 tok/s`。
4. **动态换专家关闭**：因为默认 `kt_enable_dynamic_expert_update = false`，算完后跳过热专家替换，直接进入下一层并覆盖复用同一块 `4.5 GiB` 显存。

---

## 4. Decode 阶段怎么跑？（每生成 1 个新 token）

Prefill 吐出第 1 个 token 后，接下来生成第 `2..32` 个 token 全部进入 Decode 阶段。每步全批只有 `B` 个 token（`1/2/4/8`），远小于 `16385`，因此**永远走混合 CPU+GPU 路径**，而且比 Prefill 多了两项关键加速：

1. **整条 48 层走 CUDA Graph 重放**：
   - 在 `ModelRunner._forward_raw_with_context`（`<sglang>/srt/model_executor/model_runner.py:2589-2614`）中命中 `can_run_graph = True`，直接调用 `self.graph_runner.replay(...)`，一次性提交整步 48 层的 GPU kernel 和 CPU 回调，几乎没有 Python 逐层调度开销。
   - **为什么 CPU 计算也能录进 CUDA Graph？** 因为 `kt-kernel` 没有在 Python 里直接调函数阻塞等 CPU，而是通过 `cudaLaunchHostFunc`（`<kt>/cpu_backend/cpuinfer.h:89-123`）把“提交 CPU 任务”和“等待 CPU 完成”变成了 CUDA 流里的两个**主机回调节点**，它们可以原封不动地被录进 CUDA Graph 反复重放。
2. **Shared Expert 与 Routed Experts 双流并发**：
   - 在录制 CUDA Graph 时（`get_is_capture_mode() == True`），`Qwen2MoeSparseMoeBlock.forward` 会改走 `forward_normal_dual_stream`（`<sglang>/srt/models/qwen2_moe.py:289-323`）：
     - 主流算 `shared_expert`；
     - 辅助流 `alt_stream` 同时跑 `gate → topk → KTEPWrapperMethod.apply`（里面又分出 `_cpu_stream` 跑 CPU 专家、当前流跑 GPU 70 个专家）；
     - 也就是说，Decode 时 **Shared Expert（GPU）、70 个常驻专家（GPU）、186 个卸载专家（CPU 80 线程）三路尽量并行**。
3. **Decode 为什么主要是 CPU 瓶颈？**
   - 到了 `B=8`，每步 8 个 token × Top-8 最多要触发数十个不同的 CPU 专家，80 个 CPU 线程从双路内存读取几十个 `18 MiB` 的 BF16 专家权重需要约 `~100 ms`，远慢于 GPU 算 Attention 和 70 个常驻专家的时间——这就是为什么后面引入 `defer = 2` 来尝试掩盖这部分 CPU 等待。

---

## 5. `defer = 0` vs `defer = 2` 的精确行为对比

`kt_max_deferred_experts_per_token` 控制的是“本层没算完的 CPU 专家，要不要先记账推迟到下一层再合进来”。

### 5.1 `defer = 0`（默认，无损精确推理）

- **每层只向 CPU 提交 1 个任务**（`immediate_task`，包含本层所有命中的 CPU 专家），写到当前槽 `output_cpu[layer_idx % 2]`，`incremental = False`。
- **同步等待参数 `allow_pending = 0`**（`<kt>/python/experts_base.py:920, 939`）：
  - 意思是“CPU 任务队列里**必须剩下 0 个未完成任务**，GPU 才能往下走”。
- **结果**：第 `L` 层的 CPU 专家输出 100% 在第 `L` 层算完、拷回、并合入第 `L` 层残差流，数学上完全无损。

### 5.2 `defer = 2`（跨层延迟计算，近似加速）

先把源码里一个**非常容易误解的真实细节**说清楚：
> **代码并没有区分 Prefill 和 Decode！** 只要 `kt_max_deferred_experts_per_token = 2`，除了最后一层（第 47 层在 `kt_ep_wrapper.py:5243-5249` 被强制设为 `0`）外，第 `0..46` 层**只要走了 CPU 混合路径（包括混合 Prefill 和 Decode），都会执行拆分和延迟逻辑**；只有 `32K` Layerwise GPU Prefill 因为绕开了 CPU 路径才不受影响。

当 `defer = 2` 时，第 `L` 层（`0 ≤ L ≤ 46`）按以下 4 步接力执行（`<kt>/python/experts_base.py:501-589, 837-879, 919-941`）：

1. **按路由得分切分成“立刻算”和“延迟算”**（`select_deferred_experts`）：
   - 每个 token 选出的 8 个专家中，得分最高的 `8 - 2 = 6` 个被放进**保护集**；
   - **重要细节**：保护标记是**按专家 ID 全局打标**的（`protected_flag`）。也就是说，只要 batch 里有**任意一个 token** 把专家 #100 放进了前 6，那么本层所有选到专家 #100 的 token 都会立刻一起算它（避免同一份权重读两遍）；剩下的低分专家（每个 token 最多 2 个）才放进 `deferred_ids`。
2. **往 CPU 的先进先出队列连续塞 2 个任务**：
   - **任务 1（`immediate_task`）**：算第 `L` 层的“立刻算”专家，写入当前槽 `output_cpu[L % 2]`。如果上一层 `L-1` 有遗留的延迟任务，这里会设置 **`incremental = True`**——意思是“**不要清空这个槽，直接把结果累加（`+=`）到第 `L-1` 层刚才写在这里的延迟结果上**”！
   - **任务 2（`deferred_task`）**：算第 `L` 层的“延迟算”专家，写入**下一层的槽** `output_cpu[(L+1) % 2]`（`incremental = False`，覆盖写入）。
3. **半程放行：`allow_pending = 1`**（`<kt>/cpu_backend/task_queue.cpp:53-60`）：
   - 第 `L` 层调用 `sync_with_cuda_stream(..., allow_pending=1)`；
   - 意思是：“**只要队列里待完成任务数 `≤ 1`（也就是任务 1 已经算完，只剩任务 2 在后台算），GPU 就立刻把当前槽拷回 GPU，继续往前跑第 `L` 层收尾和第 `L+1` 层的 Attention / 线性注意力！**”
4. **跨层合流与最后一层收口**：
   - 当 GPU 跑到第 `L+1` 层的 MoE 时，因为队列是严格先进先出的，第 `L+1` 层的任务 1 会等第 `L` 层的任务 2 写完 `slot (L+1)%2` 后，再把自己的结果累加进去——于是**第 `L` 层延迟专家的输出就在第 `L+1` 层混进了残差流**（晚 1 层生效，因此是近似语义）；
   - 到了最后一层（第 47 层），`layer_max_deferred` 强制为 `0`，只交任务 1（吸收第 46 层的延迟结果），并用 `allow_pending = 0` 彻底等队列清空再进 LM Head。

```text
双槽接力示意图（defer = 2，以第 0 层 → 第 1 层为例）：

GPU 流:  [L0 Attn] ─▶ [L0 GPU 70专家] ─▶ 等任务1完(allow=1) ─▶ [L1 Attn] ─▶ [L1 GPU 70专家] ─▶ 等任务1完(allow=1)
                          │ 派发2任务            ▲ 取 slot0                     │ 派发2任务            ▲ 取 slot1
                          ▼                      │                              ▼                      │
CPU 队列:         [L0 immediate → slot0] ─▶ [L0 deferred → slot1] ──────▶ [L1 immediate += slot1] ─▶ [L1 deferred → slot0]
                                            └──── 和 L1 Attn + GPU专家 并行跑 ────┘
```

**这正好解释了我们的两组实测结果**：
- **`B = 1, 2` 开 `defer = 2` 反而慢 `6%~8%`**：小批时 CPU 活太轻，拆成两个任务 + 额外保护集筛选 + 队列管理的固定开销，大于掩盖掉的那一点点 CPU 时间；
- **`B = 8` 开 `defer = 2` 全线提速 `+2.5%`**：大批时 CPU 卸载耗时占大头，把第 `L` 层的延迟任务藏到第 `L+1` 层的 Attention + GPU 专家后面一起跑，省下的等待时间稳稳超过了调度开销；
- **混合 Prefill 的 `TTFT` 略慢 `+2%~5%`，而 `32K` Layerwise 几乎无差**：因为混合 Prefill 也会跑 `select_deferred_experts` 拆分，而 `32K` Layerwise 根本不走 CPU 路径。

---

## 6. 核心调用栈与源码阅读索引

### 6.1 端到端精简调用栈

```text
test_ktrans/bench_latency/latency_bench/methods/ktrans.py
 ├── load() -> sgl.Engine(**engine_kwargs)                                      [:347]
 └── timed_generate() -> engine.async_generate(..., stream=True)                [:135]
      ▼ (ZMQ IPC 到 SGLang Scheduler 子进程)
<sglang>/srt/managers/scheduler.py
 └── Scheduler.event_loop_normal()          # disable_overlap_schedule=True     [:1119]
      ├── get_next_batch_to_run()           # 打包全批 B×P（不分块）或 B 个 decode [:1929]
      └── run_batch(batch) -> TpModelWorker -> ModelRunner.forward()            [:2358]
           ▼
<sglang>/srt/model_executor/model_runner.py
 └── ModelRunner._forward_raw_with_context()                                    [:2581]
      ├── [Decode 命中图]  graph_runner.replay(forward_batch)                   [:2609]
      └── [Prefill 动态跑] forward_extend() -> model.forward()                  [:2403]
           ▼
<sglang>/srt/models/qwen3_5.py
 └── Qwen3_5ForCausalLM.forward()           # 循环 48 层                         [:1134]
      ├── Qwen3_5LinearDecoderLayer.forward()    (36 层 GatedDeltaNet)          [:594]
      └── Qwen3_5AttentionDecoderLayer.forward() (12 层 Full Attention)         [:937]
           └── self.mlp (Qwen2MoeSparseMoeBlock)
                ▼
<sglang>/srt/models/qwen2_moe.py
 └── Qwen2MoeSparseMoeBlock.forward()                                           [:304]
      ├── [Decode CUDA Graph] forward_normal_dual_stream() (shared ∥ routed)    [:289]
      └── [Prefill Eager]     _forward_shared_experts() -> _forward_router_experts() [:325]
           └── self.experts() -> KTEPWrapperMethod.apply()
                ▼
<sglang>/srt/layers/moe/kt_ep_wrapper.py
 └── KTEPWrapperMethod.apply()                                                  [:5636]
      ├── [B×P >= 16385] Layerwise GPU Prefill                                  [:5751, 5796]
      │    ├── _build_full_context() -> SharedFullContext.load() -> _prepare_weight_bf16() [:2526]
      │    └── ctx.gpu_method.apply()       # 256 个专家全在 GPU 算完             [:5838]
      └── [B×P < 16385 或 Decode] Hybrid CPU+GPU                                [:5889]
           ├── 1. staging_buffer.copy_(x) + _cpu_stream 异步调 submit_forward() [:5898-5911]
           ├── 2. mask_and_remap_expert_ids()   # 切出 GPU 70 个专家             [:5920]
           ├── 3. self.gpu_method.apply()       # 主流并行算 GPU 70 个专家       [:5980]
           └── 4. _cpu_stream 调 sync_forward() -> 主流 wait_event -> output + cpu_output [:5995-6008]
                ▼
<kt>/python/experts_base.py  ──▶  <kt>/cpu_backend/
 ├── BaseMoEWrapper.select_deferred_experts()   # defer>0 按打分切 immediate/deferred [:501]
 ├── BaseMoEWrapper.submit_forward()            # D2H + 挂 immediate/deferred 回调   [:793]
 ├── BaseMoEWrapper.sync_forward()              # 挂 sync(allow_pending=0/1) + H2D   [:897]
 ├── CPUInfer.submit_with_cuda_stream() / sync_with_cuda_stream() (cudaLaunchHostFunc) [cpuinfer.h:89, 116]
 └── TaskQueue::sync(allow_n_pending)           # 等待队列剩余任务 <= 0 或 1          [task_queue.cpp:53]
```

### 6.2 按主题快速读源码导航表

| 你想搞懂什么问题 | 直接打开这几个文件与行号 |
| :--- | :--- |
| 离线评测怎么传参、怎么计时、怎么防拆批 | `test_ktrans/bench_latency/latency_bench/methods/ktrans.py:135, 347` |
| 关闭 overlap 后每步怎么同步推进 | `<sglang>/srt/managers/scheduler.py:1119-1144` |
| Decode 什么时候走 CUDA Graph、Prefill 怎么走 Eager | `<sglang>/srt/model_executor/model_runner.py:2403-2441, 2581-2615` |
| Qwen3.5 混合线性注意力 + MoE 48 层怎么串联 | `<sglang>/srt/models/qwen3_5.py:594-639, 1134-1178`；`<sglang>/srt/models/qwen2_moe.py:289-336` |
| `16385` 阈值怎么切换 Hybrid 和 Layerwise GPU Prefill | `<sglang>/srt/layers/moe/kt_ep_wrapper.py:5751-5887`、`2526-2676` |
| Hybrid 路径里 CPU 流和 GPU 流怎么并行、最后怎么相加 | `<sglang>/srt/layers/moe/kt_ep_wrapper.py:5889-6008` |
| `defer = 0` vs `defer = 2` 怎么拆分、双槽接力、为什么最后一层关掉 | `<sglang>/srt/layers/moe/kt_ep_wrapper.py:5243-5249`；`<kt>/python/experts_base.py:501-589, 793-941` |
| `cudaLaunchHostFunc` 和 `allow_pending = 0/1` 底层怎么实现 | `<kt>/cpu_backend/cpuinfer.h:89-124`；`<kt>/cpu_backend/task_queue.cpp:42-65` |
