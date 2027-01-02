# KTransformers：SOSP '25 论文版 vs 当前代码（CPU-GPU 调度与专家计算）

本文对照 SOSP '25 论文 *KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models* 与当前工作树（`a165075`）的实现，**只覆盖 CPU-GPU 调度与专家（expert）执行两条线**，不展开 CPU kernel 微架构（AMX tile 布局、cache 分块、AVX-512 指令选择等）的细节。

引用格式为 `路径:行号`，路径相对仓库根目录。

---

## 0. 论文版基线（用于对照）

| 维度 | 论文中的做法 |
|---|---|
| 专家划分 | shared experts 固定在 GPU，routed experts 全部在 CPU；无 shared expert 的模型靠离线 popularity profiling 选热专家上 GPU（Fiddler 式） |
| CPU-GPU 同步 | `cudaLaunchHostFunc` 包住 submit / sync 两个 barrier，使整条 decode 路径落入**单个 CUDA Graph**，decode 提速 ≤1.23× |
| CPU 内并行 | NUMA-aware **张量并行**：每个 expert 的权重按行/列切到各 socket，本地算完做轻量 reduce-scatter，双路 ≤1.63× |
| 重叠策略 | **Expert Deferral**：第 k 层只算 immediate experts，deferred experts 的输出推迟到第 k+2 层经残差合并；DeepSeek-V3 固定 **5 immediate + 3 deferred**；启发式 = 刚好打满 CPU 且至少保留 2 个 immediate |
| 适用阶段 | Deferral **仅用于 decode**，prefill 因为专家覆盖率接近 100% 会让访存翻倍，故不启用 |
| 系统载体 | HuggingFace Transformers + **YAML 模块注入框架**（`FusedMoE` / `FlashInferMLA` / `MarlinLinear`，`n_deferred_experts: 6`） |
| 场景假设 | 低并发本地部署，batch = 1 |

---

## 1. 总览：七处主要差异

| # | 维度 | 论文版 | 当前代码 |
|---|---|---|---|
| 1 | 系统载体 | 自带 YAML 注入框架 + `local_chat` | 纯算子库 `kt-kernel` + kvcache-ai 的 SGLang fork；老框架整体进 `archive/` |
| 2 | 专家划分 | shared on GPU / routed on CPU（静态） | GPU 可承载**任意 routed expert 子集**，带 4 种放置策略 + 运行时动态更新 |
| 3 | Deferral | 固定 5+3，写死在模型适配里 | 每层参数 `max_deferred_experts_per_token`，按路由分数保护 top-(k−d)，双槽缓冲 + `incremental` 合并 |
| 4 | 同步机制 | 单一 CUDA 路径 | CUDA/ROCm/MUSA/MACA shim + Ascend NPU 专用回调订阅线程与多处同步降级；图捕获由 SGLang 驱动 |
| 5 | NUMA TP | 按 socket 切 + reduce-scatter | `WorkerPoolConfig` 显式 subpool/NUMA 映射；非均分切分；merge 在 numa0 聚合 |
| 6 | prefill 策略 | 单一 hybrid 路径 | 新增 layerwise GPU prefill，按 token 阈值切换 |
| 7 | 训练 | 不涉及 | 新增 SFT/LoRA 全路径（归属 KT-FT 论文），调度形态与推理不同 |

---

## 2. 差异一：系统载体从"注入框架"变成"被 SGLang 调用的算子库"

论文第 5 节的 YAML 注入框架（`match` / `replace`、`FusedMoE`、`FlashInferMLA`、`MarlinLinear`）在当前主线已不存在，整体移入 `archive/`：

- `archive/ktransformers/optimize/optimize_rules/` 下仍保留 38 份注入规则（如 `DeepSeek-V3-Chat-multi-gpu-marlin.yaml`、`npu/DeepSeek-V3-Chat-300IA2-npu-serve.yaml`）
- `archive/ktransformers/local_chat.py`、`archive/csrc/custom_marlin/`、`archive/csrc/balance_serve/` 同属旧栈

当前主线对外只暴露两个符号：

- `kt-kernel/python/__init__.py:61-62` 导出 `KTMoEWrapper`、`generate_gpu_experts_masks`
- 工厂实现 `kt-kernel/python/experts.py:75-266`，`mode ∈ {inference, sft}`，推理 method 列表见 `:33-50`

SGLang 侧通过实例方法 `submit_forward` / `sync_forward` / `forward`（`kt-kernel/python/experts_base.py:739,844,890`）与静态方法 `set_capture_batch_sizes` / `clear_buffer_cache`（`kt-kernel/python/experts.py:269-300`）驱动 CPU 专家。CLI 本身就是 SGLang 启动器的包装：

```
kt-kernel/python/cli/utils/tuna_engine.py:114-148
  sys.executable, "-m", "sglang.launch_server", ...
  "--kt-cpuinfer", "--kt-threadpool-count", "--kt-method", "--kt-num-gpu-experts",
  "--kt-gpu-prefill-token-threshold"
```

依赖的是 fork 而非上游 SGLang（`kt-kernel/python/cli/utils/sglang_checker.py:287-294`，靠探测 `--kt-gpu-prefill-token-threshold` 判定）。

**调度语义上的直接后果**：论文假设 batch=1 的本地单请求，当前运行在 SGLang 的 continuous batching / chunked prefill 之下，`KExpertsCPUBuffer` 需要按 batch size 维护多组固定地址缓冲（`kt-kernel/python/experts_base.py:223-292`），而不是单一形状。

---

## 3. 差异二：GPU 专家从"shared experts"扩展为"可调度的 routed expert 子集"

### 3.1 kt-kernel 内部：mask 退化为"CPU 跳过表"

`gpu_experts_mask` 是 CPU 侧的排除表，不含任何 GPU 专家执行或结果合并逻辑：

- 构造：`kt-kernel/python/experts_base.py:438-450`（pinned bool tensor + `num_gpu_experts` 计数）
- 下传给各后端 `MOEConfig`：`kt-kernel/python/utils/amx.py:424,539,874`、`utils/moe_kernel.py:147,262`、`utils/llamafile.py:209`
- C++ 语义定义：`kt-kernel/operators/common.hpp:241-258`

```cpp
inline bool should_skip_expert(int64_t expert_id) const {
  return expert_id < 0 || expert_id >= expert_num || (gpu_experts_mask && gpu_experts_mask[expert_id]);
}
```

消费点分两类：**加载期跳过**（GPU 专家不在 CPU 上展开/量化，省内存，如 `operators/avx2/rawint4-moe.hpp:376`、`avx2/mxfp4-moe.hpp:824`）与**前向期跳过路由条目**（`operators/llamafile/moe.hpp:468,643,733,881`、`operators/moe_kernel/moe.hpp:461,492,643`）。

也就是说：kt-kernel 返回的是**部分和**，GPU 专家与 shared experts 的计算、以及两路相加，都在 SGLang fork 侧完成。论文图 5 中那条"CPU 控制线程推队列 + 同时启动 GPU shared expert kernel"的主循环，现在归调用方所有。

### 3.2 放置策略与运行时更新（论文没有的部分）

论文只有"离线 profiling 选热专家"。当前提供了一整套放置与动态调整参数（`kt-kernel/README.md:498-559`、`doc/en/kt-kernel/experts-sched-Tutorial.md:129-141`）：

| 参数 | 作用 |
|---|---|
| `--kt-num-gpu-experts` / `--kt-gpu-experts-ratio` | 每层 GPU 专家数 / 全局比例（后者覆盖前者） |
| `--kt-expert-placement-strategy` | `uniform`（默认）/ `frequency` / `front-loading` / `random` |
| `--init-expert-location` | `frequency` 策略所需的激活统计 `.pt` |
| `--kt-enable-dynamic-expert-update` | **prefill 期按真实路由统计重分布 GPU 专家** |
| `--record-kt-gpu-expert-distribution`、`--expert-distribution-recorder-mode` | 分布记录（`stat` / `stat_approx` / `per_pass` / `per_token`） |

官方给出的收益（Qwen3-Next-80B-A3B-FP8，4×4090，TP=4，ShareGPT，`doc/en/kt-kernel/experts-sched-Tutorial.md:178-190`）：GPU 专家比例 10%–50% 区间，dynamic-expert-update 相对 uniform 把吞吐从 56.6→70.2、60.3→74.7、66.8→81.0 tokens/s；比例 ≥80% 时 `frequency` 反超。

注意仓库内的边界：

- `generate_gpu_experts_masks`（`kt-kernel/python/experts_base.py:162-213`）只做"给定 `activation_freq` 取全局 top-k"，**采集 `activation_freq` 的代码不在本仓库**，除单测外无调用者。
- `_gpu_experts_mask_gpu` 与注释提到的 `mask_cpu_expert_ids`（`kt-kernel/python/experts_base.py:448-450`）在本仓库无实现，是留给 SGLang 侧的占位。
- 没有 EPLB。`physical_to_logical_map` 是**加载期**的物理槽位→逻辑专家重映射（支持 EP 下的重排/冗余放置），不是动态均衡：`operators/moe_kernel/moe.hpp:239,245`，permutation 校验 `operators/moe-sft-tp.hpp:249-258`。

---

## 4. 差异三：Expert Deferral 的工程化落地

论文给的是机制与一个定死的配置（DS-3 BF16 defer 3 / 量化 defer 6）。代码把它参数化，并补上了论文没写的缓冲与合并细节。

### 4.1 配置入口

- 构造参数 `max_deferred_experts_per_token`，默认 0 = 关闭：`kt-kernel/python/experts_base.py:454-458`
- CLI：`--kt-max-deferred-experts-per-token`，README 建议 1–4，5–7 会有可感知精度损失（`kt-kernel/README.md:505,538-541`）

### 4.2 immediate / deferred 的切分规则

`select_deferred_experts`（`kt-kernel/python/experts_base.py:501-529`）按**路由分数**保护 top-`protected_k = k − d`，其余置 −1 走延迟队列。与论文"top-2 为 immediate"的描述一致，但保护数由参数反推而非固定。

实现上有一处值得注意：保护标记是按 **expert id** 打到 `protected_flag`（`:520-524`），即某个 expert 只要在**任一 token** 上进了保护集，它在本层所有 token 上都算 immediate。这保证了同一专家的权重只被遍历一次，但也意味着实际延迟的专家数可能少于 `d`。

### 4.3 跨层流水的三件支撑

1. **双槽输出缓冲**：`current_slot = layer_idx % buffer_depth`，`buffer_depth = 2`（`:571-572`、`:227`）。immediate 结果写 `output_cpu[current_slot]`，deferred 结果写 `output_cpu[next_slot]`（`:819`），即交给下一层去收。
2. **`incremental` 合并**：下一层的 immediate 任务带上 `incremental = _layer_has_pending_deferred[layer_idx - 1]`（`:632 / :709 / :784`），C++ 侧 `merge_results(qlen, output, incremental)` 在累加各 NUMA 分片之前先把 output 里已有的上层延迟结果读回来加上：`operators/amx/moe_base.hpp:764-791`、`operators/avx2/moe_base.hpp:615-623`、`operators/moe_kernel/moe.hpp:744-755`。这正是论文公式里 `R^def_{k-1}(I_{k-1})` 项的落地方式。
3. **允许任务挂起的 sync**：`TaskQueue::sync(allow_n_pending)` 把"等队列排空"放宽成"等到剩 ≤ N 个"（`kt-kernel/cpu_backend/task_queue.cpp:53-65`），Python 侧传 `allow_pending = 1 if 本层有 deferred else 0`（`kt-kernel/python/experts_base.py:867`、`:736-737`）。没有这一条，延迟任务就无法跨层存活。

### 4.4 与论文表述不一致 / 需要留意的点

- **prefill 不做 deferral 这件事，仓库内没有阶段判定**。唯一的运行时关闭是"内容判定"——本层没有任何被延迟的专家就不发第二个任务（`:663-665`、`:721-723`）；CUDA 主路径 `submit_forward` 连这步都省了，只判 `deferred_ids is not None`（`:810`）。因此论文所说"仅 decode 启用"只能由调用方（SGLang fork）通过 `max_deferred_experts_per_token` 或按阶段构造 wrapper 来保证，**本仓库无对应证据**。
- `_layer_has_pending_deferred` 是 `BaseMoEWrapper` 的**类级字典**（`:387`），按 `layer_idx` 索引。多模型实例或多 TP rank 共存于同一进程时，这是共享状态。
- 论文"最后一层不延迟"的约束在本仓库内也看不到，同样依赖调用方配置。

---

## 5. 差异四：CPU-GPU 同步机制的多后端扩展

### 5.1 核心机制未变

`cudaLaunchHostFunc` 仍是 submit/sync 的实现基础：`kt-kernel/cpu_backend/cpuinfer.h:89-98`（submit）与 `:116-123`（sync，内部 `task_queue_->sync(allow_n_pending)`，`:106-109`）。decode 一层的时序是：

```
D2H 填 pinned 槽 → submit_with_cuda_stream(immediate)        experts_base.py:807
                 → [可选] submit_with_cuda_stream(deferred)  experts_base.py:825
GPU 侧 attention / shared experts ...
                 → sync_with_cuda_stream(stream, allow_pending)  experts_base.py:886
                 → output_gpu[cur].copy_(output_cpu[cur])         experts_base.py:841
```

两个 host func 与中间的 GPU kernel 同处一条 stream，因此整层仍可被录进一张图。

### 5.2 图捕获的职责转移

kt-kernel 自己**不捕获图**，只做三件配合：

1. 为待捕获的 batch size 预分配**地址恒定**的 pinned buffer：`set_capture_batch_sizes` → `KExpertsCPUBuffer.capture_bs`（`experts_base.py:913-926`），命中即复用（`:241-242,288-291`）。地址恒定是硬要求，因为已入队的 task / 已录制的 host callback 持有裸指针（`:228-232`，`_qlen_cache` 就是为此单独常驻）。
2. 捕获期禁止 `torch.cuda.synchronize()`：`:151-159`，并通过 `sglang.srt.model_executor.runner.get_is_capture_mode` 二次确认（`:113-124`）。
3. 提供捕获专用入口 `copy_inputs_to_cpu_buffers`（`:600-607`）与 `run_pinned_forward_sync`（`:682-737`，供 host callback 内调用，禁止再嵌套 stream callback）。

### 5.3 非 CUDA 后端

- **ROCm / MUSA / MACA**：纯宏 shim，调度语义与 CUDA 相同（`cpu_backend/vendors/hip.h:76`、`musa.h:58`、`maca.h:64`）。
- **Ascend NPU**：语义差异最大。`aclrtLaunchCallback` 必须有订阅线程跑 `aclrtProcessReport`，否则回调**静默不触发**（`cpu_backend/vendors/ascend_npu.h:11-23,51-56`，订阅线程 `cpu_backend/ascend_callback_worker.cpp:30-55,120-128`）。因 NO_BLOCK 回调的触发时刻不可被 host 观测，**NPU 上 immediate task 改为同步提交**，并在提交前等 D2H 完成：`experts_base.py:777-782`；`sync_forward` 同样改成 `_wait_device` + host 端 `cpu_infer.sync()`（`:878-884`）。另有 `KT_FORCE_SYNC_SUBMIT` / `KT_EXTERNAL_NPU_REPORT_SUBSCRIBER` 两个降级开关（`:73-86`）。
- **SYCL XMX**：唯一真正把 routed expert 跑在设备（Intel GPU）上的后端，强制单 NUMA executor（`operators/sycl/gptq_int4_xmx-moe.hpp:18-27`），kernel 经 `sycl::event` 串链（`gptq_int4_xmx-prefill.hpp:36-37`），自带 host/device 两级 pipeline trace（`gptq_int4_xmx-profile.hpp:21-55`，`KT_SYCL_XMX_TRACE`）。它仍挂在 CPU 的 `TP_MOE` 框架下，NUMA 分发可开关（`gptq_int4_xmx-moe.hpp:600-631`）。

---

## 6. 差异五：NUMA 张量并行的实现形态

论文描述为"按 socket 切权重 + reduce-scatter"。代码里是两级线程池 + 一次集中合并：

- 池结构：`cpu_backend/worker_pool.h:72-103`（`InNumaPool`，NUMA 内 work-stealing）、`:105-130`（`NumaJobDistributor`，`std::barrier` + per-NUMA 条件变量）、`:132-167`（`WorkerPool`）
- 入口：`cpu_backend/worker_pool.cpp:496-498`（`get_subpool` / `dispense_backend`），`do_numa_job` 有"调用者承担本地 job 并忙等"与"全部 notify"两种实现（`:366-385` / `:387-395`）
- TP 前向：`operators/moe-tp.hpp:212-216` —— `do_numa_job` 广播到各 NUMA 算本地分片，随后 `merge_results(qlen, output, incremental)` 把 `local_output_numa[1..n]` 累加到 `local_output_numa[0]` 再写回 bf16 输出（`operators/amx/moe_base.hpp:780-790`），属**集中归约**而非对称 reduce-scatter
- 切分约束：`intermediate_size` 必须能被 TP 数整除（`operators/moe-tp.hpp:68-73,119-132`）；llamafile 后端走非均分切分路径（`:76-118`）
- 配置可显式指定 NUMA 节点而非默认 `0..n-1`：`kt-kernel/python/experts_base.py:334-350`（`numa_nodes` → `subpool_numa_map`，线程数按余数均摊）

一个易误读点：`WorkerPool::do_work_stealing_job` 只在 **numa 0** 上跑（`cpu_backend/worker_pool.cpp:500-506`），跨 NUMA 并行必须显式走 `dispense_backend()->do_numa_job(...)`。

---

## 7. 差异六：prefill 阶段新增策略开关

论文只有一条 hybrid prefill 路径。当前对 native 后端（`FP8` / `RAWINT4`）增加了阈值切换（`kt-kernel/README.md:543-546`）：

- token 数 ≤ `--kt-gpu-prefill-token-threshold`（默认 4096）：hybrid CPU+GPU prefill，不额外占显存，但随长度退化
- token 数 > 阈值：**layerwise GPU prefill**，长序列扩展性更好，代价是多占约一个 MoE 层的显存（Kimi-K2-Thinking ≈9GB，MiniMax-M2.1 ≈3.6GB）
- `--kt-enable-dynamic-expert-update` 依赖该阈值：只有 prefill 长度 ≥ 阈值、走 layerwise 路径时才会采集路由统计并重分布 GPU 专家（`README.md:548-552`）

另外 `chunked_prefill_size` 在 kt-kernel 内不是调度特性，而是 C++ 输出缓冲的上界与硬校验（`experts_base.py:531-549` 抛错，对应 `operators/moe-tp.hpp:158-165` 的 `max_possible_qlen()` 分配）。

---

## 8. 差异七：训练路径（论文范围之外）

SFT/LoRA 全路径为新增，归属另一篇 KT-FT 预印本（`papers/kt-ft/ktransformers-finetune.pdf`）。调度形态与推理不同，关键点：

- **没有 deferral**：训练态是"整层一次 submit + 一次 sync"，`cpu_infer.sync()` 永远不带 `allow_n_pending`（`kt-kernel/python/sft/base.py:697-698`，backward 同形 `:749-750`）；异步拆分版见 `:768-806`、`:923-942`
- **推理态的 SFT 模型**才走 stream callback：`sft/base.py:880-883`、`:907-913`（H2D 后记 `torch.cuda.Event` 管理 buffer 生命周期）
- **GPU 专家划分方式不同**：不用 mask，而是 accelerate `device_map` 把前 N 个 expert 模块放 GPU、由 HF 原生模块计算（`sft/wrapper.py:253-260`），且多数方法强制 `num_gpu_experts == 0`（`:418-420,433-435,448-449,471`）
- `max_cache_depth` 是**前向激活缓存深度**而非流水深度（`sft/base.py:700-713,760-763`，默认 2 见 `sft/config.py:532-533`）
- C++ 侧 `MOE_SFT_TP` 的 forward/backward 同样是 `do_numa_job` 广播 + merge，并补了一次空 `do_numa_job` 作 barrier（`operators/moe-sft-tp.hpp:1057-1074,1651-1657`）

---

## 9. 小结

论文的三根支柱在当前代码中**都还在**，但承载方式变了：

1. `cudaLaunchHostFunc` 式的 submit/sync 仍是 CPU-GPU 重叠的基础，但"单图捕获"的主导权交给了 SGLang，kt-kernel 退到"保证 pinned 地址恒定 + 捕获期不同步"的配合角色。
2. Expert Deferral 从一个写死的模型配置变成按层参数，并补齐了双槽缓冲、`incremental` 归约、`sync(allow_n_pending)` 三件支撑；但"仅 decode 启用""末层不延迟"这两条论文约束在本仓库内没有强制点，依赖调用方。
3. 专家划分从"shared/routed 二分"扩展为"GPU 可承载任意 routed 子集 + 四种放置策略 + prefill 期动态重分布"，kt-kernel 内只保留 `should_skip_expert` 这一侧的跳过语义，合并逻辑外移。

若后续要在本仓库内复现论文的 decode 实验，需要注意两处落差：`activation_freq` 采集与 GPU 专家执行/合并都不在本仓库，必须配套 kvcache-ai 的 SGLang fork（`third_party/sglang`，当前为未检出的空 submodule）。
