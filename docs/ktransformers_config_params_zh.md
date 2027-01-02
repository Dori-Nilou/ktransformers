# KTransformers（`v0.7.3`）默认配置参数说明（单卡 H20 × `Qwen3.5-122B-A10B`）

> **文档范围**：本文严格对应当前已拍板并写入 [`test_ktrans/configs/Qwen3.5-122B-A10B_H20_default_config.json`](../test_ktrans/configs/Qwen3.5-122B-A10B_H20_default_config.json) 的 **24 个配置参数**（由原基础参数指南与补充对齐清单合并精简而来）。  
> **硬件与软件基准**：单卡 NVIDIA H20（`95.577 GiB` VRAM）+ 双路 AMD EPYC 9K84（2 NUMA，容器 cgroup 配额 `94 vCPU`，`AVX512_BF16`），`sglang-kt==0.7.3` + `kt-kernel==0.7.3`，模型 `Qwen3.5-122B-A10B`（BF16，48 层 = 12 层 Full Attention + 36 层 GatedDeltaNet 线性注意力，每层 256 路由专家，Top-8）。

---

## 1. 两段式显存模型与口径 A 预算（理解权重参数的前提）

KTransformers 不像 FineMoE 那样用一个比例自动划专家缓存池，而是把单卡显存分成两段：

```text
|<------------------------ 单卡总显存（H20 ≈ 95.58 GiB） ----------------------->|
|<-------------- 总显存 × mem_fraction_static (0.85 ≈ 81.24 GiB) ->|<-- 余量 -->|
| ① 非路由常驻权重 | ② GPU 常驻路由专家  | ③ KV + 线性注意力状态池 | ④ 激活/图  |
|   ~12.29 GiB     | kt_num_gpu_experts  | 吃满静态剩余（受        | 1 - 0.85   |
| (固定在 GPU)     | 70 × 0.844 = 59.06G | max_total_tokens 封顶） | + Layerwise|
```

- **口径 A 权重显存账本（严格 `≤ 80%`，即 `≤ 76.462 GiB`）**：
  - 70 个每层常驻 GPU 路由专家：`70 × 48 × 18 MiB = 59.062 GiB`（`61.80%`）
  - 非路由常驻权重（含 Attention / LinearAttn / Shared Expert / Embed / LM Head / Vision）：`12.291 GiB`（`12.86%`）
  - Layerwise GPU Prefill 单层专家缓冲（触发 `B×P ≥ 16385` 时懒分配）：`4.500 GiB`（`4.71%`）
  - **合计**：**`75.853 GiB`（`79.36% ≤ 80%`）**。

---

## 2. Config JSON 全量参数详解（24 项）

### 2.1 权重、专家放置与延迟计算（6 项）

| Config 键名 | 默认值 | 含义与设计依据 |
| :--- | :--- | :--- |
| `kt_method` | `"BF16"` | CPU 侧专家的权重格式与计算后端。本机为双路 AMD EPYC（支持 `AVX512_BF16`，不支持 Intel AMX），使用原生 `BF16`。 |
| `kt_num_gpu_experts` | `70` | **每层**常驻 GPU 的路由专家个数（每 `+1` 增加 `0.844 GiB`）。设为 `70` 使含 Layerwise 单层缓冲在内的总权重严格卡在 `79.36% ≤ 80%`；遇 OOM 绝不降档。 |
| `kt_expert_placement_strategy` | `"frequency"` | 启动时如何挑选哪 70 个专家放 GPU：`frequency` 按离线激活频率优先把热门专家放 GPU。 |
| `init_expert_location` | `"Qwen3.5-122B-A10B/.../activation_stats.pt"` | `frequency` 策略依赖的离线专家激活统计文件路径（基于 `lmsys-chat-1m` 256 条 `max2048` 样本统计）。 |
| `kt_enable_dynamic_expert_update` | `false` | 是否在触发 Layerwise GPU Prefill 时动态替换 GPU 常驻专家。实测 `D=32` 场景下开启会拖慢端到端速度且破坏跨轮静态一致性，默认关闭。 |
| `kt_max_deferred_experts_per_token` | `0` | **跨层延迟专家数**（`defer`）：`0` 表示严格无损精确计算；设为 `2`（第二组消融）表示每 token 最多把 2 个低分专家延迟到下一层异步计算（属近似推理，仅在 `B ≥ 8` 有净 Decode 加速）。 |

### 2.2 CPU 线程池与 NUMA 绑定（3 项）

| Config 键名 | 默认值 | 含义与设计依据 |
| :--- | :--- | :--- |
| `kt_cpuinfer` | `80` | `kt-kernel` CPU 线程池总线程数。本机物理核 192，但容器 cgroup 硬限 `94 vCPU`，设为 `80`（每 NUMA 40 线程）可吃满双路 DDR5 带宽并避免抢核限流抖动。 |
| `kt_threadpool_count` | `2` | NUMA 子线程池个数。CPU 侧把每个专家的中间维度（`1024`）按 `2` 路切分并行计算。 |
| `kt_numa_nodes` | `[0, 1]` | 两个子线程池分别绑定的 NUMA 节点列表，利用双路内存通道。 |

### 2.3 Prefill 路径、不分块与同步调度（4 项）

| Config 键名 | 默认值 | 含义与设计依据 |
| :--- | :--- | :--- |
| `chunked_prefill_size` | `131072` | 单次 Prefill 允许处理的最大 token 数。设为 `131072` 覆盖全矩阵最大 `B×P = 8×16384`，等价关闭分块 Prefill，与 FineMoE 严格对齐。**避坑**：不可设 `-1`（`kt_ep_wrapper.py` 会直接按该值分配 `SharedStagingBuffer` 与 C++ 输出缓冲，`131072` 占 GPU `768 MiB`）。 |
| `max_prefill_tokens` | `131072` | SGLang 调度器单步允许打包的最大 Prefill token 总数。必须同步抬到 `131072`，否则 SGLang 隐式默认值 `16384` 会把 `B×P > 16384` 的请求静默拆成多步串行跑。 |
| `kt_gpu_prefill_token_threshold` | `16385` | Prefill 切换阈值（源码判定为 `num_tokens >= threshold`）。设为 `16385` 严格保证：`B×P ≤ 16384` 走 CPU+GPU 混合 Prefill；`B×P ≥ 32768`（`32K/64K/128K`）自动切入逐层全 GPU（Layerwise）Prefill。 |
| `disable_overlap_schedule` | `true` | 关闭 SGLang 的异步重叠调度（强制走同步 `event_loop_normal`）。既对齐 FineMoE 同步执行口径，又避免异步模式下流式 `t_1`（`TTFT`）被推迟 1 个 decode step。 |

### 2.4 显存池、KV Cache 与并发上限（3 项）

| Config 键名 | 默认值 | 含义与设计依据 |
| :--- | :--- | :--- |
| `mem_fraction_static` | `0.85` | 静态显存天花板 `= (GPU 权重 + KV Cache + 线性注意力状态池) / 总显存`。剩余 `15%`（`~14.3 GiB`）留给前向临时激活、CUDA Graph 及 Layerwise 单层 `4.5 GiB` 缓冲。 |
| `max_total_tokens` | `null` | KV Cache 池最大 token 容量。Config 中留空，由离线评测脚本 `ktrans.py` 按每个测试点的 `(B, P, D)` 自动计算最小安全容量（含余量），避免短序列预占过多静态显存。 |
| `max_running_requests` | `8` | 引擎最大并发请求数（在 `disable_radix_cache=true` 下直接决定 36 层 Mamba/GatedDeltaNet 状态池槽位数，每槽 `147.38 MiB`）。Config 保留通用上限 `8`；离线测试脚本按当前点动态覆盖为 `--max_running_requests $B`。 |

### 2.5 算子、缓存与评测模式开关（8 项）

| Config 键名 | 默认值 | 含义与设计依据 |
| :--- | :--- | :--- |
| `tp_size` | `1` | GPU 张量并行卡数，单卡 H20 固定为 `1`。 |
| `attention_backend` | `"triton"` | Attention 算子后端（官方 Qwen3.5 推荐配置，兼容 12 层 `head_dim=256` 全注意力 + 36 层线性注意力）。 |
| `disable_shared_experts_fusion` | `true` | 禁用 Shared Expert 与 Routed Experts 融合。KT 模式下 Routed Experts 要拆分到 CPU/GPU，此项必开。 |
| `disable_radix_cache` | `true` | 关闭 Radix Prefix Cache，防止离线评测跨样本或 warmup 后命中 KV 缓存导致 `TTFT` 失真。 |
| `disable_chunked_prefix_cache` | `true` | 与 `disable_radix_cache` 配套关闭分块前缀缓存，确保每次测量纯净冷启动。 |
| `enable_multimodal` | `false` | 纯文本评测跳过多模态请求处理分支与 VLM 显存折减（注：模型类仍会加载 `0.841 GiB` 视觉权重，已计入 12.291 GiB 非路由常驻显存）。 |
| `trust_remote_code` | `true` | 允许加载模型目录中的自定义配置/代码。 |
| `eval_mode` | `"offline"` | 评测脚本运行模式标识：使用进程内 `sglang.Engine` 离线同步调用，无 HTTP/SSE 服务端开销。 |
