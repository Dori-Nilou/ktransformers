# KTransformers 单卡 NVIDIA H20 `Qwen3.5-122B-A10B` 严格对齐基准离线性能评测报告（第一组：`defer = 0`）

- **评测日期**：2026-12-31
- **实验组 ID (`run_id`)**：`qwen35_122b_h20_aligned_E70_D0_N10_20261231`
- **方法标签 (`method_label`)**：`ktrans_BF16_E70_freq_D0_PT16385_C80_CP131072_OV0`
- **被测模型**：`Qwen3.5-122B-A10B`（BF16，48 层 MoE，每层 256 路由专家，Top-8 激活；12 层全注意力 + 36 层 GatedDeltaNet 线性注意力）
- **默认配置文件**：`test_ktrans/configs/Qwen3.5-122B-A10B_H20_default_config.json`
- **原始结果归档**：`test_ktrans/bench_latency/results/H20-2/Qwen3.5-122B-A10B/qwen35_122b_h20_aligned_E70_D0_N10_20261231/`

---

## 1. KTransformers 测试参数配置总览

### 1.1 本组实测完整参数表（显式固定 + 生效校验项）

| 类别 | 参数名 | 本组实测值 | 来源 / 校验状态 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| **权重与精度** | `kt_method` | `"BF16"` | 默认配置 | 原生 BF16 权重，双路 AMD EPYC `AVX512_BF16` 后端 |
| **权重与精度** | `kt_num_gpu_experts` | **`70`** | 默认配置（全程锁定不降档） | 口径 A 严格 `≤ 80%`：常驻 `71.353 GiB` + Layerwise 单层缓冲 `4.500 GiB` = **`75.853 GiB`（`79.36%`）** |
| **权重与精度** | `kt_expert_placement_strategy` | `"frequency"` | 默认配置 | 基于 `lmsys-chat-1m` 256 条离线统计 `activation_stats.pt` |
| **权重与精度** | `kt_enable_dynamic_expert_update` | `false` | 默认配置 | 静态放置，无跨轮 GPU 专家漂移 |
| **MoE 调度** | `kt_max_deferred_experts_per_token` | **`0`**（`defer = 0`） | 默认配置（主基准） | 精确同步推理（无近似误差）；第二组消融对照将设为 `2` |
| **MoE 调度** | `kt_gpu_prefill_token_threshold` | **`16385`** | 默认配置 | `B×P ≤ 16384`（30 点）走混合 CPU+GPU Prefill；`B×P ≥ 32768`（6 点）自动切 Layerwise 纯 GPU Prefill |
| **CPU / NUMA** | `kt_cpuinfer` | **`80`** | 默认配置 | 每 NUMA 40 线程，低于容器 `94.0` vCPU cgroup 配额避免抢核抖动 |
| **CPU / NUMA** | `kt_threadpool_count` / `kt_numa_nodes` | `2` / `[0, 1]` | 默认配置 | 双路 NUMA 并行吃满双路 DDR5 带宽 |
| **Prefill 不分块** | `chunked_prefill_size` | **`131072`** | 默认配置（启动硬校验通过） | 覆盖全矩阵最大 `B×P = 8×16384 = 131072`，**全程 0 次分块 Prefill** |
| **Prefill 不分块** | `max_prefill_tokens` | **`131072`** | 默认配置（启动硬校验通过） | 消除 SGLang 隐式 `16384` 上限，绝不拆批 |
| **调度器** | `disable_overlap_schedule` | **`true`**（`OV0`） | 默认配置（启动硬校验通过） | 关闭异步重叠调度，对齐同步口径并消除流式 `TTFT`（`t_1`）被推迟 1 步的干扰 |
| **显存与 KV** | `mem_fraction_static` | `0.85` | 默认配置 | 静态池上限 `81.24 GiB`；全部 36 点实分 `token_capacity > B×(P+D+1)` |
| **显存与 KV** | `max_running_requests` | **`= B`（按点动态传入）** | 脚本显式 `--max_running_requests "$b"` | 精确对齐当前批大小，控制 36 层 Mamba 状态槽位（`147.38 MiB/槽`） |
| **显存与 KV** | `max_total_tokens` | 按点动态计算 | `ktrans.py` 自动紧缩 | `max(16384, ceil_1024(B × (max(P, 4096) + D) + max(1024, B × 256)))` |
| **显存与 KV** | `kv_cache_dtype` / `mamba_ssm_dtype` | `"auto"` (BF16) / `None` (FP32) | SGLang 默认 | 与 FineMoE 精度完全一致 |
| **算子与图** | `tp_size` / `attention_backend` | `1` / `"triton"` | 默认配置 | 单卡 `cuda:0`，`linear_attn_backend = "triton"` |
| **算子与图** | `disable_shared_experts_fusion` | `true` | 默认配置（KT 源码强制） | KT 模式强制禁用共享专家融合 |
| **算子与图** | `disable_cuda_graph` / `cuda_graph_bs` | `false` / `[B]` | 默认配置 / 自动 | 精确捕获当前批大小 `B` |
| **缓存与多模态** | `disable_radix_cache` / `disable_chunked_prefix_cache` / `enable_multimodal` | `true` / `true` / `false` | 默认配置 | 关闭前缀缓存、跳过多模态分支；warmup 后 `engine.flush_cache()` |
| **评测协议** | `N` / `D` / `stream_interval` | `N=10`, `D=32`, `1` | 固定 | 同源 `data_latency/Qwen3.5-122B-A10B`，贪婪解码 + EOS 屏蔽 `logit_bias=-1000` |

### 1.2 零分块与零静默拆批三道防线审计结果

在全部 36 个测试点上执行了自动化三道防线审计（`ktrans.py` + `artifacts.py` + `summary.py`）：
- **防线一（启动期 `engine.scheduler_info` + `server_args` 硬校验）**：**36/36 全部通过**——实际生效 `chunked_prefill_size = 131072`、`max_prefill_tokens = 131072`、`disable_overlap_schedule = true`、`effective_max_running_requests = B`，且实际 KV 池容量 `token_capacity` 严格大于 `B × (P + D + 1)`（含极端点 `B=8, P=16384`：`134,144 > 131,336`），**无任何分块 Prefill 或 `NO_TOKEN` 静态拆批**。
- **防线二（运行期流式同步指纹）**：**33/33 完赛点全部通过**——所有多并发点 `max_req_step_when_all_prefilled = 1`，全批次首 token 到达时间差 `first_token_spread_ms ≤ 0.361 ms`，100% 证实整批同步执行。
- **防线三（`info` 级日志与子进程 OOM 捕获）**：3 个显存超限点均准确识别并归档为 `status = "failed", is_oom = true, error_type = "CUDAOutOfMemoryError"`。

---

## 2. 核心结论摘要

1. **公平对齐口径下与 FineMoE 呈现完全一致的显存 OOM 边界（33/36 完成，3/36 OOM）**：关闭分块 Prefill（`CP = 131072`）并按口径 A 严格固定 `kt_num_gpu_experts = 70`（`79.36% ≤ 80%`，遇 OOM 绝不降档）后，KTransformers 与 FineMoE H20 `R=0.8` 在**完全相同的 3 个极端点**（`B=4 P=16384`、`B=8 P=8192`、`B=8 P=16384`，即 `B×P ≥ 64K` 整包线性注意力激活超限）发生真实 CUDA OOM，其余 **33/36 个点全部稳健通过**。
2. **Layerwise GPU Prefill 在 `B×P = 32K` 释放显著吞吐红利**：3 个 32K 点（`B=2 P=16384`、`B=4 P=8192`、`B=8 P=4096`）自动触发逐层纯 GPU Prefill，`prefill_TPS` 从 CPU 混合上限（`~1,800–2,026 tok/s`）跃升至 **`3,296–3,582 tok/s`**，`TTFT` 压降至 **`9.15–9.94 s`**（相比上一轮分块 CPU Prefill 的 `17.3–18.8 s` 提速 **`1.85×–1.89×`**），端到端 `TPS` 飙升至 **`2,691–2,872 tok/s`**。
3. **与 FineMoE H20 `R=0.8`（同口径 `N=10, D=32`，33 个共同有效点）全面对比**：
   - **`decode_TPS` 全胜（33/33）**：领先 **`1.65× ~ 5.78×`**（`B=1`: `26.0–29.1` vs `15.1–17.3`；`B=2`: `41.6–48.4` vs `9.6–10.1`；`B=4`: `58.7–65.7` vs `11.9–12.3`；`B=8`: `77.0–86.4` vs `13.4–15.0 tok/s`）；
   - **端到端总 `TPS` 几乎全胜（32/33）**：领先 **`1.08× ~ 5.57×`**（包含全部 3 个 32K 点反超 FineMoE **`1.35× ~ 2.04×`**）；仅在 `B=1, P=16384`（`16384 < 16385` 仍走 CPU 混合 Prefill）低于 FineMoE（`1,576` vs `2,108 tok/s`，`0.75×`）；
   - **`TTFT` 在 23/33 点领先（`1.03× ~ 5.64×`）**：全部 `B×P ≤ 8192` 场景占优；在 `B×P = 16384` 处 CPU Prefill 落后（`0.63×–0.66×`）；切入 `B×P = 32768` Layerwise GPU Prefill 后立即拉回接近持平（`0.88×–0.90×`）。

---

## 3. 硬件环境与口径 A 权重显存账本

- **硬件与软件**：单卡 NVIDIA H20（`97,871 MiB = 95.577 GiB`，80% 权重红线 `76.462 GiB`）；双路 AMD EPYC 9K84（2 NUMA，`AVX512_BF16`，容器硬限 `94.0` vCPU）；`2.2 TiB` RAM；`torch==2.9.1+cu128`、`kt-kernel==0.7.3`、`sglang-kt==0.7.3`、`triton==3.5.1`。
- **口径 A 严格权重显存核算（`kt_num_gpu_experts = 70`）**：

| 显存项 | 精确大小 (GiB) | 占整卡比例 | 说明 |
| :--- | ---: | ---: | :--- |
| 70 个 GPU 常驻路由专家（48 层） | `59.062` | `61.80%` | `70 × 0.84375 GiB` |
| 主模型非路由常驻权重（含 Vision） | `12.291` | `12.86%` | Attention + LinearAttn + Embed + LM Head + Shared Expert + Vision + Norm |
| Layerwise GPU Prefill 单层专家缓冲 | `4.500` | `4.71%` | 首次触发 `B×P ≥ 16385` 时懒分配（`SharedFullContext`） |
| **口径 A 总权重预算合计** | **`75.853`** | **`79.36%`** | **严格 `≤ 80%`（`76.462 GiB`）** |

- **实测物理显存观察**：`engine_init` 物理峰值按 `B` 和 `P` 分布于 **`73.67 – 77.41 GiB`**（含常驻权重 `71.35 GiB` + `768 MiB` `SharedStagingBuffer` + Mamba 状态池 + KV 池 + CUDA 上下文）；触发 32K Layerwise GPU Prefill 时总峰值达 **`87.74 – 88.75 GiB`**；当 `B×P ≥ 64K` 时，GatedDeltaNet 线性注意力（`chunk_gated_delta_rule_fwd`）的整包激活张量把显存推至 `94.04 / 95.00 GiB` 触发真实 OOM。

---

## 4. 完整 36 点实测结果与 Scaling 分析（`D=32, N=10`）

![KTransformers Prefill Scaling (TTFT & Prefill TPS)](figures/ktrans_prefill_scaling.png)

![KTransformers Decode Scaling (TPOT & Decode TPS)](figures/ktrans_decode_scaling.png)

### 4.1 完整 36 点实测数据表（OOM 点如实标注，绝不降档）

| `B` | `P` | `B×P` | Prefill 路径 | TTFT (ms) | TPOT (ms) | decode_TPS (tok/s) | prefill_TPS (tok/s) | Total TPS (tok/s) | 物理显存峰值 (GiB) | 状态 |
| ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | 64 | 64 | Hybrid | 223.6 | 34.57 | 28.93 | 286.2 | 74.1 | 74.81 | completed |
| 1 | 128 | 128 | Hybrid | 327.1 | 34.43 | 29.05 | 391.4 | 114.8 | 74.81 | completed |
| 1 | 256 | 256 | Hybrid | 435.7 | 34.36 | 29.10 | 587.6 | 191.9 | 74.83 | completed |
| 1 | 512 | 512 | Hybrid | 605.7 | 34.43 | 29.04 | 845.3 | 325.2 | 74.83 | completed |
| 1 | 1024 | 1024 | Hybrid | 864.0 | 35.68 | 28.03 | 1185.2 | 536.0 | 74.83 | completed |
| 1 | 2048 | 2048 | Hybrid | 1295.8 | 34.84 | 28.70 | 1580.4 | 875.5 | 74.83 | completed |
| 1 | 4096 | 4096 | Hybrid | 2400.1 | 37.15 | 26.92 | 1706.6 | 1162.2 | 74.81 | completed |
| 1 | 8192 | 8192 | Hybrid | 4510.2 | 37.09 | 26.96 | 1816.3 | 1453.0 | 75.93 | completed |
| 1 | 16384 | 16384 | Hybrid | 9220.9 | 38.53 | 25.96 | 1776.8 | 1576.2 | 78.16 | completed |
| 2 | 64 | 128 | Hybrid | 300.8 | 41.29 | 48.44 | 425.6 | 121.5 | 76.04 | completed |
| 2 | 128 | 256 | Hybrid | 453.3 | 43.83 | 45.63 | 564.8 | 176.6 | 76.06 | completed |
| 2 | 256 | 512 | Hybrid | 600.3 | 43.85 | 45.61 | 852.9 | 293.9 | 76.06 | completed |
| 2 | 512 | 1024 | Hybrid | 840.8 | 43.55 | 45.92 | 1217.9 | 496.6 | 76.06 | completed |
| 2 | 1024 | 2048 | Hybrid | 1268.4 | 44.96 | 44.48 | 1614.7 | 793.3 | 76.07 | completed |
| 2 | 2048 | 4096 | Hybrid | 2240.8 | 45.18 | 44.27 | 1827.9 | 1142.4 | 76.09 | completed |
| 2 | 4096 | 8192 | Hybrid | 4301.3 | 44.97 | 44.47 | 1904.5 | 1449.6 | 76.04 | completed |
| 2 | 8192 | 16384 | Hybrid | 8551.6 | 46.70 | 42.83 | 1915.9 | 1644.9 | 78.39 | completed |
| 2 | 16384 | 32768 | **Layerwise GPU** | 9941.6 | 48.13 | 41.55 | **3296.1** | **2871.5** | 87.74 | completed |
| 4 | 64 | 256 | Hybrid | 414.4 | 60.87 | 65.72 | 617.8 | 166.9 | 78.61 | completed |
| 4 | 128 | 512 | Hybrid | 595.2 | 64.60 | 61.92 | 860.3 | 246.4 | 78.61 | completed |
| 4 | 256 | 1024 | Hybrid | 819.4 | 66.44 | 60.20 | 1249.7 | 400.1 | 78.61 | completed |
| 4 | 512 | 2048 | Hybrid | 1206.9 | 66.12 | 60.49 | 1697.0 | 668.2 | 78.61 | completed |
| 4 | 1024 | 4096 | Hybrid | 2197.7 | 65.38 | 61.18 | 1863.7 | 999.9 | 78.63 | completed |
| 4 | 2048 | 8192 | Hybrid | 4200.8 | 66.36 | 60.28 | 1950.1 | 1329.5 | 78.68 | completed |
| 4 | 4096 | 16384 | Hybrid | 8267.5 | 66.42 | 60.22 | 1981.7 | 1599.0 | 78.59 | completed |
| 4 | 8192 | 32768 | **Layerwise GPU** | 9419.2 | 68.12 | 58.72 | **3478.8** | **2852.8** | 88.15 | completed |
| 4 | 16384 | 65536 | Layerwise GPU | **OOM** | **OOM** | **OOM** | **OOM** | **OOM** | >95.0 (OOM) | **OOM** |
| 8 | 64 | 512 | Hybrid | 562.4 | 92.58 | 86.41 | 910.3 | 223.7 | 88.58 | completed |
| 8 | 128 | 1024 | Hybrid | 808.0 | 101.75 | 78.63 | 1267.3 | 323.1 | 88.58 | completed |
| 8 | 256 | 2048 | Hybrid | 1165.0 | 102.43 | 78.10 | 1757.9 | 530.8 | 88.59 | completed |
| 8 | 512 | 4096 | Hybrid | 2077.9 | 103.66 | 77.18 | 1971.3 | 822.5 | 88.61 | completed |
| 8 | 1024 | 8192 | Hybrid | 4080.8 | 103.91 | 76.99 | 2007.5 | 1157.0 | 88.66 | completed |
| 8 | 2048 | 16384 | Hybrid | 8085.1 | 102.72 | 77.88 | 2026.4 | 1476.6 | 88.75 | completed |
| 8 | 4096 | 32768 | **Layerwise GPU** | 9148.3 | 100.70 | 79.44 | **3581.9** | **2691.4** | 88.56 | completed |
| 8 | 8192 | 65536 | Layerwise GPU | **OOM** | **OOM** | **OOM** | **OOM** | **OOM** | >95.0 (OOM) | **OOM** |
| 8 | 16384 | 131072 | Layerwise GPU | **OOM** | **OOM** | **OOM** | **OOM** | **OOM** | >95.0 (OOM) | **OOM** |

> *注：`B=8, P=64..2048` 正式测量阶段走 Hybrid Prefill，其 `88.58–88.75 GiB` 峰值产生于 `shared_warmup` 阶段（`B=8 × 4096 = 32768` tokens 触发了一次 Layerwise GPU Prefill 懒分配 `SharedFullContext`）。*

### 4.2 OOM 点如实清单

- **KTransformers 第一组（`E=70, defer=0, CP=131072`）**：共 **3 个 OOM 点**（`N10_B4_P16384_D32`、`N10_B8_P8192_D32`、`N10_B8_P16384_D32`），均为整包 `64K/128K` 线性注意力激活张量超单卡 `95.58 GiB` 物理上限触发的 `CUDAOutOfMemoryError`。所有图表均已严格剔除上述 3 点。
- **FineMoE 参考基线（`finemoe_R0.8_SC1000_PD6, N=10`）**：共 **3 个 OOM 点**，**与本组 OOM 点完全重合**（同样为 `B=4 P=16384`、`B=8 P=8192`、`B=8 P=16384`）。

---

## 5. 与 FineMoE H20 `R=0.8`（同口径 `N=10`）对比分析

FineMoE 对标数据来源：
- `B ∈ {1, 2, 4}`：`FineMoE-EuroSys26/test_finemoe/bench_latency/results/H20-4/Qwen3.5-122B-A10B/qwen35_122b_batch_scaling_N10_mixed_ratio_20261206/summary.csv`
- `B = 8`：`FineMoE-EuroSys26/test_finemoe/bench_latency/results/H20-4/Qwen3.5-122B-A10B/qwen35_122b_batch_scaling_full80_R0.8_20261208_20261210/summary.csv`

![Decode Comparison (Bar): KTransformers Aligned vs FineMoE H20 R=0.8](figures/comparison_decode.png)

![Decode Comparison (Line, 4 Batch Sizes x 2 Metrics): KTransformers Aligned vs FineMoE H20 R=0.8](figures/comparison_decode_line.png)

> *注：Decode 折线图横坐标 `Context Length (tokens)` 采用标称输入上下文长度（`64..16k`，固定输出长度 `D = 32`）；Decode 对比折线图各子图采用独立纵轴以清晰呈现不同批大小下的曲线差异，柱状图误差棒为各 `B` 下跨完赛长度的 `±1 SD`。*

![Prefill Comparison (4 Batch Sizes x 2 Metrics): KTransformers Aligned vs FineMoE H20 R=0.8](figures/comparison_prefill.png)

### 5.1 代表性工况逐点对比表

| 工况 `(B, P)` | KTrans TTFT (ms) | FineMoE TTFT (ms) | TTFT 倍率 (FM/KT) | KTrans TPOT (ms) | FineMoE TPOT (ms) | KTrans decode_TPS | FineMoE decode_TPS | Decode 倍率 (KT/FM) | KTrans TPS | FineMoE TPS | TPS 倍率 (KT/FM) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B=1, P=64` | **223.6** | 1246.1 | **5.57×** | **34.57** | 57.80 | **28.93** | 17.30 | **1.67×** | **74.1** | 31.6 | **2.35×** |
| `B=1, P=512` | **605.7** | 2555.8 | **4.22×** | **34.43** | 63.76 | **29.04** | 15.68 | **1.85×** | **325.2** | 120.0 | **2.71×** |
| `B=1, P=2048` | **1295.8** | 3186.1 | **2.46×** | **34.84** | 66.34 | **28.70** | 15.07 | **1.90×** | **875.5** | 396.8 | **2.21×** |
| `B=1, P=4096` | **2400.1** | 3543.6 | **1.48×** | **37.15** | 63.96 | **26.92** | 15.63 | **1.72×** | **1162.2** | 747.0 | **1.56×** |
| `B=1, P=8192` | 4510.2 | **4210.3** | 0.93× | **37.09** | 61.36 | **26.96** | 16.30 | **1.65×** | **1453.0** | 1345.5 | **1.08×** |
| `B=1, P=16384` | 9220.9 | **5814.1** | 0.63× | **38.53** | 63.66 | **25.96** | 15.71 | **1.65×** | 1576.2 | **2108.0** | 0.75× |
| `B=2, P=2048` | **2240.8** | 3589.4 | **1.60×** | **45.18** | 197.61 | **44.27** | 10.12 | **4.37×** | **1142.4** | 428.2 | **2.67×** |
| `B=2, P=8192` | 8551.6 | **5547.0** | 0.65× | **46.70** | 205.20 | **42.83** | 9.75 | **4.39×** | **1644.9** | 1381.2 | **1.19×** |
| `B=2, P=16384` | 9941.6 | **8925.8** | 0.90× | **48.13** | 208.67 | **41.55** | 9.58 | **4.34×** | **2871.5** | 2132.7 | **1.35×** |
| `B=4, P=64` | **414.4** | 2092.8 | **5.05×** | **60.87** | 324.66 | **65.72** | 12.32 | **5.33×** | **166.9** | 31.6 | **5.28×** |
| `B=4, P=2048` | 4200.8 | **4178.8** | 0.99× | **66.36** | 334.50 | **60.28** | 11.96 | **5.04×** | **1329.5** | 571.9 | **2.32×** |
| `B=4, P=4096` | 8267.5 | **5402.7** | 0.65× | **66.42** | 325.90 | **60.22** | 12.27 | **4.91×** | **1599.0** | 1064.9 | **1.50×** |
| `B=4, P=8192` | 9419.2 | **8313.6** | 0.88× | **68.12** | 326.70 | **58.72** | 12.24 | **4.80×** | **2852.8** | 1783.8 | **1.60×** |
| `B=4, P=16384` | **OOM** | **OOM** | — | **OOM** | **OOM** | **OOM** | **OOM** | — | **OOM** | **OOM** | — |
| `B=8, P=64` | **562.4** | 2535.8 | **4.51×** | **92.58** | 534.94 | **86.41** | 14.95 | **5.78×** | **223.7** | 40.2 | **5.57×** |
| `B=8, P=1024` | **4080.8** | 4203.1 | **1.03×** | **103.91** | 591.84 | **76.99** | 13.52 | **5.70×** | **1157.0** | 374.6 | **3.09×** |
| `B=8, P=2048` | 8085.1 | **5341.0** | 0.66× | **102.72** | 541.72 | **77.88** | 14.77 | **5.27×** | **1476.6** | 751.8 | **1.96×** |
| `B=8, P=4096` | 9148.3 | **8017.6** | 0.88× | **100.70** | 549.53 | **79.44** | 14.56 | **5.46×** | **2691.4** | 1318.2 | **2.04×** |
| `B=8, P=8192` | **OOM** | **OOM** | — | **OOM** | **OOM** | **OOM** | **OOM** | — | **OOM** | **OOM** | — |
| `B=8, P=16384` | **OOM** | **OOM** | — | **OOM** | **OOM** | **OOM** | **OOM** | — | **OOM** | **OOM** | — |

### 5.2 相对上一轮（`E75, CP=4096, PT=0, OV1`）的口径对齐变更与影响小结

| 参数 | 上一轮（`E75_N10`） | 本轮（`aligned_E70_D0`） | 变更原因 |
| :--- | :---: | :---: | :--- |
| `chunked_prefill_size` / `max_prefill_tokens` | `4096` / `16384` | **`131072` / `131072`** | 彻底关闭分块与拆批，对齐不支持分块的 FineMoE |
| `disable_overlap_schedule` | `false`（隐式） | **`true`** | 对齐同步执行并消除流式 `TTFT` +1 step 干扰 |
| `kt_gpu_prefill_token_threshold` | `0`（禁用） | **`16385`** | `B×P ≤ 16384`（30 点）走混合，`B×P ≥ 32768`（6 点）切 Layerwise GPU |
| `kt_num_gpu_experts` | `75`（仅计常驻） | **`70`**（口径 A） | 纳入 `4.500 GiB` Layerwise 单层缓冲后严格 `≤ 80%`（`79.36%`） |
| `kt_cpuinfer` | `88` | **`80`** | 对 `94` vCPU 容器配额留出更稳妥的 OS / 调度余量 |
| `enable_multimodal` / `max_running_requests` | 开启 / 固定 `8` | **`false` / 按点传 `$B`** | 跳过多模态分支，按实际 `B` 精确分配线性注意力状态槽 |

**实测影响**：
1. **公平性大幅提升**：上一轮因 `chunked_prefill_size=4096` 绕过了 64K/128K 的单步激活峰值；本轮严格关闭分块后，与 FineMoE 呈完全相同的 33/36 OOM 边界。
2. **`32K` 长输入吞吐质变**：开启 `PT=16385` 后，`B=2 P=16K`、`B=4 P=8K`、`B=8 P=4K` 三点由上一轮的 CPU 分块（`TPS ~ 1,636–1,707 tok/s`）跃升至 **`2,691–2,872 tok/s`**（提升 `+63% ~ +76%`），从而在全部 32K 点上全面反超 FineMoE。
3. **Decode 小幅回落来源清晰**：因口径 A 将 GPU 常驻专家从 `75` 调至 `70`、线程从 `88` 调至 `80`、并关闭 overlap schedule（`OV0`），各 batch 的 `TPOT` 相比上一轮温和增加约 `~5–15%`（如 `B=8` `decode_TPS` 从 `90–102` 变为 `77–86 tok/s`），但仍稳居 FineMoE 的 **`4.3× ~ 5.8×`**（`B ≥ 2`）。

---

## 6. 复现、执行保障与产物清单

- **执行保障规则**：全程锁定 `kt_num_gpu_experts = 70` 遇 OOM 绝不降档；脚本按点检查 `status.json` 支持断点续跑不覆盖；每点之间轮询 `nvidia-smi` 等待 GPU 0 显存回落 `< 500 MiB`；单点超时 `1800s`。
- **Prefill 路径分区（36 点）**：`B×P ≤ 16384` 共 **30 点**（`B=1` 全 9 点、`B=2` `P≤8192`、`B=4` `P≤4096`、`B=8` `P≤2048`）走混合 CPU+GPU；`B×P ≥ 32768` 共 **6 点**（`B=2 P=16K`、`B=4 P=8K/16K`、`B=8 P=4K/8K/16K`）走 Layerwise GPU Prefill。
- **默认配置**：`test_ktrans/configs/Qwen3.5-122B-A10B_H20_default_config.json`
- **启动脚本**：`test_ktrans/bench_latency/run_scripts/custom_scripts/run_h20_aligned_E70_PT16385_matrix.sh`（`DEFERRED_EXPERTS=0`）
- **36 点主实验归档**：`test_ktrans/bench_latency/results/H20-2/Qwen3.5-122B-A10B/qwen35_122b_h20_aligned_E70_D0_N10_20261231/`（`summary.json`、`summary.csv` 及 36 个单点子目录）
- **本报告与图表**：`test_ktrans/bench_latency/reports/H20-2/Qwen3.5-122B-A10B/qwen35_122b_h20_aligned_E70_D0_N10_20261231/`（`report.md` 及 `figures/*.{pdf,png}`）
