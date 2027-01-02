# KTransformers 关键超参消融指南（附 H20 × `Qwen3.5-122B-A10B` 实测结论）

换到**新硬件平台**（不同 GPU 显存/PCIe 带宽、不同 CPU 核数/指令集/NUMA 拓扑或容器 cgroup 配额）开展测试前，**不要直接照搬 H20 的配置数值**。请按下面顺序对这 5 个经过实测验证影响最大的参数做小规模消融（单点 `N=3, D=32` 即可快速定型），其余对齐参数（`chunked_prefill_size=131072`、`max_prefill_tokens=131072`、`disable_overlap_schedule=true`、`enable_multimodal=false`、`max_running_requests=$B`）保持与 FineMoE 一致即可。

> **前置必算项（无需扫参）**：先按新卡总显存的 `≤ 80%` 算出 `kt_num_gpu_experts`（若后续启用 Layerwise GPU Prefill，须在 80% 预算内预先扣除 1 个完整 MoE 层的临时显存缓冲，如 `Qwen3.5-122B-A10B` 为 `4.500 GiB`；单卡 H20 上该上限对应 `70` 个 GPU 专家）。同时确认新机 CPU 指令集对应的 `kt_method`（AMD EPYC 用 `BF16`；Intel Xeon 支持 AMX 可对比 `AMXBF16`）以及 `kt_threadpool_count` / `kt_numa_nodes`（对齐物理 NUMA 节点数）。

---

## 1. 必测的 5 个消融参数总览

| 优先级 | 参数名 | 为什么要测 | 新机器推荐扫参范围 | H20 × `Qwen3.5-122B-A10B` 消融结论 |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | `kt_cpuinfer` | 决定 CPU 线程池大小；超配容器 cgroup 配额或物理核会触发忙等抢核与 Linux CFS 周期性限流，延迟直接暴涨。 | 先查 `cpu.cfs_quota_us` 与物理核数取较小值 `V`，在 `0.75V ~ 1.0V` 扫 3~4 档（每 NUMA 均分），选 `B=1, P=2048` 测。 | 容器配额 `94 vCPU`：`C=160` 严重限流（`TPOT 60.3 ms`），`C=88`（`34.1 ms`）相比 `C=128`（`50.5 ms`）Decode 提速 **1.48×**；正式对齐轮取更稳妥的 **`80`**（每 NUMA 40 线程）。 |
| **P0** | `kt_gpu_prefill_token_threshold` | 决定 Prefill 何时从“CPU+GPU 混合算”切到“逐层 H2D 搬进 GPU 算”。拐点完全取决于**新机 CPU 算力 vs PCIe H2D 带宽**。 | 固定 `B=1` 与 `B=8`，对比 `PT=0`（纯混合）与强制触发 Layerwise 的 `TTFT`，找出“Layerwise 快过混合”的总 token 数 `B×P` 拐点。 | 单层逐层搬运 186 个 BF16 专家存在固定 H2D 开销（`~6.0 s`）及 `+4.5 GiB` 显存占用：`B×P ≤ 16384` 时 CPU 混合快 **2.5×~4.3×**（`P=2048`：`1.47 s` vs `6.29 s`）；`B×P ≥ 32768` 时 Layerwise 反超至 `2,691–2,872 tok/s`（比纯混合高 `+63%~76%`）。故定型为 **`16385`**（源码判定 `>=`）。 |
| **P1** | `kt_max_deferred_experts_per_token`（`defer`） | 开启后把每 token 最多 `k` 个低分 CPU 专家推迟到下一层与 GPU Attention 并行计算（属**近似推理**）。能否提速取决于“CPU 拆两趟执行的额外同步代价”是否小于“层间 GPU 非 MoE 空档时间”。 | 选小/中/大 3 个 batch（如 `B=1, 4, 8` × `P=2048`）扫 `defer ∈ {0, 1, 2, 4}`，同时观察 `TTFT` 和 `TPOT`。 | **默认关闭（`defer = 0`）**：`B=1, 2` 开启后因 CPU 拆分代价（`+178~235 µs/层`）大于 GPU 空档（`~164 µs/层`）导致 Decode 反向变慢 `6%~21%`，且混合 Prefill 的 `TTFT` 也慢 `+2%~8%`；仅在 `B=8` 时 `defer = 2` 能带来约 **`+2.5%~3.6%`** Decode 净加速（可作为高并发近似对照项）。 |
| **P2** | `kt_expert_placement_strategy` | 决定把哪 `E` 个专家放进 GPU（`frequency` 按离线热度优先放 GPU vs `uniform` 均匀放）。 | 若已有目标模型离线激活统计（`activation_stats.pt`），单点对比 `frequency` vs `uniform`。 | 结合 `lmsys-chat-1m`（256 条）统计的 **`frequency`** 策略与 FineMoE 先验口径一致，稳定优于或持平 `uniform`，锁定为默认。 |
| **P2** | `kt_enable_dynamic_expert_update` | 触发 Layerwise GPU Prefill 时，是否顺带用本批热专家动态替换 GPU 常驻专家。 | 在触发 Layerwise 的点（`B×P ≥ PT`）对比 `false` vs `true` 的 `TTFT` 与 `TPOT` 净收益。 | 在 `D=32` 场景下开启会引入额外换专家耗时（`B=1, P=8192` 补测：`TTFT +68 ms`、`TPOT -0.72 ms`、总 `TPS -0.7%`），且造成跨轮专家放置漂移，默认锁定 **`false`**。 |

---

## 2. 新硬件快速定型流程建议（约 15~30 分钟）

1. **查硬件底账**：确认单卡可用显存、PCIe 带宽、CPU 指令集（`lscpu`）、物理 NUMA 拓扑（`numactl --hardware`）与容器 cgroup CPU 配额（`/sys/fs/cgroup/cpu.max` 或 `cpu.cfs_quota_us`）。
2. **算显存红线**：算出 `≤ 80%` 权重对应的 `kt_num_gpu_experts`（含与不含 `4.5 GiB` Layerwise 单层缓冲两档）。
3. **扫 `kt_cpuinfer`**：在 `B=1, P=2048, D=32, N=3`（临时 `PT=0, defer=0`）扫 3~4 档线程数，锁定 `TPOT` 最低且不触发限流的值。
4. **定 `kt_gpu_prefill_token_threshold`**：在 `B×P ∈ {4096, 8192, 16384, 32768}` 对比 `PT=0` 与 `PT=1` 的 `TTFT`，把阈值设在交叉点之上 `+1`（因源码为 `num_tokens >= threshold`）。
5. **验 `defer`（可选）**：在 `B=1` 与 `B=8` 对比 `defer = 0` vs `2`；若 `B=1` 仍为负收益，默认基准保持 `defer = 0`，仅在需要高并发消融对照时单跑 `defer = 2`。
6. **落盘新机参考配置**：将确认结果写入 `test_ktrans/configs/<Model>_<NewGPU>_default_config.json`（仅作文档参考，测试脚本仍通过 CLI 显式传参）。
