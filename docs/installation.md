# KTransformers（`v0.7.3`）Python 环境创建与依赖安装记录

本文记录在本机单卡/双卡 H20 环境下，从零创建本地 Python 虚拟环境 `/dockerdata/lumine/pyenv/ktrans` 到完成全部推理、评测与绘图依赖安装及验证的完整过程。

---

## 1. 基础环境前提

| 项目 | 本机实际版本 / 配置 |
| :--- | :--- |
| 操作系统 | Ubuntu 22.04（Linux `5.4.241`，x86_64） |
| GPU / CUDA Toolkit | NVIDIA H20（`95.58 GiB`），`nvcc` `12.8`（`V12.8.93`） |
| CPU 架构 | 双路 AMD EPYC 9K84（2 NUMA，支持 `AVX512_BF16`，无 Intel AMX） |
| 系统 Python | `/usr/bin/python3`（CPython `3.12.12`） |
| 包管理器 | `uv 0.9.18` |
| 编译工具链（备用） | `g++ 11.4.0`、`cmake 4.2.1`、`ninja 1.13.0` |

> **说明**：本次直接通过 `uv pip install` 安装了 PyPI 上的预编译 wheel（`kt-kernel==0.7.3` 与 `sglang-kt==0.7.3`），**无需本地手动编译 C++/CUDA 扩展**。`kt-kernel` 轮子内置了 6 套 CPU 指令集扩展（`avx2`、`avx512_base`、`avx512_vnni`、`avx512_vbmi`、`avx512_bf16`、`amx`），运行时会自动识别并在本机 EPYC 上加载 `_kt_kernel_ext_avx512_bf16`。

---

## 2. 创建独立 Python 虚拟环境

将虚拟环境建在本地高速盘 `/dockerdata/lumine/pyenv/ktrans`（避免放共享文件系统导致 Python import 大量小文件 I/O 变慢）：

```bash
uv venv --python /usr/bin/python3 /dockerdata/lumine/pyenv/ktrans
UV_PY=/dockerdata/lumine/pyenv/ktrans/bin/python

# 核验 Python 版本
"$UV_PY" --version
# 输出：Python 3.12.12
```

---

## 3. 安装核心推理、评测与绘图依赖

### 3.1 预解析核验（可选）

先用 `--dry-run` 确认核心三件套与当前 Python `3.12` / CUDA `12.8` 的版本依赖无冲突：

```bash
uv pip install --python "$UV_PY" --dry-run \
  "torch==2.9.1" \
  "kt-kernel==0.7.3" \
  "sglang-kt==0.7.3"
```

### 3.2 一次性安装全部主依赖

同步安装 PyTorch、KTransformers CPU/GPU 推理引擎、本地共享评测包 `latency_evaluator`，以及数据处理、绘图与单测依赖：

```bash
uv pip install --python "$UV_PY" \
  "torch==2.9.1" \
  "kt-kernel==0.7.3" \
  "sglang-kt==0.7.3" \
  "/cfs_cloud_code/luminezhang/llm_infra/moe_offload/tools/latency_evaluator" \
  pandas matplotlib seaborn pytest pyarrow
```

上述命令会自动拉齐以下关键传递依赖：
- KTransformers / SGLang 生态：`ktransformers==0.7.3`、`transformers-kt==5.6.0.post6`、`accelerate-kt==1.14.0.post5`
- GPU 算子与编译后端：`triton==3.5.1`、`flashinfer-python==0.6.3`、`flashinfer-cubin==0.6.3`、`torchao==0.9.0`、`torch-memory-saver==0.0.9`
- CUDA 12.8 运行时轮子：`nvidia-cublas-cu12==12.8.4.1`、`nvidia-cuda-runtime-cu12==12.8.90`、`nvidia-nccl-cu12==2.27.5` 等
- 评测框架：`latency-evaluator==0.2.1`（来自本地路径 `/cfs_cloud_code/luminezhang/llm_infra/moe_offload/tools/latency_evaluator`）

---

## 4. 升级 cuDNN 以通过 SGLang 启动自检（必做）

首次运行单卡 H20 冒烟测试时，SGLang 启动自检报错提示：`torch==2.9.1` 默认带的 cuDNN 版本不满足要求，需显式升级为 `nvidia-cudnn-cu12==9.16.0.29`（与官方 `doc/en/Qwen3.5.md` 要求一致）：

```bash
uv pip install --python "$UV_PY" "nvidia-cudnn-cu12==9.16.0.29"
```

---

## 5. 可选监控工具安装

如需在终端实时观察单卡/双卡显存与 GPU 利用率，可额外安装 `nvitop`（会自动带入 `nvidia-ml-py`）：

```bash
uv pip install --python "$UV_PY" nvitop
```

---

## 6. 环境核验与测试

### 6.1 基础导入与硬件特性检查

```bash
UV_PY=/dockerdata/lumine/pyenv/ktrans/bin/python

"$UV_PY" -c "
import torch, triton, kt_kernel, sglang, latency_evaluator, pandas, matplotlib, seaborn, pyarrow
print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available(), '| gpus:', torch.cuda.device_count())
print('cudnn:', torch.backends.cudnn.version())
print('triton:', triton.__version__)
print('kt_kernel:', kt_kernel.__file__)
print('sglang:', sglang.__file__)
"
```

### 6.2 配置评测环境变量并运行单测 / 冒烟测试

评测脚本通过 `test_ktrans/bench_latency/env.sh` 指定解释器与资产路径（模型/GPU 参数不放进 `env.sh`，由测试脚本通过 CLI 显式传入）：

```bash
# 参考 test_ktrans/bench_latency/env.example.sh 配置 env.sh
source test_ktrans/bench_latency/env.sh

# 运行评测框架核心单测（CPU 快速校验，不占 GPU）
"$PYTHON" -m pytest -v test_ktrans/bench_latency/tests/test_bench_core.py

# 运行单卡 H20 冒烟测试（核验权重加载、显存占用、流式计时与 EOS 抑制）
"$PYTHON" test_ktrans/scripts/smoke_test.py
```

---

## 7. 当前环境关键包版本快照（`/dockerdata/lumine/pyenv/ktrans`）

| 类别 | 包名 | 版本 | 来源 |
| :--- | :--- | :--- | :--- |
| 推理核心 | `ktransformers` | `0.7.3` | PyPI |
| 推理核心 | `kt-kernel` | `0.7.3` | PyPI（预编译多 ISA wheel） |
| 推理核心 | `sglang-kt` | `0.7.3` | PyPI |
| 模型生态 | `transformers-kt` | `5.6.0.post6` | PyPI（随 `sglang-kt` 安装） |
| 模型生态 | `accelerate-kt` | `1.14.0.post5` | PyPI |
| 模型生态 | `safetensors` / `huggingface-hub` | `0.8.0` / `1.33.0` | PyPI |
| 深度学习 / GPU | `torch` / `torchvision` / `torchaudio` | `2.9.1` / `0.24.1` / `2.9.1` | PyPI |
| 深度学习 / GPU | `triton` | `3.5.1` | PyPI |
| 深度学习 / GPU | `flashinfer-python` / `flashinfer-cubin` | `0.6.3` / `0.6.3` | PyPI |
| 深度学习 / GPU | `nvidia-cudnn-cu12` | `9.16.0.29` | PyPI（手动升级修复） |
| 评测与分析 | `latency-evaluator` | `0.2.1` | 本地目录 `tools/latency_evaluator` |
| 评测与分析 | `pytest` / `pandas` / `numpy` / `scipy` / `matplotlib` | `9.2.0` / `3.1.2` / `2.6.0` / `1.18.1` / `3.11.2` | PyPI |
| 监控（可选） | `nvitop` / `nvidia-ml-py` | `1.7.2` / `13.615.71` | PyPI |

---

## 8. 常见注意点

1. **必须升级 `nvidia-cudnn-cu12==9.16.0.29`**：若漏掉第 4 步，`sglang.Engine` 启动时会被 cuDNN 版本校验拦下。
2. **离线环境运行**：在无公网的计算节点运行评测前，确保 `env.sh` 中已导出 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1` 和 `TOKENIZERS_PARALLELISM=false`。
3. **代码仓库同步到 `v0.7.3`**：本机仓库分支 `bench_h20` 的升级与 submodule 拉取命令另见 `docs/tmp_update_to_v0.7.3.md`。
