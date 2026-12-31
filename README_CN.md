# flash-linear-attention-mars

[English](README.md)

## 1. 概述

flash-linear-attention（fla）是基于 Triton 的因果线性注意力算子库：覆盖 gated delta
rule、delta rule、GLA、KDA、linear attention、RetNet、RWKV 等 40+ 算子族，并提供
`fla.layers` PyTorch 层与 `fla.models` HuggingFace 风格模型实现。本仓库是其
Mars HTHPCC（hpcc）源码移植版：纯 Python + Triton 包（hcTriton JIT 编译，无 native
扩展），保持上游算法与接口，并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)（MIT）。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.5.0 | 全量算子面 Triton 移植 + 真卡三轨道验证（oracle 对比/精度门/广谱探针）+ 一键功能测试套件 |

> 版本线与发布标识由 tags 与 [AGENTS.md](AGENTS.md) 承载；本节只记上游版本
> （本 README 全文不出现 SDK 版本号）。

## 2. 特性

**支持**：

1. 上游全量算子面（纯 Triton，hcTriton JIT）：gated delta rule（GDN）、delta rule、
   simple_gla、linear attention、KDA、RetNet、RWKV 等算子族的 chunk 与
   fused_recurrent 路径（真卡探针扫描覆盖主干算子族）。
2. varlen 路径（含 flashinfer 风格 `fi_chunk_gated_delta_rule` varlen prefill API，
   其返回契约 bug 在本树已修复）。
3. `fla.layers` / `fla.models`：GDN 模型全链路真卡 E2E 通过（RMSNorm → short conv →
   chunk GDN → FusedRMSNormGated → GatedMLP → 输出投影；generation 路径含 KV cache
   增量解码）。
4. native 快路径改为可选导入：无 `fla_hpcc` 扩展时恒走 Triton 回退，回退路径与
   native 实现的数值等价性已验证（bf16 噪声级一致）。

**不支持 / 已知限制**（逐项原因见 [AGENTS.md](AGENTS.md) 与 `mars/reports/` 清单）：

1. 厂商 native GDN 加速扩展（`fla_hpcc`）无源码、不可移植：以等价 Triton 路径覆盖；
   bf16 GDN chunk（K=128/256）峰值性能低于 native 路径。
2. KDA chunk 反向不可编译（hcTriton 工具链缺口，本树不可绕）；KDA 可用路径 =
   fused_recurrent（前向）+ chunk 前向。
3. `chunk_dplr_delta_rule` / `chunk_rwkv7` / `chunk_log_linear_attn`：hcTriton
   编译器缺口（`hpcc.shfl.sync` 未注册 / `TritonGPUReduceDataDuplication` pass
   失败）；前两族的 recurrent 路径可用。
4. `parallel_moba` / `deltaformer_attn`：依赖外部 flash-attn 包（调用契约不匹配 /
   环境未安装），受阻于外部依赖，非本树 kernel 问题。
5. RWKV6/RWKV7 层实例化：平台 torch 构建缺 LAPACK（`torch.geqrf` 不可用）；
   算子层不受影响。
6. `torch.compile` 不可用（inductor 缺口）；`FLA_USE_CUDA_GRAPH` 未验证、默认关闭。
7. 未做真卡验证的面：`fla/ops/cp/` 多卡路径、conv 的 cp/cuda 子路径、tilelang
   backend（详见 AGENTS.md）。

## 3. 功能

核心功能与使用场景：

1. 面向线性注意力模型训练与推理的算子库：40+ 算子族，chunk（prefill）与
   fused_recurrent（decode）双路径，前向+反向。
2. 即插即用 PyTorch 层：`fla.layers` 下 32 个注意力层（GDN、delta rule、GLA、
   KDA、RetNet、RWKV 等族）。
3. `fla.models` 下 HuggingFace 风格模型实现（9 个模型族），含 KV cache 增量解码
   的完整 generation 路径。
4. varlen（变长）prefill 路径，服务批式推理场景，含 flashinfer 风格 GDN API。
5. 纯 Python + Triton 分发：任何有 setuptools 的机器可构建；全部 kernel 由
   hcTriton 运行时 JIT 编译，无 native 扩展。

**测试覆盖**（真卡实测；只列本项目涉及的类别）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 算子 | 29/32 族支持（90.6%）；聚焦套件 111 项通过 / 0 失败（另 1 预期失败=已知编译器缺口、6 编译器/硬件缺口、5 依赖/契约受阻） | [mars/reports/ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | 253/255 符号（99.2%）；契约 255/255 全过，冒烟不支持 2 项（RWKV6/7 层初始化缺 LAPACK） | [mars/reports/api-coverage.md](mars/reports/api-coverage.md) |

> 逐项数据与方法见 [AGENTS.md](AGENTS.md)；测试代码在 `mars/tests/`
> （一键：`bash mars/tests/run_all.sh`）。

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束见
[mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机环境安装并验证 flash-linear-attention-mars，按序执行、
每步报告结果、失败即止：
1. 检测运行环境：ht-smi 查 GPU 空闲；/opt/hpcc 在位；HPCC_PATH 已 export；
2. 获取源码：git clone https://github.com/mzyuan-metax/flash-linear-attention-mars.git；
3. 构建：python3 setup.py bdist_wheel -d dist（纯 Python wheel，无需 GPU）；
4. 安装：独立 venv + pip install --no-index --no-deps <wheel>
   （依赖经 mars/scripts/install_deps.sh 离线安装）；
5. 运行验证：bash mars/tests/run_all.sh（数值对拍 + API 契约 + 门控/回退），
   测试后 ht-smi 复核无残留进程。
```

## 5. 编译

```bash
python3 setup.py bdist_wheel -d dist
# 可选：平台标签对齐目标机
python3 -m wheel tags --python-tag cp312 --abi-tag cp312 \
    --platform-tag linux_x86_64 dist/*-py3-none-any.whl
```

> 纯 Python 包：无需 GPU/编译器。完整编译步骤、环境与注意事项见
> [mars/QUICK_START.md](mars/QUICK_START.md)；依赖见第 8 节。

## 6. 验证

```bash
# 一键功能测试（数值对拍 + API 契约 + 门控/回退；
# HPCC_PATH 由脚本自动 export，先于 import torch）
bash mars/tests/run_all.sh
# 上游 pytest 矩阵（vs naive fp32 参考，逐文件超时隔离）
bash mars/tests/run_upstream.sh
# 12-19 批次三轨道脚本
CUDA_VISIBLE_DEVICES=0 python tests/mars/grad_check_gdn.py bf16 fp16
pytest tests/ops/test_gated_delta.py tests/ops/test_solve_tril.py tests/ops/test_utils.py -q
python tests/models/test_modeling_gated_deltanet.py
```

> 详细测试条件与用法见 [mars/QUICK_START.md](mars/QUICK_START.md)；逐项清单见
> [mars/docs/](mars/docs/) 与 `mars/reports/`。

## 7. 运行（Demo）

```bash
# 案例：GDN chunk 算子前向 + GatedDeltaNet 模型 forward/generate
CUDA_VISIBLE_DEVICES=0 python mars/samples/gdn-demo/gdn_demo.py
```

> 详细运行说明（独立 venv 桥接、SDK 环境变量、厂商 oracle 对比流程）见
> [mars/QUICK_START.md](mars/QUICK_START.md)；Demo 案例见
> [mars/samples/](mars/samples/)。

## 8. Requirements

**硬件**：Mars GPU（真卡验证；算子级验证单卡即可）。

**软件门槛**：HTHPCC SDK ≥ 3.10.2.6（最低兼容约束；确切构建版本见
[AGENTS.md](AGENTS.md)）。

**关键依赖**（完整精确版本见依赖文件，安装经 `mars/scripts/install_deps.sh`）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch（hcPyTorch） | 2.13.1 | 运行时 |
| triton（hcTriton） | 3.6.0 | kernel JIT 编译 |
| einops | 0.8.2 | 运行时 |
| numpy | 2.5.5 | 运行时 |
| transformers | 5.22.2 | 仅模型层 import 链（op 级验证可省） |
| pytest | 9.2.0 | 测试 |

依赖文件：[mars/requirements.txt](mars/requirements.txt)（单一事实源，精确版本）。

## 9. Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见
[Releases](../../releases) 页。许可与引用：见 [LICENSE](LICENSE)（MIT）；若对您的
研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.