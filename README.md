# flash-linear-attention-mars

## 概述

flash-linear-attention（fla）是基于 Triton 的因果线性注意力算子库：覆盖 gated delta
rule、delta rule、GLA、KDA、linear attention、RetNet、RWKV 等 40+ 算子族，并提供
`fla.layers` PyTorch 层与 `fla.models` HuggingFace 风格模型实现。本仓库是其
Mars HTHPCC（hpcc）源码移植版：纯 Python + Triton 包（hcTriton JIT 编译，无 native
扩展），保持上游算法与接口，并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)（MIT）。
> 版本线与发布标识见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- 上游全量算子面（纯 Triton，hcTriton JIT）：gated delta rule（GDN）、delta rule、
  simple_gla、linear attention、KDA、RetNet、RWKV 等算子族的 chunk 与 fused_recurrent
  路径（真卡探针扫描覆盖主干算子族）
- varlen 路径（含 flashinfer 风格 `fi_chunk_gated_delta_rule` varlen prefill API，
  返回契约 bug 已修复）
- `fla.layers` / `fla.models`：GDN 模型全链路真卡 E2E 通过（RMSNorm → short conv →
  chunk GDN → FusedRMSNormGated → GatedMLP → 输出投影；generation 路径含 KV cache
  增量解码）
- native 快路径改为可选导入：无 `fla_hpcc` 扩展时恒走 Triton 回退，回退路径与
  native 实现数值等价性已验证（bf16 噪声级一致）

**不支持 / 已知限制**（逐项原因见 [AGENTS.md](AGENTS.md) 与 `mars/reports/` 清单）：
- 厂商 native GDN 加速扩展（`fla_hpcc`）无源码、不可移植：以等价 Triton 路径覆盖；
  bf16 GDN chunk（K=128/256）峰值性能低于 native 路径
- KDA chunk 反向不可编译（hcTriton 工具链缺口，本树不可绕）；KDA 可用路径 =
  fused_recurrent（前向）+ chunk 前向
- `chunk_dplr_delta_rule` / `chunk_rwkv7` / `chunk_log_linear_attn`：hcTriton
  编译器缺口（`hpcc.shfl.sync` 未注册 / `TritonGPUReduceDataDuplication` pass
  失败）；前两族 recurrent 路径可用
- `parallel_moba` / `deltaformer_attn`：依赖外部 flash-attn 包（调用契约不匹配 /
  环境未安装），受阻于外部依赖
- RWKV6/RWKV7 层实例化：平台 torch 构建缺 LAPACK（`torch.geqrf` 不可用）；
  算子层不受影响
- torch.compile 不可用（mars torch inductor 缺口）；`FLA_USE_CUDA_GRAPH` 未验证、
  默认关闭
- 未做真卡验证的面：`fla/ops/cp/` 多卡路径、conv 的 cp/cuda 子路径、tilelang
  backend（详见 AGENTS.md）

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.5.0 | 全量算子面 Triton 移植 + 真卡三轨道验证（oracle 对比/精度门/广谱探针） |

**测试覆盖**（2026-12-24 功能测试轮，真卡实测；只列涉及类别）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 算子 | 29/32 族支持（90.6%）；聚焦套件 111 项通过 / 0 失败（另 1 预期失败=已知编译器缺口、6 编译器/硬件缺口、5 依赖/契约受阻） | [mars/reports/ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | 253/255 符号（99.2%）；契约 255/255 全过，冒烟不支持 2 项（RWKV6/7 层初始化缺 LAPACK） | [mars/reports/api-coverage.md](mars/reports/api-coverage.md) |

> 逐项数据与方法见 [AGENTS.md](AGENTS.md)；测试代码在 `mars/tests/`
> （一键：`bash mars/tests/run_all.sh`）。

## 编译

前置条件：纯 Python 包，无需 GPU/编译器（任何有 setuptools 的机器可构建）；
运行需 torch + triton（hpcc 版）+ einops；完整环境见 AGENTS.md。

```bash
python3 setup.py bdist_wheel -d dist
# 可选：平台标签对齐目标机
python3 -m wheel tags --python-tag cp312 --abi-tag cp312 \
    --platform-tag linux_x86_64 dist/*-py3-none-any.whl
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
# 一键功能测试（算子数值对拍 + API 契约/冒烟 + native 门控/Triton 回退；
# HPCC_PATH 由脚本自动 export，先于 import torch）
bash mars/tests/run_all.sh
# 上游 pytest 矩阵（vs naive fp32 参考，逐文件超时隔离）
bash mars/tests/run_upstream.sh
# 12-19 批次三轨道脚本
CUDA_VISIBLE_DEVICES=0 python tests/mars/grad_check_gdn.py bf16 fp16
pytest tests/ops/test_gated_delta.py tests/ops/test_solve_tril.py tests/ops/test_utils.py -q
python tests/models/test_modeling_gated_deltanet.py
```

测试条件：Mars GPU 真卡；需 export `HPCC_PATH`；算子梯度/上游 pytest 子集/模型级
E2E 全部通过，数值与参考实现在 bf16 噪声级内一致；需 einops（模型层另需
transformers）；逐项测试数据在 [AGENTS.md](AGENTS.md)，覆盖率清单在
`mars/reports/`。2026-12-24 功能测试轮：聚焦套件算子 111 通过 / API 37 通过 /
门控 10 通过（含 STATIC_WARPS 修复后的最终 wheel）。

## 运行

安装与运行环境建法（独立 venv 桥接 + SDK 环境变量）、厂商 oracle 对比流程见
[AGENTS.md](AGENTS.md)；Demo 案例（GDN 算子 + 模型生成）见
`mars/samples/gdn-demo/`；部署、Demo 与算子性能信息见 AGENTS.md 与
`mars/QUICK_START.md`。

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（MIT）；若对您的研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.