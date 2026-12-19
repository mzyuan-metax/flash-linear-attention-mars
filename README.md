# flash-linear-attention-mars

## 概述

flash-linear-attention（fla）是基于 Triton 的因果线性注意力算子库：覆盖 gated delta
rule、delta rule、GLA、KDA、linear attention、RetNet、RWKV 等 40+ 算子族，并提供
`fla.layers` PyTorch 层与 `fla.models` HuggingFace 风格模型实现。本仓库是其
Mars HTHPCC（hpcc）源码移植版：纯 Python + Triton 包（hcTriton JIT 编译，无 native
扩展），保持上游算法与接口，并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)（MIT）。
> **Mars 版本**：`flash-linear-attention0.5.0-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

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

**不支持 / 已知限制**：
- 厂商 native GDN 加速扩展（`fla_hpcc`）无源码、不可移植：以等价 Triton 路径覆盖；
  bf16 GDN chunk（K=128/256）峰值性能低于 native 路径
- KDA chunk 反向不可编译（hcTriton 工具链缺口，本树不可绕）；KDA 可用路径 =
  fused_recurrent（前向）+ chunk 前向
- torch.compile 不可用（mars torch inductor 缺口）；`FLA_USE_CUDA_GRAPH` 未验证、
  默认关闭
- 未做真卡验证的面：`fla/ops/cp/` 多卡路径、conv 的 cp/cuda 子路径、tilelang
  backend、nsa/moba/path_attn/titans/ttt 等算子族（详见 AGENTS.md）
- 上游全量测试矩阵未全跑（已验证面 = 主干算子子集 + 模型 E2E）

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.5.0 | 全量算子面 Triton 移植 + 真卡三轨道验证（oracle 对比/精度门/广谱探针） |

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
CUDA_VISIBLE_DEVICES=0 python tests/mars/grad_check_gdn.py bf16 fp16
pytest tests/ops/test_gated_delta.py tests/ops/test_solve_tril.py tests/ops/test_utils.py -q
python tests/models/test_modeling_gated_deltanet.py
```

测试条件：Mars GPU 真卡；需 export `HPCC_PATH`；算子梯度/上游 pytest 子集/模型级
E2E 全部通过，数值与参考实现在 bf16 噪声级内一致；需 einops（模型层另需
transformers）；逐项测试数据在 [AGENTS.md](AGENTS.md)。

## 运行

安装与运行环境建法（独立 venv 桥接 + SDK 环境变量）、厂商 oracle 对比流程见
[AGENTS.md](AGENTS.md)；部署、Demo 与算子性能信息见 AGENTS.md。

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（MIT）；若对您的研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.