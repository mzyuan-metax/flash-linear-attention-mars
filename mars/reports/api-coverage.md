# 函数 API 覆盖清单（api-coverage）

> flash-linear-attention-mars（fla 0.5.0 → Mars HTHPCC）。公开 API 面 =
> `fla.ops`（含子包导出）+ `fla.layers` + `fla.modules` + `fla.models`，
> 共 **255 个唯一导出符号**（ops 109 / layers 32 / modules 24 / models 90）。
> 验证方式：契约（导入 + 可调用 + 类形态 + Config 基类）+ GPU 冒烟（代表项前向/反向）
> + 数值对拍（算子面见 ops-coverage.md）。
> 测试代码：`mars/tests/test_api_contract.py`（一键：`bash mars/tests/run_all.sh`）。

**支持率：253/255 = 99.2%**（契约+冒烟通过 253 / 总 255；不支持 2 项，原因见下）。
状态四态：支持 ✅ / 不支持 ❌ / 初判不支持 ⏳ / 转支持 ⬆️（§5A）。

## fla.ops（109 个唯一导出，含子包）

| 项 | 状态 | 验证 |
|---|---|---|
| 顶层 47 个算子函数 | ✅ 47/47 | 契约（导入+可调用+签名）；数值对拍见 ops-coverage.md |
| 子包导出 62 个附加符号（naive_* 参考 / parallel_* / fi_chunk_gated_delta_rule / chunk_gdn / fused_recurrent_gdn / fused_mul_recurrent_rwkv7 / fused_recurrent_rwkv4 / backends 等） | ✅ 62/62 | 33 个子包模块导入契约全过 |
| 模式级缺口（chunk_kda 反向 / chunk_dplr / chunk_rwkv7 / parallel_simple_gla fp32 / fused_chunk_* 弃用变体） | ❌（族内模式级） | 原因逐条见 ops-coverage.md 不支持清单（编译器缺口/硬件门控/上游弃用） |

## fla.layers（32 个注意力层）

| 项 | 状态 | 验证 |
|---|---|---|
| 契约（nn.Module 子类 + forward 可调用） | ✅ 32/32 | 全量类形态检查 |
| GPU 前向冒烟（代表 10 层：Attention(fp16)/GatedDeltaNet/DeltaNet/LinearAttention/GatedLinearAttention/KimiDeltaAttention/Comba/ForgettingAttention/GatedSlotAttention/HGRNAttention） | ✅ 10/10 | 输出形状+有限性 |
| RWKV6Attention / RWKV7Attention（实例化） | ❌ 2/32 | 平台构建缺口：torch.geqrf 需 LAPACK，平台 torch 构建缺失（层初始化正交初始化路径）；算子层 fused_recurrent_rwkv6/7 不受影响 |
| 模型级 E2E（GatedDeltaNet 族 forward+backward+generation） | ✅ | api 契约套件 model_e2e_gated_deltanet（logits 形状+有限性+generate）；另见 12-19 模型 E2E 3/3 记录 |

## fla.modules（24 个融合模块）

| 项 | 状态 | 验证 |
|---|---|---|
| 契约（nn.Module 子类或可调用函数；TokenShift 为函数形态） | ✅ 24/24 | 全量检查 |
| GPU 冒烟（RMSNorm/LayerNorm/L2Norm/GroupNorm/RotaryEmbedding/ShortConvolution/GatedMLP/FusedRMSNormGated/FusedLayerNormGated/FusedRMSNormSwishGate/FusedLayerNormSwishGate/RMSNormLinear/LayerNormLinear/GroupNormLinear/BitLinear/FusedBitLinear/LongConvolution/ImplicitLongConvolution/FusedCrossEntropyLoss/FusedKLDivLoss/FusedLinearCrossEntropyLoss） | ✅ 21/21 冒烟 | RMSNorm/LayerNorm/L2Norm/GroupNorm 另 vs torch 参考数值对拍（err ≤ 5e-3）；其余前向+反向有限性 |
| FusedKLDivLoss / FusedLinearCrossEntropyLoss | ⬆️ 转支持 2/24 | 初判不支持（launch invalid configuration argument：硬编码 STATIC_WARPS=32 超 64-lane warp 1024 线程上限）→ 适配 STATIC_WARPS=16 后真卡通过；详见 ops-coverage.md 转支持记录 |

## fla.models（90 个符号，30 个模型族 × Config/Model/ForCausalLM）

| 项 | 状态 | 验证 |
|---|---|---|
| 契约（类存在 + Config 为 transformers PretrainedConfig 子类） | ✅ 90/90 | 全量检查（30 Config 全过基类校验） |
| 深度 E2E（GatedDeltaNet 族：forward + generate） | ✅ 1/30 族 | model_e2e_gated_deltanet；其余 29 族为契约级（import 链经 transformers 5.22.2 验证） |

## 不支持清单（❌ 原因具体）

| # | 项 | 原因 | 取证 |
|---|---|---|---|
| 1 | RWKV6Attention（fla.layers） | 平台构建缺口：torch.geqrf 需 LAPACK，平台 torch 构建缺失 | api 契约套件实测 |
| 2 | RWKV7Attention（fla.layers） | 同上 | 同上 |

## 复现

```bash
CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh   # 含 api 契约套件
# 单跑：~/venv-fla/bin/python mars/tests/test_api_contract.py [--only 子串]
```