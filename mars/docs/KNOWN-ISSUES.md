# KNOWN-ISSUES — 已知问题与规避

> 与「不支持项」（能力缺口，见 mars/reports/）分开记录。状态：待深挖 / 已规避 /
> 已转支持。

| # | 现象 | 根因 | 规避 | 影响版本 | 上游缺陷? | 状态 |
|---|---|---|---|---|---|---|
| 1 | `import torch` 报 `cannot import name 'hpcc' from 'torch._inductor.config'` | 平台 torch `USE_HPCC = bool(os.getenv("HPCC_PATH"))`，HPCC_PATH 未设或晚于 import torch | 测试脚本文件头自动 export HPCC_PATH（先于 import torch）；运行前 `export HPCC_PATH=/opt/hpcc` | 全部 | 否（平台约定） | 已规避 |
| 2 | launch 报 `invalid configuration argument`（FusedKLDivLoss / FusedLinearCrossEntropyLoss） | 硬编码 STATIC_WARPS=32 超 64-lane warp 1024 线程上限 | STATIC_WARPS=16（已修复，见 PORT-HISTORY 转支持记录） | ≤2026-12-24 轮 | 否（移植适配缺口） | 已转支持 |
| 3 | KDA chunk 反向编译失败（PassManager::run failed，fla/ops/kda/chunk_bwd.py ConvertTritonGPUToLLVM） | hcTriton MLIR→LLVM 转换缺口（与 flash-kda-mars 先例 hpcc.shfl.sync 同族） | KDA 可用路径 = chunk 前向 + fused_recurrent；bwd 如实记录不可绕 | 全部 | 否（工具链缺口） | 待深挖（上游栈） |
| 4 | chunk_dplr_delta_rule / chunk_rwkv7 编译失败（hpcc.shfl.sync unknown op，fp32/fp16/bf16 均命中） | hcTriton `hpcc.shfl.sync` 未注册（MLIR→LLIR） | 用 fused_recurrent / fused_mul_recurrent 路径；chunk 缺口如实记录 | 全部 | 否（工具链缺口） | 待深挖（上游栈） |
| 5 | chunk_log_linear_attn 编译失败（TritonGPUReduceDataDuplication pass） | hcTriton MLIR pass 缺口（fp32/fp16 均命中） | 包内 naive 参考可用作语义参照；Triton 路径如实记录不可用 | 全部 | 否（工具链缺口） | 待深挖（上游栈） |
| 6 | parallel_moba 调用报 `ValueError: too many values to unpack (expected 4)` | parallel_moba 转调外部 flash-attn 包（flash_attn_varlen_func），真机安装的 flash-attn 与 fla 0.5.0 调用契约不匹配 | MoBA 功能经 fla.layers.MoBA 层在匹配 flash-attn 环境使用；本环境如实记录 | 全部 | 否（依赖契约） | 待深挖 |
| 7 | deltaformer_attn 报 `ImportError: Please install Flash Attention` | 同 #6 依赖面：环境未装 flash-attn | 同上 | 全部 | 否（依赖） | 待深挖 |
| 8 | RWKV6/RWKV7 层实例化报 `torch.geqrf ... requires LAPACK` | 平台 torch 构建缺 LAPACK；层初始化走正交初始化（geqrf） | 算子层 fused_recurrent_rwkv6/7 / chunk_rwkv6/7 不受影响；层 API 如实记录 | 全部 | 否（平台构建缺口） | 待深挖 |
| 9 | `MeanPoolingFunction.apply` 报 `not enough values to unpack (expected 4, got 3)` | 上游 autograd 包装参数计数不匹配（fla/ops/utils/pooling.py） | 不用 mean_pooling 公共包装；如需池化用 torch 原语 | 全部 | 是（上游包装缺陷） | 待深挖 |
| 10 | 上游 test_attn 个别参数组反向 dq diff=82.375 / ratio=2.84（前向 o 通过，fp16） | 待深挖：疑似 fp16 反向归约精度或 kernel 配置 | 初判不支持（待深挖），不计入覆盖率分母 | 2026-12-24 轮观测 | 待定 | 待深挖 |
| 11 | fp32 大 tile 配置 `OutOfResources: shared memory`（parallel_simple_gla fp32 / based fp32 / oja fp32 / retention fp32 / forgetting fp32 / mesa fp32 private memory） | 64KB smem / 4KB 每线程 private memory 硬件上限 | 用 fp16/bf16 路径（上游测试矩阵同口径）；配置空间已裁剪处见 AGENTS.md 适配清单第 5/6 项 | 全部 | 否（硬件门控） | 已规避（dtype 级） |
| 12 | gated_delta_product 包内 naive 参考在随机 Householder 输入下 NaN | 参考实现数值发散（norm10/l2 组合均实证）；Triton chunk 路径输出有限 | 数值对拍移交上游 pytest 矩阵（test_gated_delta_product） | 全部 | 待定（参考侧） | 待深挖 |
| 13 | 公共 `chunk_gated_delta_rule` 的 `chunk_size`/`enable_hpcc_kernel` kwargs 被 `**kwargs` 吞掉、不转发至门控内部调用（门控恒见默认值） | 公共 API 未接线内部门控参数（上游结构） | 门控行为测试直接调内部函数（chunk_fwd_o / fwd_intra）；本树无 native 扩展，门控恒落 Triton，功能无影响 | 全部 | 待定（上游接口面） | 已记录 |
