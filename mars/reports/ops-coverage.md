# 算子覆盖清单（ops-coverage）

> flash-linear-attention-mars（fla 0.5.0 → Mars HTHPCC，纯 Python + Triton）。
> 验证环境：Mars GPU 真卡（htcore1000，64-lane warp，64KB smem），SDK 3.10.2.6，
> torch 2.13.1（hcPyTorch），triton 3.6.0（hcTriton），Python 3.12。
> 判据：vs 包内 naive torch 参考（或跨实现参考）err_ratio = RMS(diff)/RMS(ref)
> （float64 度量），分 dtype 阈值（fp32 5e-3 / fp16 1.5e-2 / bf16 2.5e-2，反向放宽）；
> 上游 pytest 矩阵（tests/ops/，vs naive fp32 参考）为补充轨道。
> 测试代码：`mars/tests/test_ops_numeric.py`（一键：`bash mars/tests/run_all.sh`）。

**覆盖率：29/32 = 90.6%**（支持 29 族 / 范围内 32 族；不支持 3 族，原因逐条见下）。
状态四态：支持 ✅ / 不支持 ❌ / 初判不支持 ⏳ / 转支持 ⬆️（§5A）；
「初判不支持」不计入分母。范围外路径单列（不计分母）。

## 支持清单（✅ 真卡实测验证通过）

计数单位 = 算子族（fla/ops/ 子包）；模式级缺口在备注列注明。

| # | 算子族 | 已验证模式 | 判据与结果 | 备注 |
|---|---|---|---|---|
| 1 | gated_delta_rule（GDN） | chunk / fused_recurrent / varlen（fi_chunk）/ 反向 / 别名（chunk_gdn、fused_recurrent_gdn） | vs naive fp32 参考：fp32/fp16/bf16 前向+反向全过（o/dq/dk/dv err_ratio ≤ 5.5e-3）；native 触发 shape（bf16 K=128 chunk64）Triton 回退与 enable_hpcc_kernel=False 逐位一致 | 核心族；厂商 native 路径数值等价另见 12-19 厂商对照 |
| 2 | delta_rule | chunk / fused_recurrent / varlen / 反向 | chunk vs fused_recurrent（fp32 参考）：fp16/bf16 err ≤ 7e-3；varlen bf16 err 4.6e-3 | fused_chunk_delta_rule 上游已弃用（NotImplementedError，有意保留上游行为） |
| 3 | simple_gla | chunk / fused_recurrent / parallel | vs naive：fp32/bf16 全过（err ≤ 2.5e-3） | parallel fp32 模式 ❌：smem 90112B > 64KB 硬件上限（bf16 可用） |
| 4 | gla | chunk / fused_recurrent | vs naive_recurrent_gla：fp32/bf16 err ≤ 2.9e-3 | fused_chunk_gla 为 kwargs 直通包装 |
| 5 | linear_attn | chunk / fused_recurrent / fused_chunk | vs naive：fp32/bf16 err ≤ 3.8e-3 | — |
| 6 | comba | chunk / fused_recurrent | vs naive_chunk_comba：fp32 err ≤ 1.5e-3（recurrent 与 chunk 参考同判，上游契约） | — |
| 7 | hgrn | fused_recurrent | vs naive_recurrent_hgrn：fp32 err 4.3e-8 | x/g 为 (B,T,D) 3D 契约 |
| 8 | gsa | chunk / fused_recurrent | vs naive_recurrent_gsa：fp32 err ≤ 1.8e-3（含双状态 hkt/hvt） | — |
| 9 | kda | chunk 前向 / fused_recurrent | vs naive：fp32/bf16 err ≤ 1.2e-3 | chunk 反向 ❌：hcTriton MLIR→LLVM 转换缺口（编译器缺口，见不支持清单） |
| 10 | lightning_attn | chunk / fused_recurrent | 跨实现对拍 err ≤ 阈值（fp32） | — |
| 11 | retention | chunk / fused_chunk / fused_recurrent / parallel | 跨实现对拍（fused_recurrent 参考）：fp16 err ≤ 1.5e-3 | parallel 模式不返回 final state（上游契约，返回 None） |
| 12 | rwkv4 | fused_recurrent | 冒烟：输出/状态有限性（legacy 契约：w/u (B,C)、k/v (B,T,C)、state (B,3,T,C)） | 上游无测试；契约为实证反推 |
| 13 | rwkv6 | chunk / fused_recurrent | 跨实现对拍：fp32 err ≤ 阈值 | r 为第一参数（receive 语义） |
| 14 | rwkv7 | fused_recurrent / fused_mul_recurrent | fused_mul vs dplr recurrent 参考（上游契约映射：kk/a_scale）：bf16 err ≤ 阈值 | chunk 模式 ❌：hpcc.shfl.sync 缺口（fp32/bf16 均命中） |
| 15 | based | fused_chunk / parallel | vs naive_parallel_based：fp16 err ≤ 阈值 | q/k 特征维 ≤16（上游契约）；fp32 smem 超限 |
| 16 | abc | chunk | vs naive_recurrent_abc：fp32（head_first 布局） | — |
| 17 | gated_oja_rule | chunk / fused_recurrent | 跨实现对拍：fp16（v 需 l2 归一化，上游参考契约）err 6.4e-4 | 原始 randn v 在 fp16 下发散（参考与 kernel 同 NaN） |
| 18 | generalized_delta_rule（DPLR） | fused_recurrent | fp32 有限性验证 | chunk ❌：hpcc.shfl.sync 缺口（fp32/fp16 均命中） |
| 19 | generalized_delta_rule（IPLR） | chunk / fused_recurrent | 跨实现对拍（float64 度量）：fp32 err ≤ 阈值 | — |
| 20 | titans | chunk_titans_linear | 冒烟：前向+反向有限性 | — |
| 21 | ttt | chunk / fused_chunk | 跨实现对拍：fp32 err ≤ 2.2e-7 | — |
| 22 | mesa_net | chunk | vs naive_mesa_net_exact：fp16 err ≤ 阈值 | fp32 private memory 溢出（4KB/线程上限） |
| 23 | attn | parallel | vs naive_parallel_attn：fp16 err ≤ 阈值 | — |
| 24 | path_attn | parallel | vs naive_path_attn：fp32 err 2.1e-3 | — |
| 25 | forgetting_attn | parallel | vs naive_forgetting_attn：fp16 err ≤ 阈值 | fp32 smem 超限 |
| 26 | rebased | parallel | 冒烟：有限性 | 数值对拍参考不可用（上游无测试；包内 naive 与 kernel 语义不一致，全 scale 组合 err≈1.0 实证）——模型级使用验证 |
| 27 | nsa | parallel | 冒烟：有限性（HQ/H 组大小须为 16 倍数，上游契约） | 数值对拍由上游 test_nsa 承载（本环境 flash-attn 依赖面另计） |
| 28 | gated_delta_product | chunk | 接口+有限性（bf16，l2norm-in-kernel） | 包内 naive 参考在随机 Householder 输入下 NaN（实证，norm10/l2 均然）——数值对拍移交上游 pytest 矩阵 |
| 29 | ops/utils 通用原语 | chunk_local_cumsum / chunk_global_cumsum / softmax_fwd / softmax_bwd / solve_tril / pack/unpack（上游 pytest） | vs torch 参考：err ≤ 1e-4（cumsum/softmax 精确级） | mean_pooling ❌：MeanPoolingFunction.apply 参数计数不匹配（上游包装缺陷，实证 ValueError） |

## 不支持清单（❌ 已确认能力缺口，原因具体）

| # | 项 | 级别 | 原因 | 取证 |
|---|---|---|---|---|
| 1 | log_linear_attn（chunk_log_linear_attn） | 族级 | 编译器缺口：hcTriton `TritonGPUReduceDataDuplication` MLIR pass 失败（fp32/fp16 均命中）；包内 naive 参考可运行 | PassManager::run failed（mars/tests 实测，reproducer 落盘） |
| 2 | moba（parallel_moba） | 族级 | 依赖缺口：转调外部 flash-attn 包（flash_attn_varlen_func），真机安装的 flash-attn 与 fla 0.5.0 调用契约不匹配（ValueError: expected 4 unpack） | mars/tests 实证；接口存在性由 API 契约覆盖 |
| 3 | deltaformer（deltaformer_attn） | 族级 | 依赖缺口：转调外部 flash-attn 包，环境未安装（ImportError: Please install Flash Attention） | mars/tests 实证 |
| 4 | KDA chunk 反向（chunk_kda bwd） | 模式级 | 编译器缺口：hcTriton MLIR→LLVM 转换失败（fla/ops/kda/chunk_bwd.py ConvertTritonGPUToLLVM pass；与 flash-kda-mars 先例 hpcc.shfl.sync 同族） | EXPECTED_FAIL 用例常驻（PassManager::run failed）；KDA 可用路径 = chunk 前向 + fused_recurrent |
| 5 | chunk_dplr_delta_rule | 模式级 | 编译器缺口：hcTriton `hpcc.shfl.sync` 未注册（MLIR→LLIR；fp32/fp16 均命中）；fused_recurrent 路径可用 | fp32_gap_probe 用例常驻 |
| 6 | chunk_rwkv7 | 模式级 | 编译器缺口：同上 hpcc.shfl.sync（fp32/bf16 均命中）；fused_recurrent / fused_mul_recurrent 可用 | 同上 |
| 7 | parallel_simple_gla（fp32 模式） | 模式级 | 硬件门控：smem 需求 90112B > 64KB 硬件上限（bf16 模式可用） | OutOfResources 实测 |
| 8 | mean_pooling（fla/ops/utils） | 原语级 | 上游缺陷：MeanPoolingFunction.apply 参数计数不匹配（ValueError: expected 4 got 3，autograd 包装层） | mars/tests 实测 |
| 9 | RWKV6/RWKV7 层（fla.layers） | 接口级 | 平台构建缺口：平台 torch 缺 LAPACK（torch.geqrf 不可用，层初始化正交初始化路径） | api 契约套件实测（GAP）；算子层 fused_recurrent_rwkv6/7 不受影响 |
| 10 | 厂商 native 扩展 fla_hpcc（4 个 GDN chunk kernel） | 性能面 | 无源码随附（厂商私有 .so，不可源码移植）→ 有意裁剪；等价 Triton 路径覆盖全部功能（数值等价已验证），bf16 K=128/256 峰值性能低于 native | 12-19 厂商对照：bf16 噪声级一致（o err_ratio 3.73e-5） |

## 初判不支持（⏳ 待深挖，不计入分母）

| 项 | 初判依据 | 疑似原因 | 后续方向 |
|---|---|---|---|
| parallel_attn 反向（fp16，上游 test_attn 个别参数组） | 上游矩阵 test_attn 首跑即见 dq diff=82.375 / ratio=2.84（前向 o 通过） | 待深挖：疑似 fp16 反向归约精度或 kernel 配置问题 | 上游 test_attn 子集单列深挖（不在本轮有界矩阵内） |

## 转支持记录（⬆️）

| 项 | 初判 | 转支持 | 根因 | 适配方案 | 验证 |
|---|---|---|---|---|---|
| FusedKLDivLoss / FusedLinearCrossEntropyLoss（fla.modules） | 初判不支持：launch 报 invalid configuration argument | 本轮（功能测试会话） | 两文件硬编码 `STATIC_WARPS = 32`（非 AMD 分支），64-lane warp 下 32×64=2048 线程 > 1024 线程上限——与适配清单第 5 项（32-warp autotune 裁剪）同族、此前遗漏（两文件用常量而非 autotune 列表，未被批量扫描覆盖） | `STATIC_WARPS = 16`（fla/modules/fused_kl_div.py、fused_linear_cross_entropy.py） | 真卡前向+反向有限性通过（api 契约套件 37/0） |

## 范围外（不计分母，如实记录）

| 路径 | 原因 |
|---|---|
| fla/ops/cp/（context parallel 多卡路径） | 环境约束：需多卡 + torch.distributed；本轮单卡环境 |
| tilelang 后端（fla/ops/common/backends/tilelang/、fla/ops/kda/backends/tilelang/） | 依赖约束：需 tilelang 包（wheelhouse 无）；且 tilelang 在 Mars GPU 的可用性属另一移植面 |
| fused_chunk_delta_rule / fused_chunk_gla 等 fused_chunk 变体 | 上游弃用：chunk 变体抛 NotImplementedError（上游有意移除，保留上游行为） |

## 上游 pytest 矩阵（补充轨道，2026-12-24 真机实测）

> 定位：聚焦套件（vs 包内 naive 参考、分 dtype 阈值）之外的**补充轨道**——上游
> tests/ops/ 14 文件有界子集（vs naive fp32 参考、逐用例容差更严），逐文件超时
> 隔离（`mars/tests/run_upstream.sh` + `TEST_FILES`）。目的：暴露聚焦套件未覆盖面
> （fp16 chunk 路径全形状、varlen、更多 shape 组合）。**不重排既有四态清单**；
> 本轨道新发现单列「待深挖」，不直接改写支持/不支持清单。

复现（真机 GPU1 + flock；首跑含 2.13.1 线缓存再热身成本，大文件 ~10-27 min）：

```bash
# 真机：14 文件子集（run_all.sh --upstream 同款清单），逐文件 1800s 超时
CUDA_VISIBLE_DEVICES=1 PYTHON=~/venv-fla/bin/python PER_FILE_TIMEOUT=1800 \
  TEST_FILES="tests/ops/test_gated_delta.py tests/ops/test_delta.py \
tests/ops/test_simple_gla.py tests/ops/test_gla.py tests/ops/test_linear_attn.py \
tests/ops/test_retention.py tests/ops/test_rwkv6.py tests/ops/test_kda.py \
tests/ops/test_comba.py tests/ops/test_hgrn.py tests/ops/test_gsa.py \
tests/ops/test_solve_tril.py tests/ops/test_utils.py tests/ops/test_index.py" \
  bash mars/tests/run_upstream.sh
```

### 矩阵结果（14 文件 × 通过数；2026-12-24 真机，SDK 3.10.2.6 线）

| # | 上游测试文件 | 结果 | 耗时 | 备注 |
|---|---|---|---|---|
| 1 | test_gated_delta | **62 passed**（退出段错误，见下注） | 14:39 | 用例全过；进程退出阶段 segfault（teardown），12-19 批次日志无此现象 |
| 2 | test_delta | **10 passed** | 11:30 | — |
| 3 | test_simple_gla | 35 passed / **7 failed** / 4 skipped | 11:58 | 失败全 fp16：6 = chunk bwd dq NaN，1 = D100 varlen fwd o NaN |
| 4 | test_gla | 17 passed / **5 failed** | 9:12 | 失败全 fp16：bwd dk err 1.6-5.2% + 个别 fwd o err（最高 7.2%）/ D100 varlen |
| 5 | test_linear_attn | 18 passed / **6 failed** | 5:01 | 5 = fp16 chunk bwd dq NaN；1 = **fp32** normalize split-resume o 不一致（新） |
| 6 | test_retention | 17 passed / **7 failed** | 10:40 | 失败全 fp16：chunk bwd dq err ratio 2.1-8.5%（> 0.5% 容差；fwd o/ht 过） |
| 7 | test_rwkv6 | 6 passed / **4 failed** | 12:36 | 失败全 fp16：bwd dq 2.0% + dk 发散（ref≈0，ratio inf）+ 个别 fwd o 2.2% |
| 8 | test_kda | 55 passed / **8 failed** / 6 skipped | 26:37 | 8 失败全 fp16 chunk/varlen = **已知 KDA chunk bwd 编译缺口**（hcTriton MLIR→LLVM，日志 14 处 pass 错误；与不支持清单 #4 一致） |
| 9 | test_comba | **23 passed** | 4:39 | — |
| 10 | test_hgrn | **13 passed** | 2:05 | — |
| 11 | test_gsa | 18 passed / **3 failed** / 5 skipped | 6:47 | 失败全 fp16 **chunk 前向**：1 = o NaN，2 = o err 4.5%（新） |
| 12 | test_solve_tril | **10 passed** | 1:38 | — |
| 13 | test_utils | **50 passed** | 14:21 | — |
| 14 | test_index | **37 passed** | 0:00.12 | — |

**合计：371 passed / 40 failed / 15 skipped**；文件级 7 个全过（delta/comba/hgrn/
solve_tril/utils/index + gated_delta 用例全过但退出段错误）。

### 失败定性（本轮新发现，待深挖——不改写既有四态清单）

1. **fp16 chunk 路径数值缺口（主模式，跨 6 族）**：simple_gla/gla/linear_attn/
   retention/rwkv6/gsa 的 fp16 chunk（含 varlen）前向和/或反向超容差或 NaN——
   表现因族而异：bwd dq/dk NaN（simple_gla/gla/linear_attn）、bwd err ratio
   2-8.5% 超容差（retention/rwkv6）、fwd o NaN/4.5-7.2%（gsa/gla 个别/rwkv6 个别）。
   **fp32/bf16 同形状全过**（含本矩阵 fp32 用例与聚焦套件）→ fp16 特有
   （范围/精度）。聚焦套件对这几族的 fp16 结论仅覆盖其已测范围（如 retention 的
   「fp16 err ≤ 1.5e-3」为 fwd/跨实现对拍口径，不含 chunk bwd dq 全形状）——
   与本矩阵不矛盾，是覆盖面差异。**待深挖**：fp16 中间量范围（65504 上限）/
   kernel 配置；conftest NaN 投毒防护在位（NaN 或为未写入缓冲读出，机制待辨）。
2. **D100（非 2 幂 head dim）varlen fp16**：simple_gla/gla/rwkv6 的 D100 varlen
   用例失败（o NaN 或超容差）——非 2 幂 head dim padding 路径 fp16 面。
3. **linear_attn fp32 normalize split-resume 不一致**（1 例）：normalize=True 下
   chunk 路径两段 split + initial_state 续跑与整段跑 o 不一致（fp32，非精度噪声）
   ——split-resume 状态传递路径疑点，待深挖。
4. **KDA chunk bwd 编译缺口（8 例）**：已知缺口（不支持清单 #4），上游矩阵复确认；
   KDA 可用路径不变（chunk 前向 + fused_recurrent）。
5. **test_gated_delta 退出段错误**：62/62 用例通过后进程 teardown 阶段 segfault
   （12-19 批次同文件日志退出干净；torch 升级 2.13.1 后新现象，疑 hcTriton/torch
   上下文清理）——用例结果有效，单列观察。

### 与聚焦套件覆盖率结论的关系

矩阵**不改变** 29/32 算子族覆盖率结论（聚焦套件口径：fp32/bf16 主面 + 通用原语）；
新发现集中为 **fp16 chunk 路径待深挖缺口面**（模式 1-3）+ 已知缺口复确认（模式 4）。
fp16 全形状反向若要纳入支持面，需专项深挖后按 §5A 转支持机制回写本清单。

## 复现

```bash
# 真机（GPU 排队 + HPCC_PATH 自动 export 于脚本内）
CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh          # 三套件（含本清单算子轨）
CUDA_VISIBLE_DEVICES=1 PYTHON=~/venv-fla/bin/python bash mars/tests/run_upstream.sh  # 上游 pytest 矩阵
```