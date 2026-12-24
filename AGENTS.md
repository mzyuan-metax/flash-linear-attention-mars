# AGENTS.md — flash-linear-attention-mars

flash-linear-attention（fla）0.5.0 在 **Mars GPU / HTHPCC（hpcc/mars）栈**
上的源码移植树。纯 Python + Triton 包（hcTriton JIT），**无 CUDA C++/native
extension**。

- **上游源**：`https://github.com/fla-org/flash-linear-attention`（MIT），
  移植基线 **tag `v0.5.0`**（commit `3a9ce1c`，`__version__ = "0.5.0"`）。
- **目标参照**：厂商预编 wheel
  `flash_linear_attention-0.5.0+mars3.10.2.6torch2.13-cp312-cp312-linux_x86_64.whl`
  （wheel=源码移植目标参照，非直接使用物）。本树 Python/Triton 面与厂商 wheel
  逐文件对齐（372 个 .py 全量一致 + 厂商新增文件），native 扩展除外（见下）。
- **验证环境**：Mars GPU（htcore1000，64-lane warp，64KB smem）真卡 ×2，
  HTHPCC SDK 3.10.2.6，torch 2.13.1+torch2.13.1.hpcc3.10.2.6（hcPyTorch；
  12-19 批次为 2.13.0+mars3.10.2.6，环境已升级，功能面无差异），
  triton 3.6.0+mars3.10.2.6（hcTriton），Python 3.12（conda base），
  transformers 5.22.2（模型层 import 链需要；op 级验证不依赖）。
  真卡功能验证全部通过（见「验证数据」）。


> **Mars 版本**：`flash-linear-attention0.5.0-hpcc3.10.2.6`。

## 厂商 wheel 勘察结论（路线决策依据）

1. **模块面**：wheel 共 378 条目 = 完整 fla 包（`fla/` 372 个 .py：layers/
   models/modules/ops 全量，与上游 v0.5.0 文件清单一致）+ 1 个 native 扩展
   `fla_hpcc.cpython-312-x86_64-linux-gnu.so`（45.8MB，未 strip、无 DWARF）
   + dist-info。**不是子集裁剪**——目标面 = 全库。
2. **native 扩展内容**（`nm -D`/strings 证据）：仅 4 个导出函数，全部属于
   GDN chunk 管线的性能加速：`chunk_fwd_o`、`chunk_gated_delta_rule_fwd_h`、
   `chunk_gated_delta_rule_bwd_dhu`、`chunk_gated_delta_rule_fwd_kkt_solve`
   （模板内核 `fla_hpcc::HpccChunkForwardOI<__hpcc_bfloat16,...>` 等，
   pybind11 绑定）。**无源码随附**（wheel 内无 csrc、.so 无调试信息）。
3. **native 调用面**：Python 侧仅 3 个文件 `import fla_hpcc`
   （`fla/ops/common/chunk_delta_h.py`、`fla/ops/common/chunk_o.py`、
   `fla/ops/gated_delta_rule/chunk_fwd.py`），每处都有完整 Triton 回退分支
   （`is_hpcc_kernel_capable()` 门控：`enable_hpcc_kernel=True` 默认开，
   但仅 bf16 + chunk_size=64 + K∈{128,256}（bwd_dhu 另需 h0/dht 为 None）
   才走 native；其余一切 shape/dtype 走 Triton）。
4. **厂商 Python 面相对上游 v0.5.0 的差异**（18 个文件改动 + 2 个新增，
   全量 diff 已核对）：
   - `fla/utils.py`：`device = 'cuda'` 硬编码（hcTriton 后端命名）。
   - `fla/debug_log.py`（新增）：`HC_FLASH_LINEAR_LOG` 环境变量门控的调用
     日志；配套 `log_call` 埋点散布在 GDN/common/utils 各入口。
   - `fla/ops/kda/chunk_inter.py`（新增，188 行 Triton kernel）：厂商 wheel 内
     **孤儿文件**（无任何 import 引用），为面一致保留。
   - `fi_chunk_gated_delta_rule`（`fla/ops/gated_delta_rule/chunk.py` 新增）：
     flashinfer 风格 varlen prefill GDN API（上游无此函数），内部转调
     `chunk_gated_delta_rule`。
   - cu_seqlens/chunk_indices 的 int32→int64 强制转换（hcTriton 索引要求）。
   - autotune 调优：num_stages 收敛到 [1]（chunk_delta_h/fused_chunk）、
     num_warps/块大小列表裁剪（l2norm、conv kernels、chunk_o 的
     BK/BV/num_warps/num_stages 全组合 + hcTriton 特有的
     `pipeline='basic'/scenario='mla'` 配置键）、cp/chunk_delta_h 的 autotune
     key 缩减。
   - GDN 4 处 native 快路径分支（见上）。
   - `fi_chunk_gated_delta_rule` 存在返回契约 bug：`output_final_state=False`
     时 `return final_state`（恒为 None），与其 docstring 矛盾——本树已修复
     为 `return o`（见适配清单 4）。

## 路线决策（为什么是纯 Triton）

1. **fla 本体即 Triton 库**：上游无 CUDA C++ 源码（无 csrc/），全部 kernel 为
   `@triton.jit`。移植面 = hcTriton 兼容性，不存在 cu-bridge/CUDA 编译问题。
2. **native `fla_hpcc` 不可源码移植**：45.8MB .so 无源码、无 DWARF、模板内核
   为厂商私有（`HpccChunkForwardOI` 等命名空间）；从二进制重建 4 个 GDN chunk
   kernel（含 wGMMA 级 tile 管线）不具可行性。其功能等价的 Triton 实现就在
   同一代码库内（回退分支），**正确性已验证等价**（bf16 K=128 GDN chunk：
   本树 Triton vs 厂商 native，o max_abs=1.22e-4 / err_ratio=3.73e-5，
   bf16 噪声级；ht 逐位一致）。
3. **hcTriton 缺口实测**（本任务逐 kernel 探测结论）：
   - **bf16 tile 归约 lowering 缺口**（MLIR→LLIR
     `builtin.unrealized_conversion_cast i16 to bf16`）：命中
     `chunk_bwd_kernel_dqkwg`（GDN/delta_rule/comba/simple_gla 的 chunk 反向
     共用核）。**已绕**：`b_h`/`b_dh` 乘积前提升 fp32（fp32 累加，语义不变、
     精度更高），bf16 反向恢复且梯度 vs fp32 参考 err_ratio ≤ 5.1e-3。
     厂商 wheel 自身在该 SDK 上同路径编译失败（同错误）——本树为功能超集。
   - **`hpcc.shfl.sync` 未注册缺口**（MLIR→LLIR 层）：前例 flash-kda-mars
     实证 KDA chunk intra kernel 全配置不可编译；本任务实测 **GDN chunk 全系
     kernel（kkt_solve/fwd_h/fwd_o/dv_local/dhu/dqkwg/prepare_wy/recompute_w_u）
     在 Mars GPU 全部编译通过**——该缺口是特定布局转换（tile 乘积 feeding
     trans/dot）触发，非 chunk 家族普遍问题。KDA chunk 路径状态见
     `tests/mars/probe_bwd_sweep.py` 实测。
   - bf16 tile 级 `tl.sum` 缺口的 flash-prefill-mars 先例记录与本任务定位
     一致（同一 lowering 面）。

## 构建（wheel）

无需 GPU、无需 cu-bridge，任何有 setuptools 的机器可构建：

```bash
cd <tree-root>
python3 setup.py bdist_wheel -d dist
# 与厂商 wheel 平台标签对齐（可选）：
python3 -m wheel tags --python-tag cp312 --abi-tag cp312 \
    --platform-tag linux_x86_64 dist/*-py3-none-any.whl
# 产物: dist/flash_linear_attention-0.5.0+mars3.10.2.6torch2.13-cp312-cp312-linux_x86_64.whl
```

`setup.py` 版本固定 `0.5.0+mars3.10.2.6torch2.13`；包内容 = `fla/`（372 个
.py），无扩展模块、无 package_data。

## 安装与运行（离线真卡机）

运行依赖 torch（hcPyTorch）+ triton（hcTriton）+ einops；模型层另需
transformers。**不要往共享 `~/fa-venv` 里 pip install**；用独立 venv +
`.pth` 借用 fa-venv site-packages（flash-kda-mars 先例模式）：

```bash
# 一次性：建独立 venv（基于 fa-venv 的 python）
~/fa-venv/bin/python -m venv --system-site-packages ~/venv-fla
echo "$HOME/fa-venv/lib/python3.12/site-packages" \
    > ~/venv-fla/lib/python3.12/site-packages/_fa_venv.pth
# transformers 栈（模型层 import 链需要；op 级验证可省）
~/venv-fla/bin/pip install --no-index --no-deps \
    <transformers/tokenizers/safetensors/huggingface_hub/regex/requests/
     tqdm/certifi/charset_normalizer/idna/urllib3/httpx2/httpcore2/
     httpx_sse/anyio/sniffio/h11/httpx2_jsfetch  wheels>
# 装本 wheel（离线、不解析依赖）
~/venv-fla/bin/pip install --no-index --no-deps \
    ~/fla-wheels/flash_linear_attention-0.5.0+mars3.10.2.6torch2.13-cp312-cp312-linux_x86_64.whl

# 运行环境（triton mars driver 依赖 HPCC_PATH 定位 SDK include/lib）
export HPCC_PATH=/opt/hpcc
export PATH=/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib:/opt/hpcc/lib64
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
ht-smi   # 先确认目标卡空闲
CUDA_VISIBLE_DEVICES=0 ~/venv-fla/bin/python tests/mars/grad_check_gdn.py bf16 fp16
```

厂商 oracle 对比（可选）：同法建 `~/venv-fla-vendor`（装厂商 wheel，只读参照），
两侧各跑 `tests/mars/oracle_dump.py --suite all --out X.pt`，再
`tests/mars/oracle_compare.py ours.pt vendor.pt`。

## 适配清单（上游/厂商 → 本树）

1. **基线对齐**：上游 v0.5.0 全量 + 厂商 wheel Python 面逐文件对齐（18 个
   厂商改动文件 + 2 个厂商新增文件原样保留：debug_log/log_call 埋点、
   chunk_inter.py、fi_chunk_gated_delta_rule、int64 索引转换、autotune 调优、
   `device='cuda'`）。
2. **fla_hpcc native 扩展移除**：3 处 `import fla_hpcc` 改为可选导入
   （`try/except ImportError` + `_FLA_HPCC_AVAILABLE` 旗标），4 处
   `is_hpcc_kernel_capable()` 门控叠加旗标检查；无 .so 时恒走 Triton 回退。
   `enable_hpcc_kernel` 参数面保留（与厂商签名一致）。
3. **chunk_bwd_kernel_dqkwg bf16 归约绕法**：`tl.sum(b_h * b_dh)` →
    `tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32))`（hcTriton i16→bf16
    lowering 缺口；fp32 累加语义不变）。影响面：GDN/delta_rule/comba/
    simple_gla 的 chunk 反向（bf16）。
4. **fi_chunk_gated_delta_rule 返回 bug 修复**：`output_final_state=False`
    分支 `return final_state`（None）→ `return o`（与 docstring/flashinfer
    契约一致；`output=` 预分配路径不受影响）。
5. **32-warp autotune 配置批量移除**（18 个文件）：Mars GPU 为 64-lane warp，
   num_warps=32 → 2048 线程/块，超出 1024 线程上限，launch 报
   `invalid configuration argument`。厂商已在 l2norm/conv kernels 做过同类
   裁剪但遗漏其余文件；本树按同一模式（保留 IS_AMD 条件结构、仅从非 AMD
   分支去掉 32）批量处理：`modules/activations.py`、`modules/rotary.py`、
   `modules/token_shift.py`、`modules/grpo.py`、`modules/fused_bitlinear.py`、
   `ops/utils/{index,logsumexp,pack,softmax}.py`、`ops/rwkv7/fused_{addcmul,k_update}.py`、
   `ops/kda/gate.py`、`ops/generalized_delta_rule/dplr/chunk_*.py`（6 个）。
6. **private memory 溢出绕法（4 KB/线程硬件上限）**：Mars GPU 系统级
   private memory（寄存器溢出区）上限为 **4 KB/线程**（`[HCR]
   hc_platform.cpp:91`，insmod mars.ko 的 pri_mem_sz 默认值），超限 kernel
   被 runtime 拒绝 launch，报错文案为误导性的
   `memory size or pointer value too large to fit in 32 bit`（真实原因为
   `[HCR] private memory size ... 4 KB/Thread, kernel request: N KB/thread`）。
   两处命中、两种绕法（均为 autotune 配置空间裁剪，不改 kernel 语义）：
   - `modules/activations.py`（sigmoid/logsigmoid/swish/swiglu 共 8 个
     elementwise kernel）：大 block × 少 warp 配置（B=8192 × num_warps=1 →
     128 元素/线程）溢出 6-7 KB/线程；配置空间加
     `bs <= 16 * 64 * num_warps` 上限（≤16 元素/线程）。模型级 E2E 的
     SwiGLU 反向即此问题（前向配置恰好未溢出）。
   - `modules/layernorm.py`（layer_norm_fwd/bwd_kernel，RMSNorm/LayerNorm
     共用）：大 D（≥512）时 [BT, BD] fp32 tile 叠加循环流水线
     （默认 num_stages=3）溢出 6 KB/线程；BT 裁至 [32, 64]、num_warps 裁至
     [4, 8] 并加 `num_stages=1`（与厂商对 chunk_delta_h/fused_chunk 的
     num_stages=[1] 调优同一模式）。generation（hidden=512）路径命中；
     hidden=256 的 test_modeling 恰好未命中。
   注：hcTriton autotune 对 launch 期 private memory 错误不做逐配置捕获，
   任一配置溢出即整个 autotune 失败——因此配置空间必须整体落在安全区。
7. **FLALayer 缓存层补齐 transformers>=5.x 抽象 API**（`models/utils.py`）：
   transformers 5.x 的 `CacheLayerMixin` 为 ABC，新增抽象方法
   `get_max_length()`；fla 0.5.0 的 `FLALayer` 未实现 → 任何带 KV cache
   的前向（生成/增量解码）在 cache 层实例化处 TypeError。按 transformers
   文档语义（线性注意力层无序列长度维 → 无上限）实现为 `return -1`
   （与既有 `get_max_cache_shape()` 一致）。厂商 wheel 同病（对照实测
   同错误）；本树修复后 GDN 模型 attn+cache 路径真卡通过。
8. **CI/开发设施删除**：`.github/`（9 个 workflow）、`.pre-commit-config.yaml`、
    `.flake8`、`benchmarks/`、`evals/`、`examples/`、`legacy/`、`scripts/`、
    `utils/`、`CONTRIBUTING.md`、`CITATION.cff`、`FAQs.md`。
9. **版本线**：`setup.py` 版本 `0.5.0+mars3.10.2.6torch2.13`；wheel 标签
    cp312-cp312-linux_x86_64（与厂商 wheel 面对齐；包本体为纯 Python）。
10. **验证设施新增**（`tests/mars/`）：oracle_dump/oracle_compare/
    grad_check_gdn/bisect_bwd/probe_bwd_sweep/model_bisect/swiglu_repro
    （全部无机器特定路径/凭据）。
11. **STATIC_WARPS=32→16 修复**（2026-12-24 功能测试轮，转支持）：
    `modules/fused_kl_div.py`、`modules/fused_linear_cross_entropy.py` 硬编码
    `STATIC_WARPS = 32`（非 AMD 分支）——与第 5 项同族（64-lane warp 下
    32×64=2048 线程 > 1024 上限，launch 报 `invalid configuration argument`），
    但这两处是**常量而非 autotune 列表**，未被第 5 项的批量扫描覆盖。
    修复为 `STATIC_WARPS = 16` 后两模块真卡前向+反向通过（api 契约套件复跑
    37/0）。教训：32-warp 排查需同时扫 autotune 配置列表与 STATIC_WARPS 常量。
12. **mars/tests 功能测试设施新增**（2026-12-24 功能测试轮）：
    `mars/tests/test_ops_numeric.py`（32 算子族 + 通用原语数值对拍，
    vs 包内 naive torch 参考/跨实现参考，float64 err_ratio 度量，
    四态记录 PASS/FAIL/EXPECTED_FAIL/GAP/SKIP）、
    `mars/tests/test_api_contract.py`（255 符号 API 面契约 + 模块/层 GPU 冒烟 +
    GDN 模型 E2E）、`mars/tests/test_gating_fallback.py`（native 门控决策表 +
    Triton 回退等价性）、`mars/tests/run_all.sh`（一键）、
    `mars/tests/run_upstream.sh`（上游 pytest 矩阵，逐文件超时隔离）、
    `mars/tests/vendor_compare.sh`（厂商 wheel 对照包装）。
    全部脚本文件头自动 export HPCC_PATH（先于 import torch），无机器特定
    路径/凭据。

## 真卡验证数据（Mars GPU，SDK 3.10.2.6，2026-12-19）

判据：vs 厂商 oracle max_abs ≤ 5e-2 且 err_ratio ≤ 1e-2（err_ratio =
RMS diff / RMS ref）；vs fp32 参考同口径；全部通过用例 stderr 零 HCR/ht
报错（grep 扫描确认）。输入构造：q/k fp32 randn → L2 normalize → 目标
dtype；v bf16/fp16 randn；beta=rand().sigmoid()；g=logsigmoid(rand fp32)；
固定种子逐用例可复现（`oracle_dump.py`）。

### 轨道 1：vs 厂商 oracle（同输入同种子，ours=本树 Triton）

| 用例 | ours 路径 | 厂商路径 | o max_abs | o err_ratio | ht | 结果 |
|---|---|---|---|---|---|---|
| gdn_chunk_bf16_k128 (B2 T512 H4 HV4) | Triton | **native fla_hpcc** | 1.22e-4 | 3.73e-5 | 逐位一致 | PASS |
| gdn_chunk_fp16_k128 (B2 T512 H4 HV4) | Triton | Triton | 0 | 0 | 逐位一致 | PASS |
| gdn_chunk_bf16_d64 (B1 T512 H2 HV2) | Triton | Triton | 0 | 0 | 逐位一致 | PASS |
| gdn_recurrent_bf16_state (B1 T256 H2 + bf16 state) | Triton | Triton | 0 | 0 | 逐位一致 | PASS |
| fi_gdn_varlen_bf16 (cu=[0,256,512]) | Triton | Triton | 3.05e-5 | 1.36e-5 | — | PASS |
| simple_gla_recurrent (B1 T256 H2 D64) | Triton | Triton | 0 | 0 | 逐位一致 | PASS |
| delta_rule_recurrent (B1 T256 H2 D64) | Triton | Triton | 0 | 0 | 逐位一致 | PASS |
| linear_attn_recurrent (B1 T256 H2 D64) | Triton | Triton | 0 | 0 | 逐位一致 | PASS |
| kda_recurrent_bf16_k128 (B1 T256 H2 HV2) | Triton | Triton | 0 | 0 | 逐位一致 | PASS |
| gdn_chunk_bwd_bf16_k128 (dq/dk/dv) | Triton（fp32 归约适配） | **编译失败**（同 SDK hcTriton 缺口） | — | — | — | ours PASS（轨道 2 佐证） |

注：bf16 K=128 GDN chunk 用例中厂商默认走 native 快路径（`enable_hpcc_kernel`
默认 True + dtype/shape 门控命中），本树走 Triton——两者在 bf16 噪声级一致，
证明 Triton 回退路径与厂商 native 实现数值等价。

### 轨道 2：vs fp32/naive 参考（精度门）

- **GDN chunk 梯度**（`grad_check_gdn.py`，B1 T512 H2 HV2 D128，vs 同种子
  fp32 前向+反向）：
  - bf16：o err=5.09e-3、dq err=4.87e-3、dk err=5.11e-3、dv err=4.83e-3 → PASS
  - fp16：o err=1.64e-3、dq err=1.59e-3、dk err=1.60e-3、dv err=1.95e-3 → PASS
- **上游 pytest 子集**（vs naive fp32 参考，conftest NaN 投毒防护生效）：
  - `tests/ops/test_gated_delta.py`（chunk/fused_recurrent，fp32/fp16，
    T≤2048，含反向）+ `tests/ops/test_solve_tril.py` + `tests/ops/test_utils.py`：
    **122/122 通过**（最终 wheel 复跑确认，33.57s 缓存热身；首轮 112 过 +
    10 个 pack/unpack 失败系旧 wheel 的 32-warp pack 配置所致，修复后复测
    10/10 过）。
- **模型级 E2E**（`tests/models/test_modeling_gated_deltanet.py`）：
  **3/3 通过**（170.92s，stderr 零 HCR）：
  - `test_modeling[L4-B4-T1024-H4-D64-use_l2warpTrue-torch.bfloat16]`
    （定长前向 + varlen 前向一致性 diff=0.000000 + 反向）PASS
  - `test_modeling[L4-B4-T1024-H4-D64-use_l2warpFalse-torch.bfloat16]` PASS
  - `test_generation[L2-B4-T2000-H8-D64-torch.float16]`（KV cache 增量解码）PASS
  该 E2E 覆盖 GDN 模型全链路：RMSNorm → short conv（triton causal_conv1d）→
  chunk GDN（l2norm-in-kernel + gate-in-kernel + A_log/dt_bias 安全门）→
  FusedRMSNormGated → GatedMLP（SwiGLU）→ 输出投影；generation 路径另覆盖
  fused_recurrent 解码 + FLACache 增量状态。

### 轨道 3：bf16 前向+反向广谱探针（`probe_bwd_sweep.py`，最终 wheel，缺口扫描）

| 探针 | 结果 |
|---|---|
| chunk_delta_rule（bf16 fwd+bwd） | OK（dqkwg 适配后） |
| fused_recurrent_delta_rule（bf16 fwd+bwd） | OK |
| chunk_simple_gla（bf16 fwd+bwd） | OK |
| fused_recurrent_simple_gla（bf16 fwd+bwd） | OK |
| chunk_kda（bf16 fwd+bwd） | **FAIL**：fwd 可编译；bwd kernel
  （`fla/ops/kda/chunk_bwd.py:125`）`ConvertTritonGPUToLLVM` pass 失败
  （hcTriton MLIR→LLVM 转换缺口，与 flash-kda-mars 先例的
  `hpcc.shfl.sync` 同族——特定布局转换触发，非 KDA 全路径） |
| fused_recurrent_kda（bf16 fwd-only，无 bwd 设计） | OK |
| chunk_linear_attn（bf16 fwd+bwd） | OK |
| fused_recurrent_linear_attn（bf16 fwd+bwd） | OK |

7/8 通过；唯一缺口为 KDA chunk 反向（hcTriton 工具链问题，本树不可绕，
如实记录；KDA 可用路径 = fused_recurrent（前向，flash-kda-mars 先例同结论）
+ chunk 前向）。

### stderr 零报错扫描

`dump-ours-final.log`、`dump-vendor-all.log`、`pytest-final.log`、
`grad-and-final.log` 等全部验证日志 grep `HCR|ATU trap|ht error|runtime
error|TRAP` 计数为 0（预期内的编译失败信息仅出现在厂商 wheel 的 bwd 用例，
为本树修复前/厂商侧的 hcTriton 缺口记录）。

## 功能测试轮（Mars GPU，SDK 3.10.2.6，2026-12-24）

环境同 12-19 批次（torch 已升级 2.13.1+torch2.13.1.hpcc3.10.2.6，功能面无
差异）。测试代码 `mars/tests/`（一键 `bash mars/tests/run_all.sh`），判据：
vs 包内 naive torch 参考（或跨实现参考）err_ratio = RMS(diff)/RMS(ref)
（**float64 度量**——随机低秩输入可发散到 1e24 级，fp32 范数会溢出），
分 dtype 阈值 fp32 5e-3 / fp16 1.5e-2 / bf16 2.5e-2（反向放宽）。
状态四态：PASS / FAIL / EXPECTED_FAIL（已知编译器缺口常驻用例）/ GAP
（编译器/硬件缺口，不计失败）/ SKIP（依赖/契约受阻）。

### 套件结果（最终 wheel：含 STATIC_WARPS 修复，真机重建重装机）

| 套件 | 结果 | 说明 |
|---|---|---|
| `test_ops_numeric.py` | **111 PASS / 0 FAIL / 1 EXPECTED_FAIL / 6 GAP / 5 SKIP**（17.4s，缓存热身） | 32 算子族 + 通用原语；EXPECTED_FAIL=KDA chunk 反向（hcTriton PassManager 缺口，常驻用例）；GAP=simple_gla parallel fp32 smem、chunk_dplr fp32/fp16 与 chunk_rwkv7 fp32/bf16 shfl.sync、chunk_log_linear fp32 PassManager |
| `test_api_contract.py` | **37 PASS / 0 FAIL / 2 GAP** | 255 符号契约全过；GAP=RWKV6/RWKV7 层实例化（平台 torch 缺 LAPACK）；GDN 模型 E2E（forward+generate）PASS |
| `test_gating_fallback.py` | **10 PASS / 0 FAIL** | 门控决策表全对：bf16 K=128 chunk64 正例命中 3 个 native 入口（kkt_solve/fwd_h/fwd_o）；fp16/K=64/chunk_size=32/enable_hpcc_kernel=False/h0 非空负例全落 Triton；`_FLA_HPCC_AVAILABLE=False` 三处确认；native 触发 shape 上 enable_hpcc_kernel 开/关输出逐位一致（Triton 回退等价） |

关键数值样例（vs naive fp32 参考）：GDN chunk fp32 o err 1.5e-3 / ht 7.6e-4；
GDN recurrent fp16 o 2.1e-4、bf16 o 1.6e-3；GDN 反向 bf16 dq/dk/dv ≤ 5.5e-3、
fp16 ≤ 1.95e-3；varlen fi vs chunk 逐位一致（0.0）；native 触发 shape bf16 vs
fp32 o 3.3e-3。

### 新发现（本轮取证，入 mars/docs/KNOWN-ISSUES.md）

1. **STATIC_WARPS=32 残留**（FusedKLDivLoss / FusedLinearCrossEntropyLoss）
   → 修复转支持（适配清单 11）。
2. **`hpcc.shfl.sync` 缺口新命中面**：`chunk_dplr_delta_rule`（fp32/fp16）与
   `chunk_rwkv7`（fp32/bf16）——此前仅 KDA chunk intra 有先例；两族
   recurrent 路径不受影响。
3. **`chunk_log_linear_attn` PassManager 缺口**：`TritonGPUReduceDataDuplication`
   pass 失败（fp32/fp16 均命中）；包内 naive 参考可用。
4. **外部 flash-attn 依赖面**：`parallel_moba`（调用契约不匹配，ValueError
   expected 4）与 `deltaformer_attn`（ImportError 未安装）——两族 Triton 路径
   受阻于外部依赖，非本树 kernel 问题。
5. **RWKV6/RWKV7 层初始化缺 LAPACK**：`torch.geqrf` 不可用（平台 torch 构建）；
   算子层不受影响。
6. **`mean_pooling` 上游包装缺陷**：`MeanPoolingFunction.apply` 参数计数
   不匹配（ValueError expected 4 got 3）。
7. **公共 API kwargs 不转发**：`chunk_gated_delta_rule` 的 `**kwargs` 吞掉
   `chunk_size`/`enable_hpcc_kernel`，门控内部调用恒见默认值（本树无 native
   扩展，功能无影响；门控行为测试改直调内部函数）。
8. **KDA g 形状契约**：g 为逐维 `[B,T,HV,K]`（naive 参考与 chunk 断言一致）；
   fused_recurrent 对 `[B,T,HV]` 的宽容路径不保证语义——测试统一用 `[B,T,HV,K]`。
9. **fused_mul_recurrent_rwkv7 的 `a` 参数实为 a_scale**（上游契约：kk 与
   a_scale 分传，内部合成 a=-kk、b=kk·a_scale）；且其 `scale` 默认 1.0 而
   dplr 默认 K^-0.5——对拍必须双传 scale（上游 test_rwkv7 同口径）。

### 测试覆盖明细（§5A）

- 算子覆盖率清单（四态 + 转支持记录）：`mars/reports/ops-coverage.md`
  （**29/32 族 = 90.6%**；范围外：cp 多卡 / tilelang 后端）。
- 函数 API 覆盖率清单：`mars/reports/api-coverage.md`
  （**253/255 符号 = 99.2%**；不支持 2 项 = RWKV6/7 层 LAPACK）。
- 逐项明细文档：`mars/docs/`（PORT-HISTORY / KNOWN-ISSUES / PORT-DIFF /
  UPSTREAM-TRACK）；测试脚本用法：`mars/QUICK_START.md` 第 3 节。
- 复现入口：`bash mars/tests/run_all.sh`（三套件）；
  `bash mars/tests/run_upstream.sh`（上游 pytest 矩阵，逐文件超时隔离）。

## 已知限制 / 缺口清单

1. **厂商 native GDN 加速扩展（`fla_hpcc`）缺失**：4 个 GDN chunk kernel
   （fwd_o/fwd_h/bwd_dhu/fwd_kkt_solve）无源码随附，本树以等价 Triton 路径
   覆盖。正确性已验证（bf16 噪声级一致）；**bf16 GDN chunk K=128/256 shape
   的峰值性能低于厂商 native 路径**（Triton 路径经 hcTriton 编译，无
   native 级 tile 管线优化）。
2. **hcTriton 工具链缺口（上游栈问题，非本树引入）**：
   - bf16 tile 归约/lowering 缺口（i16→bf16 unrealized cast）：本树已在
     dqkwg 绕开（fp32 提升）；其他 kernel 若复现同模式按同法处理。
   - `hpcc.shfl.sync` 未注册（MLIR→LLIR）：KDA chunk intra kernel 受阻
     （flash-kda-mars 先例，12/12 autotune 配置全灭）；GDN chunk 全系不受
     影响（本任务实测）。**2026-12-24 功能测试轮新命中**：
     `chunk_dplr_delta_rule`（fp32/fp16）与 `chunk_rwkv7`（fp32/bf16）——
     两族 recurrent 路径不受影响。`chunk_kda` 探针状态见 sweep 数据。
   - `TritonGPUReduceDataDuplication` pass 缺口（2026-12-24 新发现）：
     `chunk_log_linear_attn` fp32/fp16 均编译失败（PassManager::run
     failed）；包内 naive 参考可用。
   - KDA chunk 反向（`fla/ops/kda/chunk_bwd.py` ConvertTritonGPUToLLVM）：
     12-19 已记录，2026-12-24 复确认（EXPECTED_FAIL 常驻用例）。
3. **torch.compile 不可用**（mars torch 2.13 inductor 缺口，flash-prefill/
   flash-kda 先例）：本库常规路径不依赖 torch.compile；`FLA_USE_CUDA_GRAPH`
   （CUDA graph 路径）在 Mars GPU 上未验证，默认关闭。
4. **transformers 版本面**：验证环境为 transformers 5.22.2（远程 wheelhouse
   现有版本）；`fla.models` 的 modeling 文件按其 import 链兼容（有
   `use_return_dict` 弃用警告，不影响功能）。上游对 transformers 4.x 的
   兼容面未在本环境验证。
5. **未覆盖面（如实记录，2026-12-24 更新）**：`fla/ops/cp/`（context parallel
   多卡路径）未做真卡验证（单卡环境）；`fla/modules/conv/` 的 cp/cuda 子路径
   （依赖外部 causal-conv1d 包）未纳入；tilelang backend 路径
   （`fla/ops/common/backends/tilelang/`、`fla/ops/kda/backends/tilelang/`）
   未验证（需 tilelang 包，且 Mars GPU 上 tilelang 可用性属另一移植面）。
   2026-12-24 功能测试轮后 `nsa`/`path_attn`/`titans`/`ttt`/`forgetting`/
   `deltaformer` 等已纳入聚焦套件（nsa/path_attn/forgetting 数值对拍或冒烟
   通过；titans/ttt 冒烟/跨实现；deltaformer 受阻外部 flash-attn 依赖）；
   `moba` 同样受阻外部 flash-attn 调用契约。
6. **上游大 shape/全量测试矩阵**：pytest 主干子集（test_gated_delta/
   test_solve_tril/test_utils + 模型 E2E，12-19）+ 2026-12-24 有界子集矩阵
   （`mars/tests/run_upstream.sh`，14 文件逐文件超时隔离）；上游全量测试矩阵
   （40+ 算子族 × 多 shape）未全跑；已验证面覆盖厂商 wheel 的目标功能面。
7. **外部 flash-attn 依赖面**（2026-12-24）：`parallel_moba` 与
   `deltaformer_attn` 转调外部 flash-attn 包——前者与真机安装的 flash-attn
   调用契约不匹配（ValueError expected 4），后者环境未安装（ImportError）。
   两族非本树 Triton kernel 问题；需匹配版 flash-attn 环境解锁。
8. **RWKV6/RWKV7 层初始化缺 LAPACK**（2026-12-24）：平台 torch 构建无
   LAPACK，`torch.geqrf` 不可用 → 层实例化（正交初始化路径）失败；
   算子层 `fused_recurrent_rwkv6/7`、`chunk_rwkv6/7` 不受影响。
9. **`mean_pooling` 上游包装缺陷**（2026-12-24）：`MeanPoolingFunction.apply`
   参数计数不匹配（ValueError expected 4 got 3）；池化需求用 torch 原语。
10. **公共 API 门控参数不转发**（2026-12-24）：`chunk_gated_delta_rule` 等
    公共入口的 `**kwargs` 吞掉 `chunk_size`/`enable_hpcc_kernel`（门控内部
    调用恒见默认值）。本树无 native 扩展，功能无影响；门控行为测试直调
    内部函数（`chunk_fwd_o`/`chunk_gated_delta_rule_fwd_intra` 等暴露参数）。

## 铁律自查

- 全树无团队受限字样（大小写不敏感 grep 全文件类型为零；硬件/栈名一律
  "Mars GPU"、"HTHPCC / hpcc / mars"）。
- 无任何 CI 配置（.github/、.gitlab-ci.yml、azure-pipelines.yml、
  .travis.yml、.pre-commit-config.yaml、.flake8 已删除）。
- 不含离线机 IP/口令/内网路径等运维信息（验证脚本全部参数化）。
- 无 GitHub 操作（发布由主代理统一执行）。
