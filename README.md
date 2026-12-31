# flash-linear-attention-mars

[中文版](README_CN.md)

## 1. Overview

flash-linear-attention (fla) is a Triton-based causal linear attention operator
library covering 40+ families (gated delta rule, delta rule, GLA, KDA, linear
attention, RetNet, RWKV) with `fla.layers` PyTorch layers and `fla.models`
HuggingFace-style models. This repository is its Mars HTHPCC source port: pure
Python + Triton (hcTriton JIT, no native extension), keeping upstream algorithms
and interfaces, verified on real Mars GPUs.

> Upstream: [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (MIT).

### Versions

| Branch | Version | Highlights |
|---|---|---|
| `main` | 0.5.0 | Full operator surface Triton port + three-track real-card verification (oracle comparison / precision gate / broad probe) + one-shot functional test suites |

> Version lines and release identifiers are carried by tags and
> [AGENTS.md](AGENTS.md); this section records upstream versions only (no SDK
> version numbers appear in this README).

## 2. Features

**Supported**:

1. Full upstream operator surface (pure Triton, hcTriton JIT): chunk and
   fused_recurrent paths of the gated delta rule (GDN), delta rule, simple_gla,
   linear attention, KDA, RetNet and RWKV families (real-card probe sweep covers
   the main families).
2. Varlen paths, including the flashinfer-style `fi_chunk_gated_delta_rule`
   varlen prefill API (its return-contract bug is fixed in this tree).
3. `fla.layers` / `fla.models`: full-chain real-card E2E of the GDN model
   passes (RMSNorm → short conv → chunk GDN → FusedRMSNormGated → GatedMLP →
   output projection; the generation path includes KV-cache incremental
   decoding).
4. The native fast path is an optional import: without the `fla_hpcc` extension
   everything runs on the Triton fallback, whose numerical equivalence to the
   native implementation is verified (bf16 noise level).

**Not supported / known limitations** (per-item reasons in [AGENTS.md](AGENTS.md)
and the `mars/reports/` lists):

1. The vendor native GDN acceleration extension (`fla_hpcc`) ships without
   source and cannot be ported: it is covered by an equivalent Triton path;
   peak performance of bf16 GDN chunk (K=128/256) is below the native path.
2. KDA chunk backward does not compile (hcTriton toolchain gap, not workable
   around in this tree); usable KDA paths = fused_recurrent (forward) + chunk
   forward.
3. `chunk_dplr_delta_rule` / `chunk_rwkv7` / `chunk_log_linear_attn`: hcTriton
   compiler gaps (`hpcc.shfl.sync` unregistered / `TritonGPUReduceDataDuplication`
   pass failure); the recurrent paths of the first two families are usable.
4. `parallel_moba` / `deltaformer_attn`: depend on the external flash-attn
   package (call-contract mismatch / not installed); blocked by external
   dependencies, not by kernels in this tree.
5. RWKV6/RWKV7 layer instantiation: the platform torch build lacks LAPACK
   (`torch.geqrf` unavailable); the operator layer is unaffected.
6. `torch.compile` unavailable (inductor gap); `FLA_USE_CUDA_GRAPH` unverified
   and off by default.
7. Surfaces not verified on real cards: the `fla/ops/cp/` multi-GPU path, the
   conv cp/cuda sub-paths, and the tilelang backend (details in AGENTS.md).

## 3. Capabilities

Core capabilities and usage scenarios:

1. Linear attention operator library for linear-attention model training and
   inference: 40+ operator families with chunk (prefill) and fused_recurrent
   (decode) paths, forward and backward.
2. Drop-in PyTorch layers: 32 attention layers under `fla.layers` (GDN, delta
   rule, GLA, KDA, RetNet, RWKV families and more).
3. HuggingFace-style model implementations under `fla.models` (9 model
   families), including full generation with KV-cache incremental decoding.
4. Varlen (variable-length) prefill paths for batched serving workloads,
   including the flashinfer-style GDN API.
5. Pure Python + Triton distribution: buildable on any machine with setuptools;
   all kernels JIT-compiled by hcTriton at runtime, no native extension.

**Test coverage** (real-card measured; only categories this project covers):

| Category | Coverage | List |
|---|---|---|
| Operators | 29/32 families supported (90.6%); focus suite 111 pass / 0 fail (plus 1 expected fail = known compiler gap, 6 compiler/hardware gaps, 5 dependency/contract blocks) | [mars/reports/ops-coverage.md](mars/reports/ops-coverage.md) |
| Function API | 253/255 symbols (99.2%); contract 255/255 pass, 2 smoke-unsupported (RWKV6/7 layer init lacks LAPACK) | [mars/reports/api-coverage.md](mars/reports/api-coverage.md) |

> Per-item data and methods in [AGENTS.md](AGENTS.md); test code in `mars/tests/`
> (one shot: `bash mars/tests/run_all.sh`).

## 4. Prompts

Copy the prompt below to an AI agent (full version and constraints:
[mars/PROMPT.md](mars/PROMPT.md)):

```text
Install and verify flash-linear-attention-mars on a Mars HTHPCC machine, step by
step, reporting each step and stopping on failure:
1. Check environment: ht-smi shows the GPU idle; /opt/hpcc present; HPCC_PATH exported;
2. Fetch sources: git clone https://github.com/mzyuan-metax/flash-linear-attention-mars.git;
3. Build: python3 setup.py bdist_wheel -d dist (pure Python wheel, no GPU needed);
4. Install: isolated venv + pip install --no-index --no-deps <wheel>
   (dependencies offline via mars/scripts/install_deps.sh);
5. Verify: bash mars/tests/run_all.sh (numeric parity + API contract +
   gating/fallback); re-check ht-smi for leftover processes afterwards.
```

## 5. Build

```bash
python3 setup.py bdist_wheel -d dist
# optional: align the platform tag with the target machine
python3 -m wheel tags --python-tag cp312 --abi-tag cp312 \
    --platform-tag linux_x86_64 dist/*-py3-none-any.whl
```

> Pure Python package: no GPU or compiler needed. Full build steps, environment
> and notes: [mars/QUICK_START.md](mars/QUICK_START.md); dependencies: section 8.

## 6. Verification

```bash
# one-shot functional tests (numeric parity + API contract + gating/fallback;
# HPCC_PATH is auto-exported by the scripts before import torch)
bash mars/tests/run_all.sh
# upstream pytest matrix (vs naive fp32 reference, per-file timeout isolation)
bash mars/tests/run_upstream.sh
# three-track scripts of the 12-19 batch
CUDA_VISIBLE_DEVICES=0 python tests/mars/grad_check_gdn.py bf16 fp16
pytest tests/ops/test_gated_delta.py tests/ops/test_solve_tril.py tests/ops/test_utils.py -q
python tests/models/test_modeling_gated_deltanet.py
```

> Detailed test conditions and usage: [mars/QUICK_START.md](mars/QUICK_START.md);
> per-item lists: [mars/docs/](mars/docs/) and `mars/reports/`.

## 7. Run (Demo)

```bash
# Demo: GDN chunk operator forward + GatedDeltaNet model forward/generate
CUDA_VISIBLE_DEVICES=0 python mars/samples/gdn-demo/gdn_demo.py
```

> Detailed run instructions (isolated venv bridging, SDK environment variables,
> vendor oracle comparison flow): [mars/QUICK_START.md](mars/QUICK_START.md);
> demo cases: [mars/samples/](mars/samples/).

## 8. Requirements

**Hardware**: Mars GPU (verified on real cards; single-card operation for
operator-level verification).

**Software floor**: HTHPCC SDK ≥ 3.10.2.6 (minimum compatibility constraint;
the exact build version is recorded in [AGENTS.md](AGENTS.md)).

**Key dependencies** (full exact versions in the dependency file; installation
via `mars/scripts/install_deps.sh`):

| Dependency | Version | Notes |
|---|---|---|
| torch (hcPyTorch) | 2.13.1 | runtime |
| triton (hcTriton) | 3.6.0 | kernel JIT compilation |
| einops | 0.8.2 | runtime |
| numpy | 2.5.5 | runtime |
| transformers | 5.22.2 | model-layer import chain only (not needed for op-level verification) |
| pytest | 9.2.0 | tests |

Dependency file: [mars/requirements.txt](mars/requirements.txt) (single source
of truth, exact versions).

## 9. Releases

Each version is released as a tag with the prebuilt wheel attached; see the
[Releases](../../releases) page. License and citation: see [LICENSE](LICENSE)
(MIT); if this work helps your research, please cite the original work.

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.