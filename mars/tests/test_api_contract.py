# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""API surface contract + smoke tests for the fla package on Mars GPU.

Covers the full public API face:
    - fla.ops: every exported op function (import + callable + signature);
    - fla.ops.* subpackage exports (including non-re-exported naive/varlen
      helpers) — import contract;
    - fla.layers: every exported attention layer class (import + nn.Module +
      forward callable contract); GPU forward smoke on representative
      linear-attention layers;
    - fla.modules: every exported module class; GPU forward (+ backward where
      applicable) smoke with torch references where cheap;
    - fla.models: every exported model symbol contract (import, class kind,
      Config subclass of PretrainedConfig).

Conditions: real Mars GPU machine, fla venv. HPCC_PATH exported before torch.
Run: python mars/tests/test_api_contract.py [--only SUBSTRING]
Exit code: 0 = all contracts pass, 1 = any failure.
"""

import os
import sys
import time
import traceback

# MUST run before torch import: Mars torch gates the hpcc backend on HPCC_PATH.
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")
os.environ.setdefault("HTCC_TOOLCHAIN_PROGRAM_TIMEOUT", "1200")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import fla  # noqa: E402
import fla.layers  # noqa: E402
import fla.models  # noqa: E402
import fla.modules  # noqa: E402
from fla.utils import device  # noqa: E402

RESULTS = []


def record(name, status, detail=""):
    RESULTS.append((name, status, detail))
    print(f"[{status}] {name} {detail}", flush=True)


def finiteness_ok(*tensors):
    return all(torch.isfinite(t).all() for t in tensors if torch.is_tensor(t))


# --------------------------------------------------------------------------
# ops surface contract
# --------------------------------------------------------------------------

def check_ops_surface():
    import inspect
    import importlib
    import fla.ops as ops_mod
    names = list(ops_mod.__all__)
    n_ok = 0
    fails = []
    for name in names:
        fn = getattr(ops_mod, name, None)
        if fn is None or not callable(fn):
            fails.append(name)
            continue
        try:
            inspect.signature(fn)
            n_ok += 1
        except Exception:
            fails.append(name)
    record("ops_surface_contract", "PASS" if not fails else "FAIL",
           f"{n_ok}/{len(names)}" + (f" missing={fails}" if fails else ""))
    # subpackage imports (incl. naive helpers not re-exported)
    submods = [
        "abc", "attn", "based", "comba", "delta_rule", "deltaformer",
        "forgetting_attn", "gated_delta_product", "gated_delta_rule",
        "gated_oja_rule", "generalized_delta_rule", "gla", "gsa", "hgrn",
        "kda", "lightning_attn", "linear_attn", "log_linear_attn", "mesa_net",
        "moba", "nsa", "path_attn", "rebased", "retention", "rwkv4", "rwkv6",
        "rwkv7", "simple_gla", "titans", "ttt", "utils", "common", "backends",
    ]
    n_imp, imp_fails = 0, []
    for m in submods:
        try:
            importlib.import_module(f"fla.ops.{m}")
            n_imp += 1
        except Exception as e:
            imp_fails.append(f"{m}:{type(e).__name__}")
    record("ops_subpackage_imports", "PASS" if not imp_fails else "FAIL",
           f"{n_imp}/{len(submods)}" + (f" fails={imp_fails}" if imp_fails else ""))


# --------------------------------------------------------------------------
# layers surface contract + representative GPU smoke
# --------------------------------------------------------------------------

def check_layers_surface():
    names = list(fla.layers.__all__)
    fails = []
    for name in names:
        c = getattr(fla.layers, name, None)
        if not (isinstance(c, type) and issubclass(c, nn.Module)):
            fails.append(name)
            continue
        if not callable(getattr(c, "forward", None)):
            fails.append(name)
    record("layers_surface_contract", "PASS" if not fails else "FAIL",
           f"{len(names) - len(fails)}/{len(names)}" + (f" bad={fails}" if fails else ""))


def _layer_smoke(name, ctor_kwargs, x_kwargs=None, dtype=torch.float32):
    """Instantiate a layer and run a forward; report pass/fail with detail."""
    try:
        cls = getattr(fla.layers, name)
        layer = cls(**ctor_kwargs).to(device=device, dtype=dtype)
        B, T = (x_kwargs or {}).get("B", 1), (x_kwargs or {}).get("T", 64)
        x = torch.randn(B, T, layer.hidden_size if hasattr(layer, "hidden_size")
                        else 64, device=device, dtype=dtype)
        with torch.no_grad():
            out = layer(x)
        o = out[0] if isinstance(out, tuple) else out
        if torch.is_tensor(o) and o.shape[-1] == x.shape[-1] and finiteness_ok(o):
            record(f"layer_smoke_{name}", "PASS", f"out={tuple(o.shape)}")
        else:
            record(f"layer_smoke_{name}", "FAIL", "bad output shape/finiteness")
    except Exception as e:
        msg = f"{type(e).__name__}: {str(e)[:140]}"
        # Platform torch build lacks LAPACK: RWKV6/7 layer init (orthogonal
        # init via torch.geqrf) cannot run. Recorded as a known gap.
        if "LAPACK" in msg or "geqrf" in msg:
            record(f"layer_smoke_{name}", "GAP",
                   f"platform torch lacks LAPACK (torch.geqrf): {msg[:120]}")
        else:
            record(f"layer_smoke_{name}", "FAIL", msg)


def check_layers_smoke():
    torch.manual_seed(0)
    # Representative linear-attention layers (constructor args per fla 0.5.0
    # layers API; hidden=64, small head counts for fast compile).
    # Attention layers are flash-attention style: fp16/bf16 only.
    _layer_smoke("Attention", dict(hidden_size=64, num_heads=4, num_kv_heads=2),
                 dtype=torch.float16)
    _layer_smoke("GatedDeltaNet", dict(hidden_size=64, expand_v=1, head_dim=32,
                                       num_heads=2, num_v_heads=2))
    _layer_smoke("DeltaNet", dict(hidden_size=64, expand_v=1, head_dim=32,
                                  num_heads=2, num_v_heads=2))
    _layer_smoke("LinearAttention", dict(hidden_size=64, num_heads=4, num_kv_heads=2))
    _layer_smoke("GatedLinearAttention", dict(hidden_size=64, num_heads=4,
                                              num_kv_heads=2))
    _layer_smoke("KimiDeltaAttention", dict(hidden_size=64, expand_v=1, head_dim=32,
                                            num_heads=2, num_v_heads=2))
    _layer_smoke("Comba", dict(hidden_size=64, expand_v=1, head_dim=32, num_heads=2,
                               num_v_heads=2))
    _layer_smoke("RWKV7Attention", dict(hidden_size=64, head_dim=32, num_heads=2))
    _layer_smoke("RWKV6Attention", dict(hidden_size=64, num_heads=2))
    _layer_smoke("ForgettingAttention", dict(hidden_size=64, num_heads=4,
                                             num_kv_heads=2))
    _layer_smoke("GatedSlotAttention", dict(hidden_size=64, num_heads=4,
                                            num_kv_heads=2))
    _layer_smoke("HGRNAttention", dict(hidden_size=64))


# --------------------------------------------------------------------------
# modules surface contract + GPU smoke
# --------------------------------------------------------------------------

def check_modules_surface():
    names = list(fla.modules.__all__)
    fails = []
    for name in names:
        c = getattr(fla.modules, name, None)
        # Most entries are nn.Module classes; TokenShift is a function.
        if isinstance(c, type) and issubclass(c, nn.Module):
            pass
        elif callable(c):
            pass
        else:
            fails.append(name)
    record("modules_surface_contract", "PASS" if not fails else "FAIL",
           f"{len(names) - len(fails)}/{len(names)}" + (f" bad={fails}" if fails else ""))


def _module_fwd_bwd(name, factory, x, ref_fn=None, tol=5e-3, do_bwd=True):
    try:
        mod = factory().to(device=device)
        x = x.to(device).clone().requires_grad_(True)
        out = mod(x)
        o = out[0] if isinstance(out, tuple) else out
        if not (torch.is_tensor(o) and finiteness_ok(o)):
            record(f"module_{name}", "FAIL", "non-finite forward output")
            return
        detail = ""
        if ref_fn is not None:
            r = ref_fn(x.detach())
            e = float((o.float() - r.float()).norm() / (r.float().norm() + 1e-12))
            detail = f"err={e:.2e}"
            if e > tol:
                record(f"module_{name}", "FAIL", f"forward err {e:.2e} > {tol:.0e}")
                return
        if do_bwd:
            o.sum().backward()
            if x.grad is None or not torch.isfinite(x.grad).all():
                record(f"module_{name}", "FAIL", "backward grad missing/non-finite")
                return
        record(f"module_{name}", "PASS", detail)
    except Exception as e:
        record(f"module_{name}", "FAIL", f"{type(e).__name__}: {str(e)[:140]}")


def _module_fwd_bwd_gated(name, factory, x, g, tol=None):
    """Gated-norm modules: forward(x, g) contract."""
    try:
        mod = factory().to(device=device)
        x = x.to(device).clone().requires_grad_(True)
        out = mod(x, g)
        o = out[0] if isinstance(out, tuple) else out
        if not (torch.is_tensor(o) and finiteness_ok(o)):
            record(f"module_{name}", "FAIL", "non-finite forward output")
            return
        o.sum().backward()
        if x.grad is None or not torch.isfinite(x.grad).all():
            record(f"module_{name}", "FAIL", "backward grad missing/non-finite")
            return
        record(f"module_{name}", "PASS", f"out={tuple(o.shape)}")
    except Exception as e:
        record(f"module_{name}", "FAIL", f"{type(e).__name__}: {str(e)[:140]}")


def _module_fwd_bwd_linear(name, factory, x, weight, bias):
    """*Linear fused modules: forward(x, weight, bias) contract."""
    try:
        mod = factory().to(device=device)
        x = x.to(device).clone().requires_grad_(True)
        out = mod(x, weight, bias)
        o = out[0] if isinstance(out, tuple) else out
        if not (torch.is_tensor(o) and finiteness_ok(o)):
            record(f"module_{name}", "FAIL", "non-finite forward output")
            return
        o.sum().backward()
        if x.grad is None or not torch.isfinite(x.grad).all():
            record(f"module_{name}", "FAIL", "backward grad missing/non-finite")
            return
        record(f"module_{name}", "PASS", f"out={tuple(o.shape)}")
    except Exception as e:
        record(f"module_{name}", "FAIL", f"{type(e).__name__}: {str(e)[:140]}")


def check_modules_smoke():
    torch.manual_seed(1)
    B, T, D = 1, 64, 64
    x = torch.randn(B, T, D, device=device)
    import torch.nn.functional as F

    def rms_ref(xx):
        v = xx.float()
        return v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-6)

    # manual RMSNorm reference (weight=1, bias=False default)
    _module_fwd_bwd("RMSNorm", lambda: fla.modules.RMSNorm(D), x,
                    ref_fn=rms_ref, tol=5e-3)
    _module_fwd_bwd("LayerNorm", lambda: fla.modules.LayerNorm(D), x,
                    ref_fn=lambda xx: F.layer_norm(xx, (D,), eps=1e-5), tol=5e-3)
    _module_fwd_bwd("L2Norm", lambda: fla.modules.L2Norm(), x,
                    ref_fn=lambda xx: F.normalize(xx, p=2, dim=-1), tol=1e-4)
    # GroupNorm: compare against the package's own torch reference.
    from fla.modules.layernorm import GroupNormRef
    _module_fwd_bwd("GroupNorm", lambda: fla.modules.GroupNorm(4, D), x,
                    ref_fn=lambda xx: GroupNormRef(4, D).to(device)(xx), tol=5e-3)
    # RotaryEmbedding contract: forward(q, k) applies rope to both; inputs
    # must be 4-D (B, T, H, head_dim).
    try:
        rope = fla.modules.RotaryEmbedding(dim=32).to(device)
        q = torch.randn(B, T, 2, 32, device=device)
        k = torch.randn(B, T, 2, 32, device=device)
        rq, rk = rope(q, k)
        ok = finiteness_ok(rq, rk) and rq.shape == q.shape
        record("module_RotaryEmbedding", "PASS" if ok else "FAIL",
               f"q={tuple(rq.shape)}" if ok else "bad output")
    except Exception as e:
        record("module_RotaryEmbedding", "FAIL", f"{type(e).__name__}: {str(e)[:140]}")
    _module_fwd_bwd("ShortConvolution",
                    lambda: fla.modules.ShortConvolution(D, kernel_size=3),
                    torch.randn(B, T, D, device=device), do_bwd=True)
    _module_fwd_bwd("GatedMLP", lambda: fla.modules.GatedMLP(D),
                    torch.randn(B, T, D, device=device), do_bwd=True)
    # Gated norms take an explicit gate tensor: forward(x, g).
    g = torch.randn(B, T, D, device=device)
    for name in ("FusedRMSNormGated", "FusedLayerNormGated",
                 "FusedRMSNormSwishGate", "FusedLayerNormSwishGate"):
        _module_fwd_bwd_gated(name, lambda: getattr(fla.modules, name)(D),
                              torch.randn(B, T, D, device=device), g)
    # *Linear variants: forward(x, weight, bias).
    w = torch.randn(D, D, device=device)
    b = torch.randn(D, device=device)
    for name in ("RMSNormLinear", "LayerNormLinear"):
        _module_fwd_bwd_linear(name, lambda: getattr(fla.modules, name)(D, D),
                               torch.randn(B, T, D, device=device), w, b)
    _module_fwd_bwd_linear("GroupNormLinear",
                           lambda: fla.modules.GroupNormLinear(4, D, D),
                           torch.randn(B, T, D, device=device), w, b)
    _module_fwd_bwd("BitLinear", lambda: fla.modules.BitLinear(D, D),
                    torch.randn(B, T, D, device=device), do_bwd=True)
    _module_fwd_bwd("FusedBitLinear", lambda: fla.modules.FusedBitLinear(D, D),
                    torch.randn(B, T, D, device=device), do_bwd=True)
    _module_fwd_bwd("LongConvolution",
                    lambda: fla.modules.LongConvolution(D, max_len=512),
                    torch.randn(B, T, D, device=device), do_bwd=True)
    # d_emb must be odd and >= 3 (time/sine/cosine components).
    _module_fwd_bwd("ImplicitLongConvolution",
                    lambda: fla.modules.ImplicitLongConvolution(D, max_len=512,
                                                                d_emb=3, d_hidden=64),
                    torch.randn(B, T, D, device=device), do_bwd=False)
    # fused losses
    logits3 = torch.randn(B, T, 128, device=device)
    labels = torch.randint(0, 128, (B, T), device=device)
    # FusedCrossEntropyLoss contract: input (N, V), target (N,).
    logits = logits3.reshape(-1, 128)
    target = labels.reshape(-1)
    try:
        res = fla.modules.FusedCrossEntropyLoss()(logits, target)
        loss = res[0] if isinstance(res, tuple) else res
        record("module_FusedCrossEntropyLoss",
               "PASS" if torch.isfinite(loss) else "FAIL", f"loss={float(loss):.4f}")
    except Exception as e:
        record("module_FusedCrossEntropyLoss", "FAIL", f"{type(e).__name__}: {str(e)[:120]}")
    # FusedKLDivLoss contract: forward(x, target_x, weight, target_weight),
    # weight/target_weight are [vocab, hidden] matrices (fused linear+KL form).
    try:
        V = 64
        kl_x = torch.log_softmax(torch.randn(B * T, V, device=device), -1)
        kl_target = torch.softmax(torch.randn(B * T, V, device=device), -1)
        kl_weight = torch.randn(V, V, device=device) * 0.1
        kl_target_weight = torch.randn(V, V, device=device) * 0.1
        kl = fla.modules.FusedKLDivLoss()(kl_x, kl_target, kl_weight, kl_target_weight)
        record("module_FusedKLDivLoss",
               "PASS" if torch.isfinite(kl) else "FAIL", f"kl={float(kl):.4f}")
    except Exception as e:
        record("module_FusedKLDivLoss", "FAIL", f"{type(e).__name__}: {str(e)[:120]}")
    # FusedLinearCrossEntropyLoss contract: forward(x, target, weight, bias).
    try:
        w = torch.randn(128, D, device=device)
        b = torch.randn(128, device=device)
        lce = fla.modules.FusedLinearCrossEntropyLoss()(
            x.reshape(-1, D), labels.reshape(-1), w, b)
        record("module_FusedLinearCrossEntropyLoss",
               "PASS" if torch.isfinite(lce) else "FAIL", f"loss={float(lce):.4f}")
    except Exception as e:
        record("module_FusedLinearCrossEntropyLoss", "FAIL",
               f"{type(e).__name__}: {str(e)[:120]}")


# --------------------------------------------------------------------------
# models surface contract
# --------------------------------------------------------------------------

def check_models_surface():
    names = list(fla.models.__all__)
    fails = []
    n_cfg = 0
    try:
        from transformers import PretrainedConfig
        has_tf = True
    except Exception:
        has_tf = False
    for name in names:
        c = getattr(fla.models, name, None)
        if not isinstance(c, type):
            fails.append(name)
            continue
        if name.endswith("Config"):
            if has_tf and issubclass(c, PretrainedConfig):
                n_cfg += 1
            elif not has_tf:
                n_cfg += 1  # contract: class exists; transformers absent
            else:
                fails.append(name)
    record("models_surface_contract", "PASS" if not fails else "FAIL",
           f"{len(names) - len(fails)}/{len(names)} (configs ok: {n_cfg})"
           + (f" bad={fails}" if fails else ""))


def check_model_e2e_gdn():
    """Small GatedDeltaNet causal-LM forward + generate smoke (transformers)."""
    try:
        from fla.models.gated_deltanet import GatedDeltaNetConfig, GatedDeltaNetForCausalLM
        cfg = GatedDeltaNetConfig(
            vocab_size=256, hidden_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2,
            linear_num_value_heads=2, linear_num_key_heads=2,
            linear_key_head_dim=32, linear_value_head_dim=32,
            linear_conv_kernel_dim=4, max_position_embeddings=256,
        )
        model = GatedDeltaNetForCausalLM(cfg).to(device=device, dtype=torch.float32)
        ids = torch.randint(0, 256, (1, 32), device=device)
        out = model(input_ids=ids)
        logits = out.logits
        ok = finiteness_ok(logits) and logits.shape == (1, 32, 256)
        if ok:
            gen = model.generate(ids, max_new_tokens=8, do_sample=False)
            ok = gen.shape[-1] == 40 and finiteness_ok(gen)
        record("model_e2e_gated_deltanet", "PASS" if ok else "FAIL",
               f"logits={tuple(logits.shape)}")
    except Exception as e:
        record("model_e2e_gated_deltanet", "FAIL", f"{type(e).__name__}: {str(e)[:160]}")


CASES = [
    ("ops_surface", check_ops_surface),
    ("layers_surface", check_layers_surface),
    ("layers_smoke", check_layers_smoke),
    ("modules_surface", check_modules_surface),
    ("modules_smoke", check_modules_smoke),
    ("models_surface", check_models_surface),
    ("model_e2e", check_model_e2e_gdn),
]


def main():
    only = None
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
    print(f"[api-contract] fla={fla.__version__} torch={torch.__version__} device={device}",
          flush=True)
    t0 = time.time()
    for name, fn in CASES:
        if only and only not in name:
            continue
        print(f"[api-contract] --- {name} ---", flush=True)
        try:
            fn()
        except Exception:
            record(name, "FAIL", traceback.format_exc(limit=2).replace("\n", " | ")[:200])
    n_pass = sum(1 for _, s, _ in RESULTS if s == "PASS")
    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    n_gap = sum(1 for _, s, _ in RESULTS if s == "GAP")
    print("=" * 60, flush=True)
    print(f"[api-contract] SUMMARY: pass={n_pass} fail={n_fail} gap={n_gap} "
          f"time={time.time() - t0:.1f}s", flush=True)
    for rname, status, detail in RESULTS:
        print(f"  {status:6s} {rname} {detail}", flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
