# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Deterministic op-level output dump for cross-build comparison.

Runs a fixed suite of linear-attention ops with fixed seeds and identical
input construction, saving every output tensor to a single ``.pt`` file.
Running this script under two different installations (e.g. a source-built
wheel vs. a reference wheel) and comparing the dumps verifies numerical
equivalence.

Usage:
    python oracle_dump.py --out dump.pt [--suite all|gdn|breadth] [--device cuda]
"""

import argparse
import json

import torch
import torch.nn.functional as F

from fla.utils import device


def _randn(*shape, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=torch.float32).to(device).to(dtype)


def _gdn_inputs(B, T, H, HV, D, dtype, seed=42, with_state=False):
    q = F.normalize(_randn(B, T, H, D, seed=seed), p=2, dim=-1).to(dtype)
    k = F.normalize(_randn(B, T, H, D, seed=seed + 1), p=2, dim=-1).to(dtype)
    v = _randn(B, T, HV, D, dtype=dtype, seed=seed + 2)
    beta = _randn(B, T, HV, seed=seed + 3).sigmoid().to(dtype)
    g = F.logsigmoid(_randn(B, T, HV, seed=seed + 4)).to(dtype)
    state = None
    if with_state:
        state = (_randn(B, HV, D, D, seed=seed + 5) * 0.1).to(dtype)
    return q, k, v, beta, g, state


def case_gdn_chunk_bf16_k128():
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    q, k, v, beta, g, _ = _gdn_inputs(2, 512, 4, 4, 128, torch.bfloat16)
    o, ht = chunk_gated_delta_rule(
        q=q, k=k, v=v, beta=beta, g=g, output_final_state=True)
    return {"o": o.float().cpu(), "ht": ht.float().cpu()}


def case_gdn_chunk_fp16_k128():
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    q, k, v, beta, g, _ = _gdn_inputs(2, 512, 4, 4, 128, torch.float16)
    o, ht = chunk_gated_delta_rule(
        q=q, k=k, v=v, beta=beta, g=g, output_final_state=True)
    return {"o": o.float().cpu(), "ht": ht.float().cpu()}


def case_gdn_chunk_bf16_d64():
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    q, k, v, beta, g, _ = _gdn_inputs(1, 512, 2, 2, 64, torch.bfloat16)
    o, ht = chunk_gated_delta_rule(
        q=q, k=k, v=v, beta=beta, g=g, output_final_state=True)
    return {"o": o.float().cpu(), "ht": ht.float().cpu()}


def case_gdn_recurrent_bf16_state():
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
    q, k, v, beta, g, state = _gdn_inputs(
        1, 256, 2, 2, 128, torch.bfloat16, with_state=True)
    o, ht = fused_recurrent_gated_delta_rule(
        q=q, k=k, v=v, beta=beta, g=g,
        initial_state=state, output_final_state=True)
    return {"o": o.float().cpu(), "ht": ht.float().cpu()}


def case_gdn_chunk_bwd_bf16_k128():
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    q, k, v, beta, g, _ = _gdn_inputs(1, 256, 2, 2, 128, torch.bfloat16)
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    o, _ = chunk_gated_delta_rule(q=q, k=k, v=v, beta=beta, g=g)
    do = _randn(1, 256, 2, 128, dtype=torch.bfloat16, seed=77)
    o.backward(do)
    return {
        "o": o.detach().float().cpu(),
        "dq": q.grad.float().cpu(),
        "dk": k.grad.float().cpu(),
        "dv": v.grad.float().cpu(),
    }


def case_fi_gdn_varlen_bf16():
    from fla.ops.gated_delta_rule import fi_chunk_gated_delta_rule
    total, H, HV, D = 512, 4, 4, 128
    q = F.normalize(_randn(total, H, D, seed=11), p=2, dim=-1).to(torch.bfloat16)
    k = F.normalize(_randn(total, H, D, seed=12), p=2, dim=-1).to(torch.bfloat16)
    v = _randn(total, HV, D, dtype=torch.bfloat16, seed=13)
    beta = _randn(total, HV, seed=14).sigmoid()
    # fi API takes the forget gate alpha (in (0, 1]) as fp32; log is taken
    # inside the function.
    g = _randn(total, HV, seed=15).sigmoid()
    cu = torch.tensor([0, 256, 512], dtype=torch.int64, device=device)
    out = torch.empty(total, HV, D, dtype=torch.bfloat16, device=device)
    fi_chunk_gated_delta_rule(
        q=q, k=k, v=v, g=g, beta=beta, cu_seqlens=cu, output=out)
    return {"o": out.float().cpu()}


def case_simple_gla_recurrent():
    from fla.ops.simple_gla import fused_recurrent_simple_gla
    B, T, H, D = 1, 256, 2, 64
    q = _randn(B, T, H, D, dtype=torch.bfloat16, seed=21)
    k = _randn(B, T, H, D, dtype=torch.bfloat16, seed=22)
    v = _randn(B, T, H, D, dtype=torch.bfloat16, seed=23)
    g = F.logsigmoid(_randn(B, T, H, seed=24)).to(torch.bfloat16)
    o, ht = fused_recurrent_simple_gla(
        q=q, k=k, v=v, g=g, output_final_state=True)
    return {"o": o.float().cpu(), "ht": ht.float().cpu()}


def case_delta_rule_recurrent():
    from fla.ops.delta_rule import fused_recurrent_delta_rule
    B, T, H, D = 1, 256, 2, 64
    q = F.normalize(_randn(B, T, H, D, seed=31), p=2, dim=-1).to(torch.bfloat16)
    k = F.normalize(_randn(B, T, H, D, seed=32), p=2, dim=-1).to(torch.bfloat16)
    v = _randn(B, T, H, D, dtype=torch.bfloat16, seed=33)
    beta = _randn(B, T, H, seed=34).sigmoid().to(torch.bfloat16)
    o, ht = fused_recurrent_delta_rule(
        q=q, k=k, v=v, beta=beta, scale=D ** -0.5,
        initial_state=None, output_final_state=True)
    return {"o": o.float().cpu(), "ht": ht.float().cpu()}


def case_linear_attn_recurrent():
    from fla.ops.linear_attn import fused_recurrent_linear_attn
    B, T, H, D = 1, 256, 2, 64
    q = _randn(B, T, H, D, dtype=torch.bfloat16, seed=41)
    k = _randn(B, T, H, D, dtype=torch.bfloat16, seed=42)
    v = _randn(B, T, H, D, dtype=torch.bfloat16, seed=43)
    o, ht = fused_recurrent_linear_attn(
        q=q, k=k, v=v, scale=D ** -0.5,
        initial_state=None, output_final_state=True, normalize=False)
    return {"o": o.float().cpu(), "ht": ht.float().cpu()}


def case_kda_recurrent_bf16_k128():
    from fla.ops.kda import fused_recurrent_kda
    B, T, H, HV, D = 1, 256, 2, 2, 128
    q = F.normalize(_randn(B, T, H, D, seed=51), p=2, dim=-1).to(torch.bfloat16)
    k = F.normalize(_randn(B, T, H, D, seed=52), p=2, dim=-1).to(torch.bfloat16)
    v = _randn(B, T, HV, D, dtype=torch.bfloat16, seed=53)
    g = F.logsigmoid(_randn(B, T, HV, seed=54)).to(torch.bfloat16)
    beta = _randn(B, T, HV, seed=55).sigmoid().to(torch.bfloat16)
    o, ht = fused_recurrent_kda(
        q=q, k=k, v=v, g=g, beta=beta, output_final_state=True)
    return {"o": o.float().cpu(), "ht": ht.float().cpu()}


SUITES = {
    "gdn": [
        case_gdn_chunk_bf16_k128,
        case_gdn_chunk_fp16_k128,
        case_gdn_chunk_bf16_d64,
        case_gdn_recurrent_bf16_state,
        case_gdn_chunk_bwd_bf16_k128,
        case_fi_gdn_varlen_bf16,
    ],
    "breadth": [
        case_simple_gla_recurrent,
        case_delta_rule_recurrent,
        case_linear_attn_recurrent,
        case_kda_recurrent_bf16_k128,
    ],
}
SUITES["all"] = SUITES["gdn"] + SUITES["breadth"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--suite", default="all", choices=list(SUITES))
    args = parser.parse_args()

    results = {}
    for case in SUITES[args.suite]:
        name = case.__name__.removeprefix("case_")
        print(f"[dump] {name} ...", flush=True)
        try:
            results[name] = case()
            print(f"[dump] {name} done", flush=True)
        except Exception as e:  # noqa: BLE001
            results[name] = {"__error__": f"{type(e).__name__}: {e}"}
            print(f"[dump] {name} FAILED: {type(e).__name__}: {e}", flush=True)
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()

    torch.save(results, args.out)
    summary = {
        k: (list(v.keys()) if isinstance(v, dict) else "?")
        for k, v in results.items()
    }
    print(json.dumps(summary, indent=1))
    print(f"[dump] saved -> {args.out}")


if __name__ == "__main__":
    main()