# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""bf16 forward+backward probe sweep across linear-attention op families.

Maps which op paths compile and run on hcTriton/Mars X201 in bf16, for the
porting gap report. Each probe is independent; failures are reported, not
raised.

Usage: python probe_bwd_sweep.py
"""

import torch
import torch.nn.functional as F

from fla.utils import device

BF16 = torch.bfloat16


def _inputs(B, T, H, HV, D, seed=7):
    torch.manual_seed(seed)
    q = F.normalize(torch.randn(B, T, H, D), p=2, dim=-1).to(device, BF16)
    k = F.normalize(torch.randn(B, T, H, D), p=2, dim=-1).to(device, BF16)
    v = torch.randn(B, T, HV, D).to(device, BF16)
    beta = torch.rand(B, T, HV).to(device, BF16)
    g = F.logsigmoid(torch.randn(B, T, HV)).to(device, BF16)
    for t in (q, k, v):
        t.requires_grad_(True)
    return q, k, v, beta, g


def _report(name, fn):
    try:
        o = fn()
        if isinstance(o, tuple):
            o = o[0]
        o.backward(torch.randn_like(o.float()).to(BF16))
        print(f"[sweep] {name}: OK", flush=True)
    except Exception as e:  # noqa: BLE001
        msg = " | ".join(str(e).split("\n"))[:220]
        print(f"[sweep] {name}: FAIL {type(e).__name__}: {msg}", flush=True)


def main():
    B, T, H, HV = 1, 256, 2, 2

    from fla.ops.delta_rule import chunk_delta_rule, fused_recurrent_delta_rule
    from fla.ops.simple_gla import chunk_simple_gla, fused_recurrent_simple_gla
    from fla.ops.kda import chunk_kda, fused_recurrent_kda
    from fla.ops.linear_attn import chunk_linear_attn, fused_recurrent_linear_attn

    def p_chunk_delta_rule():
        q, k, v, beta, g = _inputs(B, T, H, HV, 64)
        return chunk_delta_rule(q=q, k=k, v=v, beta=beta, scale=64 ** -0.5)

    def p_fused_recurrent_delta_rule():
        q, k, v, beta, g = _inputs(B, T, H, HV, 64)
        return fused_recurrent_delta_rule(
            q=q, k=k, v=v, beta=beta, scale=64 ** -0.5,
            initial_state=None, output_final_state=False)

    def p_chunk_simple_gla():
        q, k, v, beta, g = _inputs(B, T, H, HV, 64)
        return chunk_simple_gla(q=q, k=k, v=v, g=g, scale=64 ** -0.5)

    def p_fused_recurrent_simple_gla():
        q, k, v, beta, g = _inputs(B, T, H, HV, 64)
        return fused_recurrent_simple_gla(q=q, k=k, v=v, g=g, scale=64 ** -0.5)

    def p_chunk_kda():
        q, k, v, beta, g = _inputs(B, T, H, HV, 128)
        # KDA gates are per key element: g has shape [B, T, HV, K]
        kg = F.logsigmoid(torch.randn(B, T, HV, 128).to(device)).to(BF16)
        return chunk_kda(q=q, k=k, v=v, g=kg, beta=beta, scale=128 ** -0.5)

    def p_fused_recurrent_kda_fwd_only():
        q, k, v, beta, g = _inputs(B, T, H, HV, 128)
        # fused_recurrent_kda is an inference-only kernel (no backward path
        # by design); probe forward only.
        with torch.no_grad():
            return fused_recurrent_kda(q=q, k=k, v=v, g=g, beta=beta, scale=128 ** -0.5)

    def p_chunk_linear_attn():
        q, k, v, beta, g = _inputs(B, T, H, HV, 64)
        return chunk_linear_attn(q=q, k=k, v=v, scale=64 ** -0.5, normalize=False)

    def p_fused_recurrent_linear_attn():
        q, k, v, beta, g = _inputs(B, T, H, HV, 64)
        return fused_recurrent_linear_attn(
            q=q, k=k, v=v, scale=64 ** -0.5,
            initial_state=None, output_final_state=False, normalize=False)

    for fn in (p_chunk_delta_rule, p_fused_recurrent_delta_rule,
               p_chunk_simple_gla, p_fused_recurrent_simple_gla,
               p_chunk_kda, p_fused_recurrent_kda_fwd_only,
               p_chunk_linear_attn, p_fused_recurrent_linear_attn):
        name = fn.__name__.removeprefix("p_")
        if name.endswith("_fwd_only"):
            name = name[: -len("_fwd_only")] + " (fwd-only)"
            try:
                o = fn()
                print(f"[sweep] {name}: OK", flush=True)
            except Exception as e:  # noqa: BLE001
                msg = " | ".join(str(e).split("\n"))[:220]
                print(f"[sweep] {name}: FAIL {type(e).__name__}: {msg}", flush=True)
        else:
            _report(name, fn)


if __name__ == "__main__":
    main()
