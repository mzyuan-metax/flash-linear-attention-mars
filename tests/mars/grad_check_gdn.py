# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Gradient correctness check for chunk_gated_delta_rule backward.

Computes forward+backward in fp32 (reference) and in bf16/fp16 (test),
then compares gradients. Used to validate that the hcTriton bf16 reduction
workaround (fp32 promotion in chunk_bwd_kernel_dqkwg) preserves accuracy.

Usage: python grad_check_gdn.py [bf16 fp16]
"""

import sys

import torch
import torch.nn.functional as F

from fla.utils import device


def run_fwd_bwd(dtype, seed=42):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    torch.manual_seed(seed)
    B, T, H, HV, D = 1, 512, 2, 2, 128
    q = F.normalize(torch.randn(B, T, H, D), p=2, dim=-1).to(device, dtype)
    k = F.normalize(torch.randn(B, T, H, D), p=2, dim=-1).to(device, dtype)
    v = torch.randn(B, T, HV, D).to(device, dtype)
    beta = torch.rand(B, T, HV).to(device, dtype)
    g = F.logsigmoid(torch.randn(B, T, HV)).to(device, dtype)
    for t in (q, k, v):
        t.requires_grad_(True)
    o, _ = chunk_gated_delta_rule(q=q, k=k, v=v, beta=beta, g=g)
    do = torch.randn_like(o)
    o.backward(do)
    return o.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach()


def err_ratio(diff, ref):
    ref_rms = ref.pow(2).mean().sqrt().item()
    if ref_rms == 0:
        return float("inf") if diff.abs().max().item() > 0 else 0.0
    return diff.pow(2).mean().sqrt().item() / ref_rms


def main():
    names = sys.argv[1:] or ["bf16"]
    o32, dq32, dk32, dv32 = run_fwd_bwd(torch.float32)
    print(f"[grad] fp32 reference computed "
          f"(o_rms={o32.pow(2).mean().sqrt().item():.4f})", flush=True)
    for name in names:
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[name]
        o, dq, dk, dv = run_fwd_bwd(dtype)
        stats = {}
        for tag, a, b in (("o", o, o32), ("dq", dq, dq32),
                          ("dk", dk, dk32), ("dv", dv, dv32)):
            diff = (a.float() - b.float()).abs()
            stats[tag] = (diff.max().item(), err_ratio(a.float() - b.float(), b.float()))
        ok = all(er <= 5e-2 for _, er in stats.values())
        line = "  ".join(f"{t}: max_abs={ma:.3e} err={er:.3e}"
                         for t, (ma, er) in stats.items())
        print(f"[grad] {name}: {line}  {'PASS' if ok else 'FAIL'}", flush=True)


if __name__ == "__main__":
    main()