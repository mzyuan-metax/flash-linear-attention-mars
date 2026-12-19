# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Probe the GDN chunk backward path across dtypes to characterize the
hcTriton compilation gap. Uses a fresh TRITON_CACHE_DIR so the failing
kernel can be identified from the cache contents afterwards.

Usage: TRITON_CACHE_DIR=/tmp/x python bisect_bwd.py [bf16 fp16 fp32]
"""

import sys

import torch
import torch.nn.functional as F

from fla.utils import device


def run(dtype):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    torch.manual_seed(0)
    B, T, H, HV, D = 1, 256, 2, 2, 128
    q = F.normalize(torch.randn(B, T, H, D), p=2, dim=-1).to(device, dtype)
    k = F.normalize(torch.randn(B, T, H, D), p=2, dim=-1).to(device, dtype)
    v = torch.randn(B, T, HV, D).to(device, dtype)
    beta = torch.rand(B, T, HV).to(device, dtype)
    g = F.logsigmoid(torch.randn(B, T, HV)).to(device, dtype)
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    o, _ = chunk_gated_delta_rule(q=q, k=k, v=v, beta=beta, g=g)
    do = torch.randn_like(o)
    o.backward(do)
    ok = all(t.grad is not None and torch.isfinite(t.grad).all() for t in (q, k, v))
    print(f"[bisect] dtype={dtype} BWD {'OK' if ok else 'NON-FINITE GRAD'}", flush=True)


if __name__ == "__main__":
    dtypes = sys.argv[1:] or ["bf16"]
    for name in dtypes:
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16,
                 "fp32": torch.float32}[name]
        try:
            run(dtype)
        except Exception as e:  # noqa: BLE001
            msg = str(e).replace("\n", " | ")[:300]
            print(f"[bisect] dtype={name} FAILED: {type(e).__name__}: {msg}", flush=True)