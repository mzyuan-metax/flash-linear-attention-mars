# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Standalone repro/bisect for the swiglu_fwdbwd hcTriton launch error.

Tries swiglu forward and backward across sizes/dtypes to isolate the
"memory size or pointer value too large to fit in 32 bit" trigger.

Usage: python swiglu_repro.py
"""

import torch

from fla.modules.activations import swiglu_fwd, swiglu_fwdbwd
from fla.utils import device


def try_case(name, rows, cols, dtype):
    x = torch.randn(rows, cols, device=device).to(dtype)
    y = torch.randn(rows, cols, device=device).to(dtype)
    try:
        z = swiglu_fwd(x, y)
        fwd_ok = torch.isfinite(z).all().item()
    except Exception as e:  # noqa: BLE001
        print(f"[repro] {name}: FWD FAIL {type(e).__name__}: {str(e)[:120]}")
        return
    g = torch.randn(rows, cols, device=device).to(dtype)
    try:
        dx, dy = swiglu_fwdbwd(x, y, g)
        bwd_ok = torch.isfinite(dx).all().item() and torch.isfinite(dy).all().item()
        print(f"[repro] {name}: OK (fwd_finite={fwd_ok}, bwd_finite={bwd_ok})")
    except Exception as e:  # noqa: BLE001
        print(f"[repro] {name}: fwd OK, BWD FAIL {type(e).__name__}: {str(e)[:120]}")


def main():
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        name = {torch.bfloat16: "bf16", torch.float16: "fp16",
                torch.float32: "fp32"}[dtype]
        # model context: [B*T, intermediate] = [4096, 768]
        try_case(f"{name} 4096x768", 4096, 768, dtype)
        # size ladder at bf16/fp16 to find threshold
        if dtype is not torch.float32:
            try_case(f"{name} 1024x768", 1024, 768, dtype)
            try_case(f"{name} 256x768", 256, 768, dtype)
            try_case(f"{name} 64x768", 64, 768, dtype)
        # shape variation at failing size class
        try_case(f"{name} 2048x1536", 2048, 1536, dtype)


if __name__ == "__main__":
    main()