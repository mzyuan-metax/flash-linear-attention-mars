# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""GDN demo: chunk gated delta rule op + GatedDeltaNet model generation.

Runs on a real Mars GPU machine inside the fla venv. HPCC_PATH is exported
automatically below BEFORE torch is imported (Mars torch reads it at import
time).

Usage:
    CUDA_VISIBLE_DEVICES=1 python mars/samples/gdn-demo/gdn_demo.py
"""

import os
import sys

# MUST run before torch import: Mars torch gates the hpcc backend on HPCC_PATH.
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")
os.environ.setdefault("HTCC_TOOLCHAIN_PROGRAM_TIMEOUT", "1200")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def op_demo():
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    torch.manual_seed(42)
    B, T, H, HV, D = 2, 512, 4, 4, 128
    dtype = torch.bfloat16
    q = F.normalize(torch.randn(B, T, H, D), p=2, dim=-1).to(dtype).cuda()
    k = F.normalize(torch.randn(B, T, H, D), p=2, dim=-1).to(dtype).cuda()
    v = torch.randn(B, T, HV, D).to(dtype).cuda()
    beta = torch.rand(B, T, HV).sigmoid().to(dtype).cuda()
    g = F.logsigmoid(torch.randn(B, T, HV)).to(dtype).cuda()

    o, ht = chunk_gated_delta_rule(q=q, k=k, v=v, beta=beta, g=g,
                                   output_final_state=True)
    print(f"[op] chunk_gated_delta_rule: o={tuple(o.shape)} "
          f"ht={tuple(ht.shape)} finite={torch.isfinite(o).all().item()}")
    assert o.shape == (B, T, HV, D) and torch.isfinite(o).all()
    return o


def model_demo():
    from fla.models.gated_deltanet import (
        GatedDeltaNetConfig, GatedDeltaNetForCausalLM)

    torch.manual_seed(0)
    cfg = GatedDeltaNetConfig(
        vocab_size=256, hidden_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2,
        linear_num_value_heads=2, linear_num_key_heads=2,
        linear_key_head_dim=32, linear_value_head_dim=32,
        linear_conv_kernel_dim=4, max_position_embeddings=256,
    )
    model = GatedDeltaNetForCausalLM(cfg).cuda()
    ids = torch.randint(0, 256, (1, 32)).cuda()
    out = model(input_ids=ids)
    print(f"[model] forward: logits={tuple(out.logits.shape)} "
          f"finite={torch.isfinite(out.logits).all().item()}")
    gen = model.generate(ids, max_new_tokens=8, do_sample=False)
    print(f"[model] generate: {tuple(gen.shape)} "
          f"finite={torch.isfinite(gen.float()).all().item()}")
    assert out.logits.shape == (1, 32, 256) and gen.shape[-1] == 40


if __name__ == "__main__":
    op_demo()
    model_demo()
    print("[demo] ALL OK")
    sys.exit(0)