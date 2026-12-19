# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Bisect a model forward failure by tracing module execution order.

Registers forward pre-hooks on every submodule, runs one forward pass, and
prints the module call sequence; the last module entered before the
exception is the failing stage.

Usage: python model_bisect.py [gdn]
"""

import sys

import torch

from fla.utils import device


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "gdn"
    from transformers import AutoModelForCausalLM
    if which == "gdn":
        from fla.models import GatedDeltaNetConfig
        config = GatedDeltaNetConfig(
            hidden_size=256, num_hidden_layers=4, num_heads=4)
    else:
        raise SystemExit(f"unknown model {which}")
    model = AutoModelForCausalLM.from_config(config)
    model = model.to(torch.bfloat16).to(device)
    model.eval()

    seq = []
    handles = []

    def pre_hook(module, args):
        seq.append(module)

    for m in model.modules():
        handles.append(m.register_forward_pre_hook(pre_hook))

    B, T = 4, 1024
    input_ids = torch.randint(0, config.vocab_size, (B, T), device=device)
    try:
        with torch.no_grad():
            model(input_ids, output_hidden_states=True)
        print("[bisect] forward OK")
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"[bisect] FAILED: {type(e).__name__}: {str(e)[:200]}")
        print("[bisect] module call sequence (last 12):")
        for m in seq[-12:]:
            extra = ""
            if hasattr(m, "conv_size"):
                extra = f" conv_size={m.conv_size}"
            if hasattr(m, "weight") and torch.is_tensor(m.weight):
                extra += f" w={tuple(m.weight.shape)}"
            print(f"  - {type(m).__name__}{extra}")
    finally:
        for h in handles:
            h.remove()


if __name__ == "__main__":
    main()