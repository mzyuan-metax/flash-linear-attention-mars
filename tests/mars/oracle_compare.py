# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Compare two oracle dumps produced by ``oracle_dump.py``.

Reports per-tensor max_abs / err_ratio (RMS diff / RMS ref) and applies
tolerance gates. Exit code is non-zero when any gate fails.

Usage:
    python oracle_compare.py A.pt B.pt [--label-a ours] [--label-b ref]
        [--max-abs 5e-2] [--err-ratio 1e-2]
"""

import argparse
import sys

import torch


def err_ratio(diff, ref):
    ref_rms = ref.pow(2).mean().sqrt().item()
    if ref_rms == 0:
        return float("inf") if diff.abs().max().item() > 0 else 0.0
    return diff.pow(2).mean().sqrt().item() / ref_rms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--label-a", default="A")
    parser.add_argument("--label-b", default="B")
    parser.add_argument("--max-abs", type=float, default=5e-2)
    parser.add_argument("--err-ratio", type=float, default=1e-2)
    args = parser.parse_args()

    A = torch.load(args.a, map_location="cpu", weights_only=True)
    B = torch.load(args.b, map_location="cpu", weights_only=True)

    failed = []
    print(f"{'case':38s} {'tensor':6s} {'max_abs':>10s} {'err_ratio':>10s}  verdict")
    for case in sorted(set(A) | set(B)):
        if case not in A or case not in B:
            print(f"{case:38s} {'-':6s} MISSING in {'one dump':6s}  FAIL")
            failed.append(case)
            continue
        a, b = A[case], B[case]
        if isinstance(a, dict) and "__error__" in a:
            print(f"{case:38s} {'-':6s} error in {args.label_a}: {a['__error__']}")
            failed.append(case)
            continue
        if isinstance(b, dict) and "__error__" in b:
            print(f"{case:38s} {'-':6s} error in {args.label_b}: {b['__error__']}")
            failed.append(case)
            continue
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                print(f"{case:38s} {key:6s} key mismatch  FAIL")
                failed.append((case, key))
                continue
            ta, tb = a[key].float(), b[key].float()
            if not (torch.isfinite(ta).all() and torch.isfinite(tb).all()):
                print(f"{case:38s} {key:6s} NON-FINITE  FAIL")
                failed.append((case, key))
                continue
            diff = (ta - tb).abs()
            ma = diff.max().item()
            er = err_ratio(ta - tb, tb)
            ok = ma <= args.max_abs and er <= args.err_ratio
            print(f"{case:38s} {key:6s} {ma:10.3e} {er:10.3e}  {'PASS' if ok else 'FAIL'}")
            if not ok:
                failed.append((case, key))

    if failed:
        print(f"\nRESULT: FAIL ({len(failed)} entries): {failed}")
        sys.exit(1)
    print("\nRESULT: PASS")


if __name__ == "__main__":
    main()