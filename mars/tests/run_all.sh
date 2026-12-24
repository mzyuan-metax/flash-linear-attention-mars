#!/usr/bin/env bash
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# One-click functional test entry for flash-linear-attention-mars on a real
# Mars GPU machine.
#
# Usage:
#   bash mars/tests/run_all.sh                 # focused suites (ops numeric +
#                                              # api contract + gating/fallback)
#   bash mars/tests/run_all.sh --upstream      # additionally run the upstream
#                                              # pytest matrix subset
#   CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh
#
# Environment:
#   HPCC_PATH must point at the HTHPCC SDK (default /opt/hpcc). Each test
#   script re-exports it before importing torch (Mars torch reads it at
#   import time).
#   PYTHON: interpreter to use (default: python3 on PATH).
#
# Exit code: 0 = all suites pass, 1 = any failure.
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "${HERE}/../.." && pwd)"
PY="${PYTHON:-python3}"

export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT="${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
[ -d /opt/hpcc/bin ] && export PATH="/opt/hpcc/bin:${PATH}"
[ -d /opt/hpcc/ompi/lib ] && export LD_LIBRARY_PATH="/opt/hpcc/ompi/lib:/opt/hpcc/lib:/opt/hpcc/lib64:${LD_LIBRARY_PATH:-}"

RUN_UPSTREAM=0
[ "${1:-}" = "--upstream" ] && RUN_UPSTREAM=1

declare -a NAMES=() STATUS=()

run_suite() {
    local name="$1"; shift
    echo "=============================================================="
    echo "[run_all] suite: ${name}"
    echo "=============================================================="
    if "$@"; then
        NAMES+=("${name}"); STATUS+=("PASS")
    else
        NAMES+=("${name}"); STATUS+=("FAIL")
    fi
}

run_suite "ops_numeric" "${PY}" "${REPO}/mars/tests/test_ops_numeric.py"
run_suite "api_contract" "${PY}" "${REPO}/mars/tests/test_api_contract.py"
run_suite "gating_fallback" "${PY}" "${REPO}/mars/tests/test_gating_fallback.py"

if [ "${RUN_UPSTREAM}" = "1" ]; then
    run_suite "upstream_pytest" "${PY}" -m pytest -q \
        "${REPO}/tests/ops/test_gated_delta.py" \
        "${REPO}/tests/ops/test_delta.py" \
        "${REPO}/tests/ops/test_simple_gla.py" \
        "${REPO}/tests/ops/test_gla.py" \
        "${REPO}/tests/ops/test_linear_attn.py" \
        "${REPO}/tests/ops/test_retention.py" \
        "${REPO}/tests/ops/test_rwkv6.py" \
        "${REPO}/tests/ops/test_kda.py" \
        "${REPO}/tests/ops/test_comba.py" \
        "${REPO}/tests/ops/test_hgrn.py" \
        "${REPO}/tests/ops/test_gsa.py" \
        "${REPO}/tests/ops/test_solve_tril.py" \
        "${REPO}/tests/ops/test_utils.py" \
        "${REPO}/tests/ops/test_index.py"
fi

echo "=============================================================="
echo "[run_all] FINAL SUMMARY"
echo "=============================================================="
RC=0
for i in "${!NAMES[@]}"; do
    echo "  ${STATUS[$i]}  ${NAMES[$i]}"
    [ "${STATUS[$i]}" = "FAIL" ] && RC=1
done
exit "${RC}"