#!/usr/bin/env bash
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Upstream pytest matrix runner (real Mars GPU machine).
#
# Runs each upstream op test file independently with a per-file timeout, so
# one hanging/failing file does not block the rest. Results are appended to
# a summary log; per-file logs go to the work dir.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_upstream.sh [test-glob]
#   TEST_FILES="tests/ops/test_a.py tests/ops/test_b.py" bash ... (override list)
#   PER_FILE_TIMEOUT=1800 bash ...
#
# Exit code: 0 = all files pass, 1 = any file failed/timed out.
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "${HERE}/../.." && pwd)"
PY="${PYTHON:-python3}"
PER_FILE_TIMEOUT="${PER_FILE_TIMEOUT:-1800}"
WORK="${WORK_DIR:-/tmp/fla-upstream}"

export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT="${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
[ -d /opt/hpcc/bin ] && export PATH="/opt/hpcc/bin:${PATH}"
[ -d /opt/hpcc/ompi/lib ] && export LD_LIBRARY_PATH="/opt/hpcc/ompi/lib:/opt/hpcc/lib:/opt/hpcc/lib64:${LD_LIBRARY_PATH:-}"

mkdir -p "${WORK}"
SUMMARY="${WORK}/summary.txt"
: > "${SUMMARY}"

if [ -n "${TEST_FILES:-}" ]; then
    FILES="${TEST_FILES}"
else
    FILES=$(cd "${REPO}" && ls tests/ops/test_*.py)
fi

cd "${REPO}"
RC=0
for f in ${FILES}; do
    name=$(basename "${f}" .py)
    log="${WORK}/${name}.log"
    echo "[run_upstream] === ${name} (timeout ${PER_FILE_TIMEOUT}s) ==="
    if timeout "${PER_FILE_TIMEOUT}" "${PY}" -m pytest -q "${f}" > "${log}" 2>&1; then
        tail_line=$(tail -1 "${log}")
        echo "[run_upstream] PASS ${name}: ${tail_line}"
        echo "PASS ${name} ${tail_line}" >> "${SUMMARY}"
    else
        rc=$?
        tail_line=$(tail -1 "${log}")
        if [ ${rc} -eq 124 ]; then
            echo "[run_upstream] TIMEOUT ${name}"
            echo "TIMEOUT ${name}" >> "${SUMMARY}"
        else
            echo "[run_upstream] FAIL ${name}: ${tail_line}"
            echo "FAIL ${name} ${tail_line}" >> "${SUMMARY}"
        fi
        RC=1
    fi
done

echo "=============================================================="
echo "[run_upstream] SUMMARY (${SUMMARY})"
cat "${SUMMARY}"
exit ${RC}