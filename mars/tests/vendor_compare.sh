#!/usr/bin/env bash
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Vendor-wheel comparison track: dump deterministic op outputs under two
# installations (this tree vs the vendor reference wheel) with identical
# seeds/inputs, then compare the dumps.
#
# Usage:
#   OUR_PYTHON=/path/to/venv-fla/bin/python \
#   VENDOR_PYTHON=/path/to/venv-fla-vendor/bin/python \
#   bash mars/tests/vendor_compare.sh [suite]     # suite: all|gdn|breadth
#
# Requirements: both interpreters must have fla importable; the vendor wheel
# additionally provides the native fla_hpcc extension (used only where its
# gating allows). HPCC_PATH is exported by this script before any Python run.
#
# Exit code: 0 = all compared cases within tolerance, 1 = any mismatch/error.
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "${HERE}/../.." && pwd)"
SUITE="${1:-all}"
OUR_PY="${OUR_PYTHON:?set OUR_PYTHON to the this-tree venv interpreter}"
VENDOR_PY="${VENDOR_PYTHON:?set VENDOR_PYTHON to the vendor-reference venv interpreter}"

export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT="${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}"
[ -d /opt/hpcc/bin ] && export PATH="/opt/hpcc/bin:${PATH}"
[ -d /opt/hpcc/ompi/lib ] && export LD_LIBRARY_PATH="/opt/hpcc/ompi/lib:/opt/hpcc/lib:/opt/hpcc/lib64:${LD_LIBRARY_PATH:-}"

WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

echo "[vendor_compare] dumping OURS (suite=${SUITE}) ..."
"${OUR_PY}" "${REPO}/tests/mars/oracle_dump.py" --suite "${SUITE}" --out "${WORK}/ours.pt" || exit 1
echo "[vendor_compare] dumping VENDOR (suite=${SUITE}) ..."
"${VENDOR_PY}" "${REPO}/tests/mars/oracle_dump.py" --suite "${SUITE}" --out "${WORK}/vendor.pt" || exit 1

echo "[vendor_compare] comparing ..."
"${OUR_PY}" "${REPO}/tests/mars/oracle_compare.py" "${WORK}/ours.pt" "${WORK}/vendor.pt"