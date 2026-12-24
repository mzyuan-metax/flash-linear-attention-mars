#!/usr/bin/env bash
# flash-linear-attention-mars 依赖安装脚本（离线感知）。
#
# 离线真机（air-gapped）：WHEELHOUSE 指向本地 wheel 目录，pip 全离线安装
#   （--no-index --find-links，不解析远端）。
# 在线环境：无 WHEELHOUSE 时直接走默认索引安装。
#
# 用法：
#   bash mars/scripts/install_deps.sh                 # 默认当前 python3
#   PYTHON=/path/to/venv/bin/python bash mars/scripts/install_deps.sh
#   WHEELHOUSE=/path/to/wheels bash mars/scripts/install_deps.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REQ="${HERE}/../requirements.txt"
PY="${PYTHON:-python3}"
WHEELHOUSE="${WHEELHOUSE:-}"

[ -f "${REQ}" ] || { echo "missing ${REQ}" >&2; exit 1; }

if [ -n "${WHEELHOUSE}" ]; then
    echo "[install_deps] offline mode: wheelhouse=${WHEELHOUSE}"
    "${PY}" -m pip install --no-index --find-links "${WHEELHOUSE}" -r "${REQ}"
else
    echo "[install_deps] online/default-index mode"
    "${PY}" -m pip install -r "${REQ}"
fi

"${PY}" - <<'EOF'
import torch, triton, einops
print(f"[install_deps] torch={torch.__version__} triton={triton.__version__} einops={einops.__version__}")
try:
    import transformers
    print(f"[install_deps] transformers={transformers.__version__}")
except ImportError:
    print("[install_deps] transformers not installed (model-layer only; op tests unaffected)")
EOF
echo "[install_deps] done"