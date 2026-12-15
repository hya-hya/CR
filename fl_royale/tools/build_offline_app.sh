#!/usr/bin/env bash
# FL Royale Linux / macOS 构建入口（与 tools/build_offline_app.ps1 对等）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -n "${FL_PYTHON:-}" ]]; then
    PYTHON="${FL_PYTHON}"
elif [[ -x "${PROJECT_DIR}/.venv/bin/python" ]]; then
    PYTHON="${PROJECT_DIR}/.venv/bin/python"
else
    PYTHON="python3"
fi

ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --python)
            PYTHON="$2"
            shift 2
            ;;
        *)
            ARGS+=("$1")
            shift
            ;;
    esac
done

exec "${PYTHON}" -B "${SCRIPT_DIR}/build.py" "${ARGS[@]}"
