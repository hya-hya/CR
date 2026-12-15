#!/usr/bin/env bash
# FL Royale 原版皇室战争离线对战入口（支持 check / prepare / compat / pull / build / run）。
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python="${FL_PYTHON:-$repo/fl_royale/.venv/bin/python}"
if [[ ! -x "$python" && -z "${FL_PYTHON:-}" ]]; then
    python="$repo/.venv/bin/python"
fi
subcmd=""
if [[ $# -gt 0 ]]; then
    case "$1" in
        run|check|prepare|compat|build|pull)
            subcmd="$1"
            shift
            ;;
    esac
fi
if [[ -n "${CKPT:-}" && "$subcmd" != "pull" ]]; then
    set -- --checkpoint "$CKPT" "$@"
fi
if [[ -n "$subcmd" ]]; then
    set -- "$subcmd" "$@"
fi
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
exec "$python" -X utf8 -m fl_royale "$@"
