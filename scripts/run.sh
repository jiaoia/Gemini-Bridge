#!/usr/bin/env bash
set -euo pipefail
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
CONFIG="${1:-$ROOT/config.local.json}"
cd "$ROOT"
# Drop inherited proxy/routing variables.  The service reads its route only
# from the explicit config file (upstream.proxy_url).
exec env -i \
  PATH="$ROOT/.venv/bin:/usr/local/bin:/usr/bin:/bin" \
  HOME="${HOME:-/root}" \
  LANG=C.UTF-8 \
  TZ="${TZ:-Asia/Shanghai}" \
  PYTHONUNBUFFERED=1 \
  "$ROOT/.venv/bin/python" -m gemini_bridge --config "$CONFIG"
