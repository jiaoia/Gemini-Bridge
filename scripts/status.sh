#!/usr/bin/env bash
set -euo pipefail
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
CONFIG="${1:-$ROOT/config.local.json}"
case "$CONFIG" in
  /*) ;;
  *) CONFIG="$PWD/$CONFIG" ;;
esac
PIDFILE="${BRIDGE_PIDFILE:-$ROOT/logs/bridge.pid}"
PY="$ROOT/.venv/bin/python"
HEALTH="$ROOT/scripts/check_health.py"

if [ -f "$PIDFILE" ]; then
  pid="$(cat "$PIDFILE" 2>/dev/null || true)"
  if [[ "$pid" =~ ^[1-9][0-9]*$ ]] && [ "$pid" -gt 1 ] && kill -0 "$pid" 2>/dev/null; then
    echo "pid $pid"
    "$PY" "$HEALTH" "$CONFIG" --expect-pid "$pid"
    exit $?
  fi
  rm -f "$PIDFILE"
  echo "removed stale pid file: ${pid:-<empty>}"
fi
echo "no pid file"
"$PY" "$HEALTH" "$CONFIG"
