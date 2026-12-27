#!/usr/bin/env bash
set -euo pipefail
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
CONFIG="${1:-$ROOT/config.local.json}"
case "$CONFIG" in
  /*) ;;
  *) CONFIG="$PWD/$CONFIG" ;;
esac
PIDFILE="${BRIDGE_PIDFILE:-$ROOT/logs/bridge.pid}"
LOCK="${BRIDGE_LOCKFILE:-$ROOT/logs/bridge-start.lock}"
PY="$ROOT/.venv/bin/python"
mkdir -p "$(dirname "$PIDFILE")" "$(dirname "$LOCK")"

exec 9>"$LOCK"
if ! flock -n 9; then
  echo "gemini-bridge stop failed: start_in_progress" >&2
  exit 1
fi

if [ ! -f "$PIDFILE" ]; then
  echo "gemini-bridge is not running (no pid file)" >&2
  exit 1
fi
pid="$(cat "$PIDFILE" 2>/dev/null || true)"
if ! [[ "$pid" =~ ^[1-9][0-9]*$ ]] || [ "$pid" -le 1 ] || ! kill -0 "$pid" 2>/dev/null; then
  rm -f "$PIDFILE"
  echo "gemini-bridge is not running (removed stale pid ${pid:-<empty>})" >&2
  exit 1
fi

if ! out="$("$PY" -m gemini_bridge.lifecycle stop-request --config "$CONFIG" --pidfile "$PIDFILE" 2>&1)"; then
  echo "gemini-bridge stop refused: $out" >&2
  exit 1
fi

for _ in $(seq 1 100); do
  if ! kill -0 "$pid" 2>/dev/null; then
    rm -f "$PIDFILE"
    echo "gemini-bridge stopped"
    exit 0
  fi
  sleep 0.1
done
echo "gemini-bridge did not stop within 10s" >&2
exit 1
