#!/usr/bin/env bash
set -euo pipefail
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
CONFIG="${1:-$ROOT/config.local.json}"
case "$CONFIG" in
  /*) ;;
  *) CONFIG="$PWD/$CONFIG" ;;
esac
PIDFILE="${BRIDGE_PIDFILE:-$ROOT/logs/bridge.pid}"
SERVICELOG="${BRIDGE_SERVICELOG:-$ROOT/logs/service.log}"
LOCK="${BRIDGE_LOCKFILE:-$ROOT/logs/bridge-start.lock}"
PY="$ROOT/.venv/bin/python"
HEALTH="$ROOT/scripts/check_health.py"
mkdir -p "$(dirname "$PIDFILE")" "$(dirname "$SERVICELOG")" "$(dirname "$LOCK")"

# Serialize start management.  A double tap must not clean the other caller's
# fresh PID file while it is still being verified.
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "gemini-bridge start failed: start_in_progress" >&2
  exit 1
fi

log_control() {
  printf '[service-control] %s %s\n' "$(date '+%F %T')" "$*" >> "$SERVICELOG" 2>/dev/null || true
}
valid_pid() {
  [[ "${1:-}" =~ ^[1-9][0-9]*$ ]] && [ "$1" -gt 1 ]
}

if [ ! -f "$CONFIG" ]; then
  msg="gemini-bridge start failed: config_missing"
  echo "$msg" >&2
  log_control "start_failed reason=config_missing"
  exit 2
fi

# Remove a stale PID only after the recorded instance cannot be healthy.
if [ -f "$PIDFILE" ]; then
  old="$(cat "$PIDFILE" 2>/dev/null || true)"
  if ! valid_pid "$old" || ! kill -0 "$old" 2>/dev/null; then
    rm -f "$PIDFILE"
    echo "removed stale pid file: ${old:-<empty>}" >&2
    log_control "stale_pid_removed"
  else
    if out="$("$PY" "$HEALTH" "$CONFIG" --expect-pid "$old" 2>&1)"; then
      echo "gemini-bridge is already running: pid $old"
      echo "$out"
      log_control "already_running"
      exit 0
    else
      rc=$?
    fi
    if "$PY" -m gemini_bridge.lifecycle verify-instance --config "$CONFIG" --pid "$old" >/dev/null 2>&1; then
      msg="gemini-bridge start failed: existing instance failed health/version check (exit $rc): $out"
      echo "$msg" >&2
      log_control "start_failed reason=existing_instance_check_failed"
      exit 1
    fi
    rm -f "$PIDFILE"
    echo "removed stale pid file: $old" >&2
    log_control "stale_pid_removed"
  fi
fi

# Refuse to start another process when the configured port already answers.
if out="$("$PY" "$HEALTH" "$CONFIG" 2>&1)"; then
  msg="gemini-bridge start failed: a healthy bridge is already listening but no verified pid file exists"
  echo "$msg" >&2
  echo "$out" >&2
  log_control "start_failed reason=healthy_without_verified_pid"
  exit 1
else
  rc=$?
  if [ "$rc" -ne 2 ]; then
    msg="gemini-bridge start failed: port already has a service that failed health/version/identity check (exit $rc): $out"
    echo "$msg" >&2
    log_control "start_failed reason=port_service_check_failed"
    exit 1
  fi
fi

# Do not leak the start-management lock descriptor into the long-lived child.
nohup "$ROOT/scripts/run.sh" "$CONFIG" >> "$SERVICELOG" 2>&1 9>&- &
pid="$!"
echo "$pid" > "$PIDFILE"

for _ in $(seq 1 50); do
  if ! kill -0 "$pid" 2>/dev/null; then
    msg="gemini-bridge start failed: process_exited_before_healthy"
    echo "$msg" >&2
    "$PY" -m gemini_bridge.lifecycle start-failed --config "$CONFIG" --pid "$pid" --reason process_exited >/dev/null 2>&1 || true
    log_control "start_failed reason=process_exited"
    rm -f "$PIDFILE"
    exit 1
  fi
  if out="$("$PY" "$HEALTH" "$CONFIG" --expect-pid "$pid" 2>&1)"; then
    echo "gemini-bridge started: pid $pid"
    echo "$out"
    "$PY" -m gemini_bridge.lifecycle health-ok --config "$CONFIG" --pid "$pid" >/dev/null 2>&1 || true
    log_control "started"
    exit 0
  else
    rc=$?
    if [ "$rc" -ne 2 ]; then
      msg="gemini-bridge start failed: health/version/identity check rejected the new process (exit $rc): $out"
      echo "$msg" >&2
      "$PY" -m gemini_bridge.lifecycle start-failed --config "$CONFIG" --pid "$pid" --reason health_check_rejected >/dev/null 2>&1 || true
      log_control "start_failed reason=health_check_rejected"
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
      rm -f "$PIDFILE"
      exit 1
    fi
  fi
  sleep 0.2
done

msg="gemini-bridge start failed: health_timeout"
echo "$msg" >&2
"$PY" -m gemini_bridge.lifecycle start-failed --config "$CONFIG" --pid "$pid" --reason health_timeout >/dev/null 2>&1 || true
log_control "start_failed reason=health_timeout"
kill "$pid" 2>/dev/null || true
wait "$pid" 2>/dev/null || true
rm -f "$PIDFILE"
exit 1
