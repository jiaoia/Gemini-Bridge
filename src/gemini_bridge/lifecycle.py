"""Process lifecycle diagnostics for alpha.7.

The service still owns its PID file and /health contract.  This module adds a
rotating, event-only lifecycle log plus an atomic current-run marker.  It never
invents a signal or a cause for a process that disappeared without a trace.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
import time
from typing import Any

from . import __version__ as PACKAGE_VERSION

LOG_NAME = "lifecycle.jsonl"
MARKER_NAME = "lifecycle-state.json"
_LOG_MAX_BYTES = 1_048_576
_LOG_BACKUP_COUNT = 3

EVENT_NAMES = {
    "start_begin",
    "health_ok",
    "start_failed",
    "stop_requested",
    "cleanup_done",
    "process_exit",
    "previous_exit_confirmed",
    "previous_exit_unconfirmed",
    "previous_exit_unknown",
}
SOURCES = {"main", "start_script", "stop_script", "shutdown", "lifecycle"}
MARKER_STATES = {"starting", "healthy", "stopping", "exited", "failed"}
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_PID_RE = re.compile(r"^[1-9][0-9]*$")
_WARNED_PATHS: set[str] = set()


class LifecycleError(RuntimeError):
    pass


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _warn_once(log_dir: Path) -> None:
    key = str(Path(log_dir).resolve())
    if key in _WARNED_PATHS:
        return
    _WARNED_PATHS.add(key)
    print("gemini-bridge: lifecycle diagnostics unavailable", file=sys.stderr)


def process_alive(pid: int) -> bool | None:
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 1:
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return None
    except OSError:
        return None
    return True


def process_identity(pid: int) -> str | None:
    """Return a boot-id/starttime identity for pid, or None if unreadable."""

    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 1:
        return None
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        tail = stat.rsplit(")", 1)[1].split()
        starttime = tail[19]
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(
            encoding="utf-8"
        ).strip()
    except (OSError, IndexError):
        return None
    if not starttime or not boot_id:
        return None
    return f"{boot_id}:{starttime}"


def valid_pid(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 1 else None
    if not isinstance(value, str) or not _PID_RE.fullmatch(value):
        return None
    pid = int(value)
    return pid if pid > 1 else None


def _append_event_file(log_dir: Path, record: dict[str, Any]) -> bool:
    try:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / LOG_NAME
        logger = logging.getLogger(
            f"gemini_bridge.lifecycle.{os.getpid()}.{os.urandom(4).hex()}"
        )
        logger.setLevel(logging.INFO)
        logger.propagate = False
        handler = RotatingFileHandler(
            path,
            maxBytes=_LOG_MAX_BYTES,
            backupCount=_LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
        try:
            handler.setFormatter(logging.Formatter("%(message)s"))
            logger.addHandler(handler)
            logger.info(
                json.dumps(record, ensure_ascii=False, separators=(",", ":"))
            )
        finally:
            logger.removeHandler(handler)
            handler.close()
        return True
    except Exception:
        _warn_once(Path(log_dir))
        return False


def emit_event(
    log_dir: Path,
    *,
    event: str,
    source: str,
    run_id: str,
    version: str = PACKAGE_VERSION,
    pid: int | None = None,
    elapsed_ms: float | None = None,
    **fields: Any,
) -> bool:
    if event not in EVENT_NAMES or source not in SOURCES:
        return False
    if not isinstance(run_id, str) or not _RUN_ID_RE.fullmatch(run_id):
        return False
    record: dict[str, Any] = {
        "event": event,
        "source": source,
        "run_id": run_id,
        "ts": now_iso(),
        "version": version,
        "pid": pid if pid is not None else os.getpid(),
    }
    if elapsed_ms is not None:
        record["elapsed_ms"] = round(float(elapsed_ms), 2)
    allowed = {
        "state",
        "reason",
        "previous_run_id",
        "previous_pid",
        "outcome",
        "exit_code",
        "started_at",
    }
    for key in allowed:
        if key in fields and fields[key] is not None:
            record[key] = fields[key]
    return _append_event_file(Path(log_dir), record)


def _timezone_aware(value: str) -> bool:
    try:
        return datetime.fromisoformat(value).tzinfo is not None
    except ValueError:
        return False


def validate_marker(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    required = {"run_id", "pid", "process_start", "started_at", "state", "version"}
    if not required.issubset(data):
        return False
    if not isinstance(data["run_id"], str) or not _RUN_ID_RE.fullmatch(data["run_id"]):
        return False
    if isinstance(data["pid"], bool) or not isinstance(data["pid"], int) or data["pid"] <= 1:
        return False
    if not isinstance(data["process_start"], str) or not data["process_start"]:
        return False
    if not isinstance(data["started_at"], str) or not _timezone_aware(data["started_at"]):
        return False
    if data.get("state") not in MARKER_STATES:
        return False
    if not isinstance(data.get("version"), str) or not data["version"]:
        return False
    return True


def read_marker(log_dir: Path) -> tuple[dict[str, Any] | None, str]:
    path = Path(log_dir) / MARKER_NAME
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, "missing"
    except OSError:
        return None, "invalid"
    try:
        data = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, "invalid"
    if not validate_marker(data):
        return None, "invalid"
    return data, "ok"


def _atomic_marker_write(log_dir: Path, payload: dict[str, Any]) -> bool:
    log_dir = Path(log_dir)
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{MARKER_NAME}.", dir=str(log_dir), text=True
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, log_dir / MARKER_NAME)
        finally:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass
        return True
    except Exception:
        _warn_once(log_dir)
        return False


def update_marker_state(
    log_dir: Path, *, run_id: str, pid: int, state: str
) -> bool:
    marker, status = read_marker(log_dir)
    if status != "ok" or marker is None:
        return False
    if marker["run_id"] != run_id or marker["pid"] != pid:
        return False
    if state not in MARKER_STATES:
        return False
    marker["state"] = state
    return _atomic_marker_write(Path(log_dir), marker)


def _normal_exit_recorded(log_dir: Path, run_id: str) -> bool:
    log_dir = Path(log_dir)
    paths = sorted(log_dir.glob(LOG_NAME + "*"))
    for path in paths:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                isinstance(record, dict)
                and record.get("run_id") == run_id
                and record.get("event") == "process_exit"
                and record.get("outcome") == "normal"
            ):
                return True
    return False


class Lifecycle:
    def __init__(
        self,
        log_dir: Path,
        run_id: str,
        version: str = PACKAGE_VERSION,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.run_id = run_id
        self.version = version
        self.pid = os.getpid()
        self.process_start = process_identity(self.pid)
        self.started_at = now_iso()
        self._started_monotonic: float | None = time.monotonic()

    def _event(
        self, event: str, source: str, *, pid: int | None = None, **fields: Any
    ) -> None:
        elapsed_ms = (
            None
            if self._started_monotonic is None
            else (time.monotonic() - self._started_monotonic) * 1000.0
        )
        emit_event(
            self.log_dir,
            event=event,
            source=source,
            run_id=self.run_id,
            version=self.version,
            pid=pid if pid is not None else self.pid,
            elapsed_ms=elapsed_ms,
            **fields,
        )

    def _marker_payload(self, state: str) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "pid": self.pid,
            "process_start": self.process_start,
            "started_at": self.started_at,
            "state": state,
            "version": self.version,
        }

    def _write_marker(self, state: str) -> bool:
        if not validate_marker(self._marker_payload(state)):
            _warn_once(self.log_dir)
            return False
        return _atomic_marker_write(self.log_dir, self._marker_payload(state))

    def _check_previous(self) -> None:
        marker, status = read_marker(self.log_dir)
        if status == "missing":
            self._event("previous_exit_unknown", "main", reason="missing_marker")
            return
        if status != "ok" or marker is None:
            self._event("previous_exit_unknown", "main", reason="invalid_marker")
            return
        alive = process_alive(marker["pid"])
        identity = process_identity(marker["pid"])
        if alive is True and identity is not None and identity == marker["process_start"]:
            self._event(
                "start_failed",
                "main",
                reason="previous_instance_alive",
                previous_run_id=marker["run_id"],
                previous_pid=marker["pid"],
            )
            raise LifecycleError("previous_instance_alive")
        if alive is None or (alive is True and identity is None):
            self._event("previous_exit_unknown", "main", reason="identity_unverifiable")
            return
        if _normal_exit_recorded(self.log_dir, marker["run_id"]):
            self._event(
                "previous_exit_confirmed",
                "main",
                previous_run_id=marker["run_id"],
                previous_pid=marker["pid"],
            )
        else:
            self._event(
                "previous_exit_unconfirmed",
                "main",
                reason="no_normal_exit_record",
                previous_run_id=marker["run_id"],
                previous_pid=marker["pid"],
            )

    def start(self) -> None:
        self._check_previous()
        self._event("start_begin", "main", state="starting")
        self._write_marker("starting")

    def health_ok(self) -> None:
        self._event("health_ok", "start_script", state="healthy")
        update_marker_state(
            self.log_dir, run_id=self.run_id, pid=self.pid, state="healthy"
        )

    def start_failed(self, reason: str, source: str = "main") -> None:
        self._event("start_failed", source, reason=reason)
        if source in {"main", "start_script"}:
            update_marker_state(
                self.log_dir, run_id=self.run_id, pid=self.pid, state="failed"
            )

    async def on_shutdown(self, app: Any) -> None:
        del app
        self._event("cleanup_done", "shutdown")

    def process_exit(self, outcome: str, exit_code: int | None = None) -> None:
        self._event("process_exit", "main", outcome=outcome, exit_code=exit_code)
        if outcome == "normal":
            update_marker_state(
                self.log_dir, run_id=self.run_id, pid=self.pid, state="exited"
            )
        else:
            update_marker_state(
                self.log_dir, run_id=self.run_id, pid=self.pid, state="failed"
            )

    def verify_instance(self, config_path: Path) -> tuple[bool, str]:
        marker, status = read_marker(self.log_dir)
        if status != "ok" or marker is None:
            return False, f"marker_{status}"
        if marker["pid"] != self.pid:
            return False, "pid_mismatch"
        if self.process_start is None:
            return False, "identity_unavailable"
        if marker["process_start"] != self.process_start:
            return False, "identity_mismatch"
        if process_alive(self.pid) is not True:
            return False, "process_missing"
        try:
            raw = Path(f"/proc/{self.pid}/cmdline").read_bytes()
            cwd = Path(os.readlink(f"/proc/{self.pid}/cwd"))
        except OSError:
            return False, "process_unreadable"
        args = [part.decode("utf-8", "ignore") for part in raw.split(b"\0") if part]
        if not any(
            args[index] == "-m" and args[index + 1] == "gemini_bridge"
            for index in range(len(args) - 1)
        ):
            return False, "module_mismatch"
        for index, part in enumerate(args[:-1]):
            if part == "--config":
                process_config = Path(args[index + 1])
                if not process_config.is_absolute():
                    process_config = cwd / process_config
                if process_config.resolve() == Path(config_path).resolve():
                    return True, "ok"
                return False, "config_mismatch"
        return False, "config_missing"


def log_dir_for_config(config_path: str | Path) -> Path:
    from .config import load_config

    return Path(load_config(str(config_path)).logging.file).parent


def _lifecycle_from_marker(
    log_dir: Path,
    *,
    pid: int,
    version: str | None = None,
    require_identity: bool = True,
) -> tuple[Lifecycle | None, str]:
    marker, status = read_marker(log_dir)
    if status != "ok" or marker is None:
        return None, f"marker_{status}"
    candidate = Lifecycle(log_dir, marker["run_id"], version or marker["version"])
    candidate.pid = pid
    candidate.process_start = process_identity(pid)
    candidate.started_at = marker["started_at"]
    candidate._started_monotonic = None
    if require_identity and (
        candidate.process_start is None
        or candidate.process_start != marker["process_start"]
    ):
        return None, "identity_unverifiable"
    if marker["pid"] != pid:
        return None, "pid_mismatch"
    return candidate, "ok"


def _cli_health_ok(args: argparse.Namespace) -> int:
    try:
        log_dir = log_dir_for_config(args.config)
    except Exception:
        return 2
    lifecycle, reason = _lifecycle_from_marker(log_dir, pid=args.pid)
    if lifecycle is None:
        print(f"lifecycle health event not recorded: {reason}")
        return 2
    lifecycle.health_ok()
    return 0


def _cli_start_failed(args: argparse.Namespace) -> int:
    try:
        log_dir = log_dir_for_config(args.config)
    except Exception:
        return 2
    lifecycle, reason = _lifecycle_from_marker(
        log_dir, pid=args.pid, require_identity=False
    )
    if lifecycle is None:
        print(f"lifecycle start event not recorded: {reason}")
        return 2
    lifecycle.start_failed(args.reason, source="start_script")
    return 0


def _cli_verify_instance(args: argparse.Namespace) -> int:
    try:
        log_dir = log_dir_for_config(args.config)
    except Exception:
        print("config_unavailable")
        return 2
    lifecycle, reason = _lifecycle_from_marker(log_dir, pid=args.pid)
    if lifecycle is None:
        print(reason)
        return 1
    ok, reason = lifecycle.verify_instance(Path(args.config))
    print("ok" if ok else reason)
    return 0 if ok else 1


def _cli_stop_request(args: argparse.Namespace) -> int:
    try:
        log_dir = log_dir_for_config(args.config)
    except Exception:
        print("stop refused: config_unavailable")
        return 2
    pid_value: str | None = args.pid
    if args.pidfile:
        try:
            pid_value = Path(args.pidfile).read_text(encoding="utf-8").strip()
        except OSError:
            print("stop refused: pidfile_unreadable")
            return 1
    pid = valid_pid(pid_value)
    if pid is None:
        print("stop refused: invalid_pid")
        return 1
    lifecycle, reason = _lifecycle_from_marker(log_dir, pid=pid)
    if lifecycle is None:
        print(f"stop refused: {reason}")
        return 1
    ok, reason = lifecycle.verify_instance(Path(args.config))
    if not ok:
        print(f"stop refused: {reason}")
        return 1
    lifecycle._event("stop_requested", "stop_script")
    update_marker_state(log_dir, run_id=lifecycle.run_id, pid=pid, state="stopping")
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        print("stop refused: signal_failed")
        return 1
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gemini Bridge lifecycle diagnostics")
    sub = parser.add_subparsers(dest="command", required=True)

    health = sub.add_parser("health-ok")
    health.add_argument("--config", required=True)
    health.add_argument("--pid", type=int, required=True)
    health.set_defaults(func=_cli_health_ok)

    failed = sub.add_parser("start-failed")
    failed.add_argument("--config", required=True)
    failed.add_argument("--pid", type=int, required=True)
    failed.add_argument("--reason", required=True)
    failed.set_defaults(func=_cli_start_failed)

    verify = sub.add_parser("verify-instance")
    verify.add_argument("--config", required=True)
    verify.add_argument("--pid", type=int, required=True)
    verify.set_defaults(func=_cli_verify_instance)

    stop = sub.add_parser("stop-request")
    stop.add_argument("--config", required=True)
    stop.add_argument("--pid", type=int)
    stop.add_argument("--pidfile")
    stop.set_defaults(func=_cli_stop_request)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
