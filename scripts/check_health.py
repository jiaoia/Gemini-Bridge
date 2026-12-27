#!/usr/bin/env python3
"""Check the local bridge /health endpoint, version and process identity."""
from __future__ import annotations

import argparse
import http.client
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
try:
    from gemini_bridge import __version__ as EXPECTED_VERSION
    from gemini_bridge.lifecycle import (
        log_dir_for_config,
        process_identity,
        read_marker,
    )
except Exception as exc:  # pragma: no cover - defensive command-line path
    print(f"health check failed: cannot read expected version: {type(exc).__name__}")
    raise SystemExit(2)


def _health(config_path: Path) -> tuple[dict, str, int]:
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"health check failed: cannot read config: {type(exc).__name__}")
        raise SystemExit(2)
    server = config.get("server") if isinstance(config, dict) else None
    if not isinstance(server, dict):
        print("health check failed: config.server is missing")
        raise SystemExit(2)
    try:
        port = int(server["port"])
    except Exception:
        print("health check failed: config.server.port is invalid")
        raise SystemExit(2)
    host = str(server.get("host") or "127.0.0.1")
    if host in ("0.0.0.0", "::", ""):
        host = "127.0.0.1"

    connection = http.client.HTTPConnection(host, port, timeout=2)
    try:
        connection.request("GET", "/health")
        response = connection.getresponse()
        raw = response.read(1024 * 1024)
    except OSError as exc:
        print(f"health check failed: cannot connect to {host}:{port}: {type(exc).__name__}")
        raise SystemExit(2)
    finally:
        try:
            connection.close()
        except Exception:
            pass

    if response.status != 200:
        print(f"health check failed: HTTP {response.status} from {host}:{port}/health")
        raise SystemExit(2)
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception:
        print(f"health check failed: invalid JSON from {host}:{port}/health")
        raise SystemExit(2)
    if not isinstance(data, dict) or data.get("service") != "gemini-bridge":
        print("health check failed: service mismatch")
        raise SystemExit(3)
    actual = data.get("version")
    if actual != EXPECTED_VERSION:
        print(
            "health check failed: version mismatch: "
            f"expected {EXPECTED_VERSION}, running {actual}"
        )
        raise SystemExit(4)
    if data.get("ok") is not True:
        print("health check failed: service reported ok=false")
        raise SystemExit(5)
    return data, host, port


def main() -> int:
    parser = argparse.ArgumentParser(description="Check local Gemini Bridge health")
    parser.add_argument("config")
    parser.add_argument("--expect-pid", type=int)
    args = parser.parse_args()
    config_path = Path(args.config)
    data, host, port = _health(config_path)
    run_id = data.get("run_id")
    pid = data.get("pid")
    process_start = data.get("process_start")
    if not isinstance(run_id, str) or not run_id:
        print("health check failed: instance run_id missing")
        return 6
    if args.expect_pid is not None:
        if pid != args.expect_pid:
            print(
                "health check failed: instance pid mismatch: "
                f"expected {args.expect_pid}, health reports {pid}"
            )
            return 6
        current_identity = process_identity(args.expect_pid)
        if current_identity is None or current_identity != process_start:
            print("health check failed: instance process identity mismatch")
            return 6
    elif isinstance(pid, int) and not isinstance(pid, bool):
        current_identity = process_identity(pid)
        if current_identity is not None and process_start is not None:
            if current_identity != process_start:
                print("health check failed: instance process identity mismatch")
                return 6
    try:
        log_dir = log_dir_for_config(config_path)
    except Exception:
        log_dir = None
    if log_dir is not None:
        marker, status = read_marker(log_dir)
        if status == "ok" and marker is not None:
            if (
                marker.get("run_id") != run_id
                or marker.get("pid") != pid
                or marker.get("process_start") != process_start
            ):
                print("health check failed: instance marker mismatch")
                return 6
        elif args.expect_pid is not None:
            print("identity warning: instance marker unavailable")
    print(
        f"health ok: {host}:{port} gemini-bridge {EXPECTED_VERSION} "
        f"run_id={run_id} pid={pid}"
    )
    try:
        from gemini_bridge.config import load_config

        loaded = load_config(config_path)
        budget = loaded.roleplay.effective_output_budget_tokens
        print(
            "effective: "
            f"length_mode={loaded.roleplay.length_mode} "
            f"output_budget={budget if budget is not None else 'off'} "
            f"history_cleanup={loaded.roleplay.history_cleanup_mode} "
            f"header_limit_s={loaded.limits.connect_header_timeout_seconds:g}"
        )
    except Exception:
        print("effective: unavailable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
