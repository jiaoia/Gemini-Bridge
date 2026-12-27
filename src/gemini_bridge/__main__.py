"""Command-line entry point for Gemini Bridge 1.0."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import secrets
import sys

from aiohttp import web

from .app import BridgeService, VERSION
from .config import ConfigError, load_config
from .lifecycle import Lifecycle, LifecycleError, emit_event


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gemini Bridge 1.0")
    parser.add_argument(
        "--config",
        default="config.local.json",
        help="path to the explicit JSON configuration file",
    )
    args = parser.parse_args(argv)
    run_id = secrets.token_hex(8)
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        fallback_logs = Path(args.config).resolve().parent / "logs"
        base = {
            "log_dir": fallback_logs,
            "run_id": run_id,
            "version": VERSION,
            "pid": os.getpid(),
        }
        emit_event(event="start_begin", source="main", state="starting", **base)
        emit_event(event="start_failed", source="main", reason="config_error", **base)
        emit_event(
            event="process_exit",
            source="main",
            outcome="startup_failure",
            exit_code=2,
            **base,
        )
        return 2

    lifecycle = Lifecycle(
        Path(config.logging.file).parent,
        run_id=run_id,
        version=VERSION,
    )
    try:
        lifecycle.start()
    except LifecycleError as exc:
        print(f"gemini-bridge start refused: {exc}", file=sys.stderr)
        return 1

    service = BridgeService(config, run_id=run_id)
    service.app.on_shutdown.append(lifecycle.on_shutdown)
    try:
        web.run_app(
            service.app,
            host=config.server.host,
            port=config.server.port,
            access_log=None,
            print=None,
            handler_cancellation=True,
        )
    except BaseException as exc:
        reason = "bind_failed" if isinstance(exc, OSError) else "startup_exception"
        lifecycle.start_failed(reason)
        lifecycle.process_exit("exception", 1)
        raise
    else:
        lifecycle.process_exit("normal", 0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
