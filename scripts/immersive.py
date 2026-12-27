#!/usr/bin/env python3
"""Toggle only roleplay.immersive in a Gemini Bridge config file."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import stat
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gemini_bridge.config import ConfigError, load_config  # noqa: E402


def read_config(path: Path) -> dict:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"config cannot be read: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError("config is not valid JSON") from exc
    if not isinstance(raw, dict):
        raise ConfigError("config must be an object")
    return raw


def current_immersion(raw: dict) -> bool:
    roleplay = raw.get("roleplay")
    if roleplay is None:
        return False
    if not isinstance(roleplay, dict):
        raise ConfigError("roleplay must be an object")
    value = roleplay.get("immersive", False)
    if not isinstance(value, bool):
        raise ConfigError("roleplay.immersive must be a boolean")
    return value


def write_atomic(path: Path, raw: dict) -> None:
    original = path.stat()
    temp_name = None
    try:
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(raw, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp_name, stat.S_IMODE(original.st_mode))
        try:
            os.chown(temp_name, original.st_uid, original.st_gid)
        except PermissionError:
            pass
        # Validate the actual resulting configuration before replacing it.
        load_config(temp_name)
        os.replace(temp_name, path)
        temp_name = None
    finally:
        if temp_name is not None:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Toggle only roleplay.immersive for Gemini Bridge"
    )
    parser.add_argument("action", choices=("on", "off", "status"))
    parser.add_argument(
        "config",
        nargs="?",
        default=str(ROOT / "config.local.json"),
        help="config file path (default: project config.local.json)",
    )
    args = parser.parse_args(argv)
    path = Path(args.config).expanduser()
    try:
        raw = read_config(path)
        status = current_immersion(raw)
        loaded = load_config(path) if args.action == "status" else None
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    if args.action == "status":
        print("roleplay.immersive=on" if status else "roleplay.immersive=off")
        assert loaded is not None
        budget = loaded.roleplay.effective_output_budget_tokens
        print(f"roleplay.length_mode={loaded.roleplay.length_mode}")
        print(f"roleplay.output_budget={budget if budget is not None else 'off'}")
        print(f"roleplay.history_cleanup={loaded.roleplay.history_cleanup_mode}")
        print(
            "limits.connect_header_timeout_seconds="
            f"{loaded.limits.connect_header_timeout_seconds:g}"
        )
        return 0

    wanted = args.action == "on"
    if status == wanted:
        print("roleplay.immersive=" + ("on" if status else "off") + " (unchanged)")
        return 0
    roleplay = raw.get("roleplay")
    if roleplay is None:
        roleplay = {}
        raw["roleplay"] = roleplay
    if not isinstance(roleplay, dict):
        print("config error: roleplay must be an object", file=sys.stderr)
        return 2
    roleplay["immersive"] = wanted
    try:
        write_atomic(path, raw)
    except (ConfigError, OSError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    print("roleplay.immersive=" + ("on" if wanted else "off"))
    print(
        "restart required: wait until the bridge is idle (active_generations=0), "
        "then run scripts/stop.sh followed by scripts/start.sh; "
        "do not interrupt in-flight requests."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
