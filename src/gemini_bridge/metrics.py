"""Sanitized JSON-lines metrics and log rotation."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
import re
from typing import Any

from .config import LoggingConfig


# Only these keys are ever written.  In particular there is no key for URLs,
# request/response text, headers, credentials or raw upstream errors.
_SAFE_KEYS = {
    "event",
    "rid",
    "model",
    "attempt",
    "stream",
    "queue_ms",
    "upstream_status",
    "upstream_http_status",
    "status_source",
    "header_ms",
    "first_body_ms",
    "first_write_ms",
    "max_body_gap_ms",
    "max_network_gap_ms",
    "chars",
    "finish_reason",
    "outcome",
    "error_code",
    "cancel_source",
    "total_ms",
    "attempts",
    "committed",
    "empty",
    "delay_ms",
    "header_ms",
    "classification",
    "shape",
    "run_id",
    "started_at",
    "version",
    "error_origin",
    "sse_error_code",
    "sse_error_status",
    "native_finish",
    "prompt_block",
    "detail_types",
    "last_stage",
    "seen_npc",
    "seen_scene",
    "partial_marker",
    "written_chars",
    "last_write_gap_ms",
    "body_chars",
    "body_count_quality",
    "connection_mode",
    "connect_ms",
    "headers_sent_ms",
    "keepalive_seconds",
    "immersive",
    "header_limit_s",
    "length_mode",
    "input_chars",
    "message_count",
    "cold_start",
    "max_output_tokens",
    "client_max_output_tokens",
    "output_budget_enabled",
    "output_budget_applied",
    "history_cleanup",
    "cleanup_removed_blocks",
    "cleanup_saved_chars",
    "cleanup_result",
    "prompt_skip_reason",
    "prompt_injections",
    "downstream_http_status",
}

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_ERROR_ORIGINS = {"http", "sse", "transport", "local", "client", "unknown"}
_SSE_STATUSES = {
    "OK", "CANCELLED", "UNKNOWN", "INVALID_ARGUMENT", "DEADLINE_EXCEEDED",
    "NOT_FOUND", "ALREADY_EXISTS", "PERMISSION_DENIED", "RESOURCE_EXHAUSTED",
    "FAILED_PRECONDITION", "ABORTED", "OUT_OF_RANGE", "UNIMPLEMENTED",
    "INTERNAL", "UNAVAILABLE", "DATA_LOSS", "UNAUTHENTICATED", "OTHER",
}
_NATIVE_FINISHES = {
    "FINISH_REASON_UNSPECIFIED", "STOP", "MAX_TOKENS", "SAFETY", "RECITATION",
    "LANGUAGE", "OTHER", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII",
    "MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL", "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION",
}
_PROMPT_BLOCKS = {
    "BLOCK_REASON_UNSPECIFIED", "SAFETY", "OTHER", "BLOCKLIST",
    "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY",
}
_DETAIL_TYPES = {
    "ErrorInfo", "RetryInfo", "QuotaFailure", "BadRequest",
    "PreconditionFailure", "RequestInfo", "ResourceInfo", "Help",
    "LocalizedMessage", "DebugInfo",
}
_STAGES = {
    "NO_TEXT", "BODY", "NPC_HEADER", "NPC_BODY",
    "SCENE_HEADER", "SCENE_BODY", "UNKNOWN",
}


def _safe_extra(key: str, value: Any) -> Any:
    """Validate the new alpha.7 diagnostic values at the logging boundary."""

    if key == "run_id":
        return value if isinstance(value, str) and _RUN_ID_RE.fullmatch(value) else None
    if key == "version":
        return value if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9._-]{1,32}", value) else None
    if key == "started_at":
        if not isinstance(value, str):
            return None
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None
        return value if parsed.tzinfo is not None else None
    if key == "error_origin":
        if value is None:
            return None
        return value if isinstance(value, str) and value in _ERROR_ORIGINS else "unknown"
    if key == "sse_error_code":
        if (
            isinstance(value, int)
            and not isinstance(value, bool)
            and 400 <= value <= 599
        ):
            return value
        return None
    if key == "sse_error_status":
        if value is None:
            return None
        return value if isinstance(value, str) and value in _SSE_STATUSES else "OTHER"
    if key == "native_finish":
        if value is None:
            return None
        return value if isinstance(value, str) and value in _NATIVE_FINISHES else "OTHER"
    if key == "prompt_block":
        if value is None:
            return None
        return value if isinstance(value, str) and value in _PROMPT_BLOCKS else "OTHER"
    if key == "detail_types":
        if not isinstance(value, (list, tuple)):
            return None
        result: list[str] = []
        for item in value:
            if isinstance(item, str) and item in _DETAIL_TYPES and item not in result:
                result.append(item)
            if len(result) == 4:
                break
        return result or None
    if key == "last_stage":
        return value if isinstance(value, str) and value in _STAGES else "UNKNOWN"
    if key in {"seen_npc", "seen_scene", "partial_marker"}:
        return value if isinstance(value, bool) else False
    if key == "written_chars":
        return (
            value
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0
            else 0
        )
    if key == "last_write_gap_ms":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value) if value >= 0 else None
    if key == "body_chars":
        return (
            value
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0
            else 0
        )
    if key == "body_count_quality":
        return value if value in {"exact", "estimated", "unknown"} else "unknown"
    if key == "connection_mode":
        return value if value in {"new", "reused", "unknown"} else "unknown"
    if key in {"connect_ms", "headers_sent_ms"}:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value) if value >= 0 else None
    if key == "keepalive_seconds":
        if (
            isinstance(value, int)
            and not isinstance(value, bool)
            and value > 0
        ):
            return value
        return None
    if key == "immersive":
        return value if isinstance(value, bool) else False
    if key == "header_limit_s":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value) if value > 0 else None
    if key == "length_mode":
        return value if value in {"off", "legacy", "beats_v1", "user_tail_v1"} else "unknown"
    if key in {"input_chars", "message_count"}:
        if value is None:
            return None
        return (
            value
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0
            else None
        )
    if key == "cold_start":
        return value if isinstance(value, bool) else False
    if key == "max_output_tokens":
        if value is None:
            return None
        return (
            value
            if isinstance(value, int)
            and not isinstance(value, bool)
            and value > 0
            else None
        )
    if key == "client_max_output_tokens":
        if value is None:
            return None
        return (
            value
            if isinstance(value, int)
            and not isinstance(value, bool)
            and value > 0
            else None
        )
    if key in {"output_budget_enabled", "output_budget_applied"}:
        return value if isinstance(value, bool) else False
    if key == "history_cleanup":
        return value if value in {"off", "dedupe_v1"} else "unknown"
    if key in {"cleanup_removed_blocks", "cleanup_saved_chars"}:
        return (
            value
            if isinstance(value, int)
            and not isinstance(value, bool)
            and value >= 0
            else 0
        )
    if key == "cleanup_result":
        return value if value in {"off", "no_match", "cleaned", "aborted"} else "unknown"
    if key == "prompt_skip_reason":
        if value is None:
            return None
        return value if value in {"last_assistant", "already_present"} else None
    if key == "prompt_injections":
        if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 1:
            return value
        return None
    if key == "downstream_http_status":
        if value is None:
            return None
        return (
            value
            if isinstance(value, int)
            and not isinstance(value, bool)
            and 100 <= value <= 599
            else None
        )
    return value


class Metrics:
    def __init__(self, config: LoggingConfig) -> None:
        self._path = Path(config.file)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger(f"gemini_bridge.metrics.{id(self)}")
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        self._handler = RotatingFileHandler(
            self._path,
            maxBytes=config.max_bytes,
            backupCount=config.backup_count,
            encoding="utf-8",
        )
        self._handler.setFormatter(logging.Formatter("%(message)s"))
        self._logger.addHandler(self._handler)

    def _write(self, record: dict[str, Any]) -> None:
        safe = {
            key: _safe_extra(key, record[key])
            for key in _SAFE_KEYS
            if key in record
        }
        line = json.dumps(safe, ensure_ascii=False, separators=(",", ":"))
        self._logger.info(line)

    def attempt(self, **record: Any) -> None:
        record = dict(record)
        record["event"] = "attempt"
        self._write(record)

    def request(self, **record: Any) -> None:
        record = dict(record)
        record["event"] = "request"
        self._write(record)

    def request_shape(self, **record: Any) -> None:
        record = dict(record)
        record["event"] = "request_shape"
        self._write(record)

    def close(self) -> None:
        self._handler.flush()
        self._logger.removeHandler(self._handler)
        self._handler.close()
