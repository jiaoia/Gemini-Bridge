"""Explicit configuration for Gemini Bridge 1.0.

The bridge reads one JSON file named by --config.  It deliberately does not
consult environment variables for the service, upstream URL, proxy, token or
credentials.  All network routes therefore come from this file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse

_MODEL_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class ConfigError(ValueError):
    """Raised when the bridge configuration is missing or malformed."""


@dataclass(frozen=True)
class ServerConfig:
    host: str
    port: int
    access_token_file: Path
    access_token: str = field(repr=False)
    max_request_bytes: int


@dataclass(frozen=True)
class UpstreamConfig:
    base_url: str
    api_version: str
    api_key_file: Path
    api_key: str = field(repr=False)
    proxy_url: str | None
    models: tuple[str, ...]


@dataclass(frozen=True)
class Limits:
    max_concurrent_generation: int
    max_queued: int
    queue_wait_seconds: float
    connect_header_timeout_seconds: float
    first_body_budget_seconds: float
    body_idle_timeout_seconds: float
    request_total_timeout_seconds: float
    auto_retry_503: int
    retry_backoff_min_seconds: float
    retry_backoff_max_seconds: float
    heartbeat_interval_seconds: float
    retry_transient: int = 0


@dataclass(frozen=True)
class LoggingConfig:
    file: Path
    max_bytes: int
    backup_count: int


@dataclass(frozen=True)
class PerformanceConfig:
    keepalive_seconds: int | None = None


@dataclass(frozen=True)
class RoleplayConfig:
    immersive: bool = False
    length_strategy: str | None = None
    output_budget_tokens: int | None = None
    history_cleanup: str | None = None

    @property
    def length_mode(self) -> str:
        """Effective prompt mode; omitted strategy remains Alpha.8 legacy."""

        if not self.immersive:
            return "off"
        return self.length_strategy or "legacy"

    @property
    def effective_output_budget_tokens(self) -> int | None:
        """Return the configured budget only when user_tail_v1 is active."""

        if self.immersive and self.length_mode == "user_tail_v1":
            return self.output_budget_tokens
        return None

    @property
    def output_budget_enabled(self) -> bool:
        return self.effective_output_budget_tokens is not None

    @property
    def history_cleanup_mode(self) -> str:
        if self.immersive and self.length_mode == "user_tail_v1":
            return self.history_cleanup or "off"
        return "off"


@dataclass(frozen=True)
class BridgeConfig:
    server: ServerConfig
    upstream: UpstreamConfig
    limits: Limits
    logging: LoggingConfig
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    roleplay: RoleplayConfig = field(default_factory=RoleplayConfig)


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{name} must be an object")
    return value


def _tokens(obj: dict[str, Any], allowed: set[str], name: str) -> None:
    extra = sorted(set(obj) - allowed)
    if extra:
        raise ConfigError(f"{name} has unknown field(s): {', '.join(extra)}")


def _string(value: Any, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value):
        raise ConfigError(f"{name} must be a non-empty string")
    return value


def _positive_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a number")
    number = float(value)
    if number <= 0:
        raise ConfigError(f"{name} must be > 0")
    return number


def _nonnegative_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a number")
    number = float(value)
    if number < 0:
        raise ConfigError(f"{name} must be >= 0")
    return number


def _integer(value: Any, name: str, *, minimum: int = 0, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        raise ConfigError(f"{name} is outside the allowed range")
    return value


def _resolve_path(value: Any, name: str, base: Path) -> Path:
    path = Path(_string(value, name)).expanduser()
    if not path.is_absolute():
        path = base / path
    return path


def _read_secret(path: Path, name: str) -> str:
    try:
        value = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ConfigError(f"{name} cannot be read: {path}") from exc
    if not value:
        raise ConfigError(f"{name} is empty: {path}")
    if "\x00" in value or "\r" in value or "\n" in value:
        raise ConfigError(f"{name} must contain exactly one line: {path}")
    return value


def _validate_url(value: Any, name: str, *, allow_none: bool = False) -> str | None:
    if value is None and allow_none:
        return None
    text = _string(value, name)
    parsed = urlparse(text)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ConfigError(f"{name} must be an http(s) URL with a host")
    if parsed.query or parsed.fragment:
        raise ConfigError(f"{name} must not contain a query or fragment")
    return text.rstrip("/")


def load_config(path: str | Path) -> BridgeConfig:
    config_path = Path(path).expanduser()
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"config cannot be read: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"config is not valid JSON: {config_path}") from exc

    root = _mapping(raw, "config")
    _tokens(
        root,
        {"server", "upstream", "limits", "logging", "performance", "roleplay"},
        "config",
    )
    base = config_path.parent

    server_raw = _mapping(root.get("server"), "server")
    _tokens(
        server_raw,
        {"host", "port", "access_token_file", "max_request_bytes"},
        "server",
    )
    host = _string(server_raw.get("host"), "server.host")
    port = _integer(server_raw.get("port"), "server.port", minimum=1, maximum=65535)
    token_file = _resolve_path(
        server_raw.get("access_token_file"), "server.access_token_file", base
    )
    token = _read_secret(token_file, "server.access_token_file")
    max_request_bytes = _integer(
        server_raw.get("max_request_bytes", 16 * 1024 * 1024),
        "server.max_request_bytes",
        minimum=1024,
        maximum=64 * 1024 * 1024,
    )

    upstream_raw = _mapping(root.get("upstream"), "upstream")
    _tokens(
        upstream_raw,
        {"base_url", "api_version", "api_key_file", "proxy_url", "models"},
        "upstream",
    )
    base_url = _validate_url(upstream_raw.get("base_url"), "upstream.base_url")
    assert base_url is not None
    api_version = _string(upstream_raw.get("api_version", "v1beta"), "upstream.api_version")
    if not _VERSION_RE.fullmatch(api_version):
        raise ConfigError("upstream.api_version contains unsupported characters")
    api_key_file = _resolve_path(
        upstream_raw.get("api_key_file"), "upstream.api_key_file", base
    )
    api_key = _read_secret(api_key_file, "upstream.api_key_file")
    proxy_url = _validate_url(
        upstream_raw.get("proxy_url"), "upstream.proxy_url", allow_none=True
    )
    models_raw = upstream_raw.get("models")
    if not isinstance(models_raw, list) or not models_raw:
        raise ConfigError("upstream.models must be a non-empty array")
    models: list[str] = []
    for index, model in enumerate(models_raw):
        model = _string(model, f"upstream.models[{index}]")
        if not _MODEL_RE.fullmatch(model):
            raise ConfigError(f"upstream.models[{index}] contains unsupported characters")
        if model in models:
            raise ConfigError(f"upstream.models[{index}] is duplicated")
        models.append(model)

    limits_raw = _mapping(root.get("limits"), "limits")
    _tokens(
        limits_raw,
        {
            "max_concurrent_generation",
            "max_queued",
            "queue_wait_seconds",
            "connect_header_timeout_seconds",
            "first_body_budget_seconds",
            "body_idle_timeout_seconds",
            "request_total_timeout_seconds",
            "auto_retry_503",
            "retry_transient",
            "retry_backoff_min_seconds",
            "retry_backoff_max_seconds",
            "heartbeat_interval_seconds",
        },
        "limits",
    )
    max_concurrent = _integer(
        limits_raw.get("max_concurrent_generation"), "limits.max_concurrent_generation", minimum=1
    )
    max_queued = _integer(limits_raw.get("max_queued"), "limits.max_queued", minimum=0)
    queue_wait = _positive_number(limits_raw.get("queue_wait_seconds"), "limits.queue_wait_seconds")
    header_timeout = _positive_number(
        limits_raw.get("connect_header_timeout_seconds"),
        "limits.connect_header_timeout_seconds",
    )
    first_body = _positive_number(
        limits_raw.get("first_body_budget_seconds"), "limits.first_body_budget_seconds"
    )
    body_idle = _positive_number(
        limits_raw.get("body_idle_timeout_seconds"), "limits.body_idle_timeout_seconds"
    )
    total_timeout = _positive_number(
        limits_raw.get("request_total_timeout_seconds"),
        "limits.request_total_timeout_seconds",
    )
    auto_retry = _integer(
        limits_raw.get("auto_retry_503"), "limits.auto_retry_503", minimum=0, maximum=1
    )
    backoff_min = _nonnegative_number(
        limits_raw.get("retry_backoff_min_seconds"), "limits.retry_backoff_min_seconds"
    )
    backoff_max = _nonnegative_number(
        limits_raw.get("retry_backoff_max_seconds"), "limits.retry_backoff_max_seconds"
    )
    if backoff_max < backoff_min:
        raise ConfigError("limits.retry_backoff_max_seconds must be >= minimum")
    heartbeat = _positive_number(
        limits_raw.get("heartbeat_interval_seconds"), "limits.heartbeat_interval_seconds"
    )

    performance_raw = root.get("performance")
    if performance_raw is None:
        keepalive_seconds: int | None = None
    else:
        performance_raw = _mapping(performance_raw, "performance")
        _tokens(performance_raw, {"keepalive_seconds"}, "performance")
        raw_keepalive = performance_raw.get("keepalive_seconds")
        if raw_keepalive is None:
            keepalive_seconds = None
        else:
            if isinstance(raw_keepalive, bool) or not isinstance(raw_keepalive, int):
                raise ConfigError("performance.keepalive_seconds must be a positive integer")
            if raw_keepalive <= 0:
                raise ConfigError("performance.keepalive_seconds must be > 0")
            keepalive_seconds = raw_keepalive

    roleplay_raw = root.get("roleplay")
    if roleplay_raw is None:
        immersive = False
        length_strategy: str | None = None
        output_budget_tokens: int | None = None
        history_cleanup: str | None = None
    else:
        roleplay_raw = _mapping(roleplay_raw, "roleplay")
        _tokens(
            roleplay_raw,
            {
                "immersive",
                "length_strategy",
                "output_budget_tokens",
                "history_cleanup",
            },
            "roleplay",
        )
        raw_immersive = roleplay_raw.get("immersive", False)
        if not isinstance(raw_immersive, bool):
            raise ConfigError("roleplay.immersive must be a boolean")
        immersive = raw_immersive
        if "length_strategy" in roleplay_raw:
            raw_strategy = roleplay_raw["length_strategy"]
            if (
                not isinstance(raw_strategy, str)
                or raw_strategy not in {"legacy", "beats_v1", "user_tail_v1"}
            ):
                raise ConfigError(
                    "roleplay.length_strategy must be 'legacy', 'beats_v1' or 'user_tail_v1'"
                )
            length_strategy = raw_strategy
        else:
            length_strategy = None
        if "output_budget_tokens" in roleplay_raw:
            raw_budget = roleplay_raw["output_budget_tokens"]
            if raw_budget is None:
                output_budget_tokens = None
            elif isinstance(raw_budget, bool) or not isinstance(raw_budget, int):
                raise ConfigError(
                    "roleplay.output_budget_tokens must be null or the integer 8000"
                )
            elif raw_budget != 8000:
                raise ConfigError(
                    "roleplay.output_budget_tokens must be null or the integer 8000"
                )
            else:
                output_budget_tokens = 8000
        else:
            output_budget_tokens = None
        if "history_cleanup" in roleplay_raw:
            raw_cleanup = roleplay_raw["history_cleanup"]
            if not isinstance(raw_cleanup, str) or raw_cleanup not in {
                "off",
                "dedupe_v1",
            }:
                raise ConfigError(
                    "roleplay.history_cleanup must be 'off' or 'dedupe_v1'"
                )
            history_cleanup = raw_cleanup
        else:
            history_cleanup = None

    logging_raw = _mapping(root.get("logging"), "logging")
    _tokens(logging_raw, {"file", "max_bytes", "backup_count"}, "logging")
    log_file = _resolve_path(logging_raw.get("file"), "logging.file", base)
    max_bytes = _integer(
        logging_raw.get("max_bytes"), "logging.max_bytes", minimum=1024
    )
    backup_count = _integer(
        logging_raw.get("backup_count"), "logging.backup_count", minimum=0
    )

    return BridgeConfig(
        server=ServerConfig(
            host=host,
            port=port,
            access_token_file=token_file,
            access_token=token,
            max_request_bytes=max_request_bytes,
        ),
        upstream=UpstreamConfig(
            base_url=base_url,
            api_version=api_version,
            api_key_file=api_key_file,
            api_key=api_key,
            proxy_url=proxy_url,
            models=tuple(models),
        ),
        limits=Limits(
            max_concurrent_generation=max_concurrent,
            max_queued=max_queued,
            queue_wait_seconds=queue_wait,
            connect_header_timeout_seconds=header_timeout,
            first_body_budget_seconds=first_body,
            body_idle_timeout_seconds=body_idle,
            request_total_timeout_seconds=total_timeout,
            auto_retry_503=auto_retry,
            retry_transient=_integer(
                limits_raw.get("retry_transient", 0), "limits.retry_transient",
                minimum=0, maximum=1,
            ),
            retry_backoff_min_seconds=backoff_min,
            retry_backoff_max_seconds=backoff_max,
            heartbeat_interval_seconds=heartbeat,
        ),
        logging=LoggingConfig(
            file=log_file,
            max_bytes=max_bytes,
            backup_count=backup_count,
        ),
        performance=PerformanceConfig(keepalive_seconds=keepalive_seconds),
        roleplay=RoleplayConfig(
            immersive=immersive,
            length_strategy=length_strategy,
            output_budget_tokens=output_budget_tokens,
            history_cleanup=history_cleanup,
        ),
    )
