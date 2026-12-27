"""OpenAI Chat Completions <-> Gemini native mapping.

This module only translates the wire formats.  It does not log request text,
invent content, retry, or make network calls.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from .config import UpstreamConfig
from .history_cleanup import cleanup_history
from .roleplay import BEATS_V1_PROMPT, IMMERSIVE_PROMPT, USER_TAIL_V1_PROMPT


_ALLOWED_TOP = {
    "model",
    "messages",
    "stream",
    "temperature",
    "max_tokens",
    "max_completion_tokens",
    "top_p",
    "top_k",
    "presence_penalty",
    "frequency_penalty",
    "stop",
    "seed",
    "store",
    "stream_options",
    "tools",
    "tool_choice",
}
_ALLOWED_MESSAGE_FIELDS = {"role", "content"}
_ALLOWED_ROLES = {"system", "user", "assistant"}
_CONTINUATION_PROMPT = "请继续。"
_EXAMPLE_SYSTEM_LABELS = {
    "example_user": "[示例输入]",
    "example_assistant": "[示例回复]",
}


class RequestValidationError(ValueError):
    """A client request that the bridge deliberately does not convert."""

    def __init__(self, code: str, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


@dataclass(frozen=True)
class PreparedRequest:
    model: str
    payload: dict[str, Any]
    message_count: int
    system_message_count: int
    input_chars: int = 0
    length_mode: str = "off"
    prompt_injections: int = 0
    max_output_tokens: int | None = None
    client_max_output_tokens: int | None = None
    output_budget_enabled: bool = False
    output_budget_applied: bool = False
    history_cleanup: str = "off"
    cleanup_removed_blocks: int = 0
    cleanup_saved_chars: int = 0
    cleanup_result: str = "off"
    prompt_skip_reason: str | None = None


def describe_request_shape(body: Any) -> dict[str, Any]:
    """Return field names and roles only; never message content or values."""

    if not isinstance(body, dict):
        return {"top_level_type": type(body).__name__}
    messages = body.get("messages")
    result: dict[str, Any] = {
        "top_level_fields": sorted(str(key) for key in body.keys()),
        "tools_present": "tools" in body,
        "tool_choice_present": "tool_choice" in body,
    }
    if not isinstance(messages, list):
        result["message_count"] = None
        return result
    result["message_count"] = len(messages)
    shape_messages: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []
    roles: list[str | None] = []
    system_indices: list[int] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            shape_messages.append({"index": index, "role": None, "fields": []})
            roles.append(None)
            continue
        fields = sorted(str(key) for key in message.keys())
        role = message.get("role")
        role_value = (
            role if isinstance(role, str) and role in _ALLOWED_ROLES else None
        )
        label, name_error = _message_name_label(message, role_value)
        shape_messages.append(
            {"index": index, "role": role_value, "fields": fields}
        )
        roles.append(role_value)
        if role_value == "system":
            system_indices.append(index)
        allowed_fields = set(_ALLOWED_MESSAGE_FIELDS)
        if label is not None:
            allowed_fields.add("name")
        extra = sorted(set(message) - allowed_fields)
        if name_error is not None and "name" in message and "name" not in extra:
            extra.append("name")
            extra.sort()
        if extra:
            unsupported.append({"index": index, "fields": extra})
    result["messages"] = shape_messages
    result["role_sequence"] = roles
    result["system_indices"] = system_indices
    result["unsupported_message_fields"] = unsupported
    return result


def _message_name_label(
    message: Mapping[str, Any], role: Any
) -> tuple[str | None, str | None]:
    """Validate an optional message name and return its fixed example label.

    A missing name is distinct from an explicit null.  Only system messages
    carrying one of the two exact example markers are allowed to have a name.
    This helper is shared by request validation and diagnostic shape logging.
    """

    if "name" not in message:
        return None, None
    name = message["name"]
    if not isinstance(name, str):
        return None, "invalid_message_name"
    if role != "system":
        return None, None
    label = _EXAMPLE_SYSTEM_LABELS.get(name)
    if label is None:
        return None, "unsupported_message_name"
    return label, None


@dataclass(frozen=True)
class AdapterEvent:
    """A classified event from one Gemini SSE data object.

    kinds: text, finish, error, noop.  finish_reason is the downstream value
    (never a fabricated normal stop for a stream that had no terminal event).
    """

    kind: str
    text: str = ""
    finish_reason: str | None = None
    error_code: str | None = None
    error_status: int | None = None
    retryable_503: bool = False
    error_origin: str | None = None
    sse_error_code: int | None = None
    sse_error_status: str | None = None
    native_finish: str | None = None
    prompt_block: str | None = None
    detail_types: tuple[str, ...] | None = None


def stream_url(upstream: UpstreamConfig, model: str) -> str:
    """Return the native streaming endpoint for a configured model."""

    return (
        f"{upstream.base_url}/{upstream.api_version}/models/"
        f"{model}:streamGenerateContent?alt=sse"
    )


def _is_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _number_named(value: Any, name: str, low: float, high: float) -> float:
    if not _is_number(value) or float(value) < low or float(value) > high:
        raise RequestValidationError(
            "invalid_sampling_parameter",
            f"{name} must be a number between {low} and {high}",
        )
    return float(value)


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RequestValidationError("invalid_sampling_parameter", f"{name} must be >= 1")
    return value


def _stop_sequences(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list) and all(isinstance(item, str) for item in value):
        items = list(value)
    else:
        raise RequestValidationError(
            "invalid_sampling_parameter", "stop must be a string or an array of strings"
        )
    if not items:
        return None
    if any(not item for item in items):
        raise RequestValidationError(
            "invalid_sampling_parameter", "stop sequences must be non-empty"
        )
    # Gemini stopSequences accepts at most five entries; do not silently trim.
    if len(items) > 5:
        raise RequestValidationError(
            "unsupported_stop_count", "stop has more than five sequences"
        )
    return items


@dataclass
class _ValidatedMessage:
    role: str
    content: str
    label: str | None = None


def _content_text(content: Any, index: int) -> str:
    if isinstance(content, str):
        if not content:
            raise RequestValidationError(
                "invalid_message_content",
                f"messages[{index}].content must be a non-empty string",
            )
        return content
    if isinstance(content, list):
        texts: list[str] = []
        for part_index, part in enumerate(content):
            if not isinstance(part, dict) or set(part) - {"type", "text"}:
                raise RequestValidationError(
                    "unsupported_content_part",
                    f"messages[{index}].content[{part_index}] is not a text part",
                )
            if part.get("type") != "text" or not isinstance(part.get("text"), str):
                raise RequestValidationError(
                    "unsupported_content_part",
                    f"messages[{index}].content[{part_index}] is not a text part",
                )
            if part["text"]:
                texts.append(part["text"])
        if texts:
            return "\n\n".join(texts)
    raise RequestValidationError(
        "invalid_message_content",
        f"messages[{index}].content must be a non-empty string or text parts array",
    )


def _validate_raw_messages(messages: Any) -> list[_ValidatedMessage]:
    if not isinstance(messages, list) or not messages:
        raise RequestValidationError("invalid_messages", "messages must be a non-empty array")

    records: list[_ValidatedMessage] = []
    seen_non_system = False

    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise RequestValidationError(
                "invalid_message", f"messages[{index}] must be an object"
            )
        role = message.get("role")
        if not isinstance(role, str) or role not in _ALLOWED_ROLES:
            raise RequestValidationError(
                "unsupported_role", f"messages[{index}] has an unsupported role"
            )
        label, name_error = _message_name_label(message, role)
        if name_error is not None:
            if name_error == "invalid_message_name":
                raise RequestValidationError(
                    name_error, f"messages[{index}].name must be a string"
                )
            raise RequestValidationError(
                name_error, f"messages[{index}].name is not supported"
            )
        allowed_fields = set(_ALLOWED_MESSAGE_FIELDS)
        if label is not None:
            allowed_fields.add("name")
        extra = sorted(set(message) - allowed_fields)
        if extra:
            raise RequestValidationError(
                "unsupported_message_field",
                f"messages[{index}] has unsupported field(s): {', '.join(extra)}",
            )
        content = message.get("content")
        content = _content_text(content, index)

        if role == "system":
            records.append(_ValidatedMessage(role=role, content=content, label=label))
            continue

        seen_non_system = True
        records.append(_ValidatedMessage(role=role, content=content))

    if not seen_non_system:
        raise RequestValidationError(
            "no_conversation", "messages must contain at least one user or assistant message"
        )
    return records


def _merge_messages(
    records: Sequence[_ValidatedMessage],
) -> tuple[list[dict[str, Any]], int, list[str]]:
    leading_system: list[str] = []
    turns: list[dict[str, Any]] = []
    system_count = 0
    for record in records:
        if record.role == "system":
            label = record.label
            leading_system.append(
                f"{label}\n{record.content}" if label is not None else record.content
            )
            system_count += 1
            continue
        gemini_role = "model" if record.role == "assistant" else "user"
        if turns and turns[-1]["role"] == gemini_role:
            turns[-1]["parts"][0]["text"] += "\n\n" + record.content
        else:
            turns.append({"role": gemini_role, "parts": [{"text": record.content}]})
    if not turns:
        raise RequestValidationError(
            "no_conversation", "messages must contain at least one user or assistant message"
        )
    # Gemini rejects conversations that end with a model turn; OpenAI-compatible
    # clients sometimes send an assistant prefill/continuation message.
    if turns[-1]["role"] == "model":
        turns.append(
            {"role": "user", "parts": [{"text": _CONTINUATION_PROMPT}]}
        )
    return turns, system_count, leading_system


def _validate_messages(
    messages: Any,
) -> tuple[list[dict[str, Any]], int, list[str]]:
    return _merge_messages(_validate_raw_messages(messages))


def _generation_config(
    body: Mapping[str, Any], *, has_system: bool
) -> dict[str, Any]:
    del has_system
    generation: dict[str, Any] = {}

    def set_number(openai_name: str, gemini_name: str, low: float, high: float) -> None:
        if openai_name in body and body[openai_name] is not None:
            generation[gemini_name] = _number_named(
                body[openai_name], openai_name, low, high
            )

    set_number("temperature", "temperature", 0.0, 2.0)
    set_number("top_p", "topP", 0.0, 1.0)
    set_number("presence_penalty", "presencePenalty", -2.0, 2.0)
    set_number("frequency_penalty", "frequencyPenalty", -2.0, 2.0)

    if body.get("top_k") is not None:
        generation["topK"] = _positive_int(body["top_k"], "top_k")

    max_tokens = body.get("max_tokens")
    max_completion_tokens = body.get("max_completion_tokens")
    if max_tokens is not None and max_completion_tokens is not None:
        raise RequestValidationError(
            "conflicting_token_limits",
            "max_tokens and max_completion_tokens cannot both be present",
        )
    token_limit = max_completion_tokens if max_completion_tokens is not None else max_tokens
    if token_limit is not None:
        generation["maxOutputTokens"] = _positive_int(token_limit, "max_tokens")

    stops = _stop_sequences(body.get("stop"))
    if stops is not None:
        generation["stopSequences"] = stops

    if body.get("seed") is not None:
        seed = body["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise RequestValidationError(
                "invalid_sampling_parameter", "seed must be an integer"
            )
        generation["seed"] = seed

    return generation


def build_gemini_request(
    body: Mapping[str, Any],
    allowed_models: Sequence[str],
    *,
    immersive: bool = False,
    length_strategy: str | None = "legacy",
    output_budget_tokens: int | None = None,
    history_cleanup: str | None = None,
) -> PreparedRequest:
    if not isinstance(body, dict):
        raise RequestValidationError("invalid_request", "request body must be an object")

    extra = sorted(set(body) - _ALLOWED_TOP)
    if extra:
        raise RequestValidationError(
            "unsupported_field", f"unsupported request field(s): {', '.join(extra)}"
        )

    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise RequestValidationError("missing_model", "model must be a non-empty string")
    if model not in allowed_models:
        raise RequestValidationError("unsupported_model", "model is not configured")

    # This first version implements the streaming text path only.  Do not
    # silently turn a non-stream request into a stream.
    if body.get("stream") is not True:
        raise RequestValidationError(
            "unsupported_stream",
            "only stream=true is supported by Gemini Bridge 1.0",
        )

    messages = body.get("messages")
    records = _validate_raw_messages(messages)
    input_chars = sum(len(record.content) for record in records)
    if not immersive:
        length_mode = "off"
    elif length_strategy in {None, "legacy"}:
        length_mode = "legacy"
    elif length_strategy == "beats_v1":
        length_mode = "beats_v1"
    elif length_strategy == "user_tail_v1":
        length_mode = "user_tail_v1"
    else:
        raise RequestValidationError(
            "invalid_length_strategy",
            "length_strategy must be 'legacy', 'beats_v1' or 'user_tail_v1'",
        )

    if output_budget_tokens is not None:
        if (
            isinstance(output_budget_tokens, bool)
            or not isinstance(output_budget_tokens, int)
            or output_budget_tokens != 8000
        ):
            raise RequestValidationError(
                "invalid_output_budget_tokens",
                "output_budget_tokens must be the integer 8000 or null",
            )
    if history_cleanup not in {None, "off", "dedupe_v1"}:
        raise RequestValidationError(
            "invalid_history_cleanup",
            "history_cleanup must be 'off' or 'dedupe_v1'",
        )

    cleanup_mode = "off"
    if (
        immersive
        and length_mode == "user_tail_v1"
        and history_cleanup == "dedupe_v1"
    ):
        cleanup_mode = "dedupe_v1"
    cleanup_removed_blocks = 0
    cleanup_saved_chars = 0
    cleanup_result = "off"
    if cleanup_mode == "dedupe_v1":
        try:
            outcome = cleanup_history(
                [(record.role, record.content) for record in records], cleanup_mode
            )
        except Exception:
            cleanup_result = "aborted"
        else:
            if outcome.result == "aborted":
                cleanup_result = "aborted"
            else:
                for record, content in zip(records, outcome.contents):
                    record.content = content
                cleanup_removed_blocks = outcome.removed_blocks
                cleanup_saved_chars = outcome.saved_chars
                cleanup_result = outcome.result

    prompt_injections = 0
    prompt_skip_reason: str | None = None
    if length_mode == "user_tail_v1":
        last_dialogue = next(
            (record for record in reversed(records) if record.role != "system"),
            None,
        )
        if last_dialogue is not None and last_dialogue.role == "user":
            last_user = last_dialogue
            if last_user.content.endswith(USER_TAIL_V1_PROMPT):
                prompt_skip_reason = "already_present"
            else:
                last_user.content += "\n\n" + USER_TAIL_V1_PROMPT
                prompt_injections = 1
        else:
            prompt_skip_reason = "last_assistant"
    elif length_mode in {"legacy", "beats_v1"}:
        prompt_injections = 1

    turns, system_count, leading_system = _merge_messages(records)
    generation = _generation_config(body, has_system=bool(leading_system))
    client_max_output_tokens = (
        body.get("max_completion_tokens")
        if body.get("max_completion_tokens") is not None
        else body.get("max_tokens")
    )
    effective_output_budget = (
        output_budget_tokens if length_mode == "user_tail_v1" else None
    )
    output_budget_enabled = effective_output_budget is not None
    output_budget_applied = False
    if output_budget_enabled:
        if client_max_output_tokens is None:
            generation["maxOutputTokens"] = 8000
            output_budget_applied = True
        elif client_max_output_tokens in (4000, 8000):
            generation["maxOutputTokens"] = 8000
            output_budget_applied = True
        else:
            output_budget_applied = False
    max_output_tokens = generation.get("maxOutputTokens")
    if not isinstance(max_output_tokens, int) or isinstance(max_output_tokens, bool):
        max_output_tokens = None

    native: dict[str, Any] = {"contents": turns}
    system_text = "\n\n".join(leading_system)
    if length_mode == "legacy":
        system_text = (
            f"{system_text}\n\n{IMMERSIVE_PROMPT}" if system_text else IMMERSIVE_PROMPT
        )
    elif length_mode == "beats_v1":
        system_text = (
            f"{system_text}\n\n{BEATS_V1_PROMPT}" if system_text else BEATS_V1_PROMPT
        )
    if system_text:
        native["systemInstruction"] = {"parts": [{"text": system_text}]}
    if generation:
        native["generationConfig"] = generation

    return PreparedRequest(
        model=model,
        payload=native,
        message_count=len(messages),
        system_message_count=system_count,
        input_chars=input_chars,
        length_mode=length_mode,
        prompt_injections=prompt_injections,
        max_output_tokens=max_output_tokens,
        client_max_output_tokens=(
            client_max_output_tokens
            if isinstance(client_max_output_tokens, int)
            and not isinstance(client_max_output_tokens, bool)
            else None
        ),
        output_budget_enabled=output_budget_enabled,
        output_budget_applied=output_budget_applied,
        history_cleanup=cleanup_mode,
        cleanup_removed_blocks=cleanup_removed_blocks,
        cleanup_saved_chars=cleanup_saved_chars,
        cleanup_result=cleanup_result,
        prompt_skip_reason=prompt_skip_reason,
    )


_FINISH_MAP = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "LANGUAGE": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
    "IMAGE_SAFETY": "content_filter",
    "IMAGE_PROHIBITED_CONTENT": "content_filter",
    "IMAGE_RECITATION": "content_filter",
}

_NATIVE_FINISH = {
    "FINISH_REASON_UNSPECIFIED",
    "STOP",
    "MAX_TOKENS",
    "SAFETY",
    "RECITATION",
    "LANGUAGE",
    "OTHER",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "MALFORMED_FUNCTION_CALL",
    "UNEXPECTED_TOOL_CALL",
    "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT",
    "IMAGE_RECITATION",
}
_SSE_ERROR_STATUSES = {
    "OK",
    "CANCELLED",
    "UNKNOWN",
    "INVALID_ARGUMENT",
    "DEADLINE_EXCEEDED",
    "NOT_FOUND",
    "ALREADY_EXISTS",
    "PERMISSION_DENIED",
    "RESOURCE_EXHAUSTED",
    "FAILED_PRECONDITION",
    "ABORTED",
    "OUT_OF_RANGE",
    "UNIMPLEMENTED",
    "INTERNAL",
    "UNAVAILABLE",
    "DATA_LOSS",
    "UNAUTHENTICATED",
}
_PROMPT_BLOCKS = {
    "BLOCK_REASON_UNSPECIFIED",
    "SAFETY",
    "OTHER",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "IMAGE_SAFETY",
}
_DETAIL_TYPES = {
    "ErrorInfo",
    "RetryInfo",
    "QuotaFailure",
    "BadRequest",
    "PreconditionFailure",
    "RequestInfo",
    "ResourceInfo",
    "Help",
    "LocalizedMessage",
    "DebugInfo",
}


def _enum_or_other(value: Any, allowed: set[str]) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        return "OTHER"
    key = value.upper()
    return key if key in allowed else "OTHER"


def _detail_types(error: Any) -> tuple[str, ...] | None:
    if not isinstance(error, Mapping):
        return None
    details = error.get("details")
    if not isinstance(details, list):
        return None
    found: list[str] = []
    for item in details:
        if not isinstance(item, Mapping):
            continue
        raw = item.get("@type")
        if not isinstance(raw, str):
            continue
        name = raw.rsplit("/", 1)[-1].rsplit(".", 1)[-1]
        if name in _DETAIL_TYPES and name not in found:
            found.append(name)
        if len(found) == 4:
            break
    return tuple(found) if found else None


def _event_error(
    code: str,
    status: int,
    *,
    native_finish: str | None = None,
    prompt_block: str | None = None,
    sse_error_code: int | None = None,
    sse_error_status: str | None = None,
    detail_types: tuple[str, ...] | None = None,
) -> AdapterEvent:
    return AdapterEvent(
        kind="error",
        error_code=code,
        error_status=status,
        retryable_503=status == 503,
        error_origin="sse",
        sse_error_code=sse_error_code,
        sse_error_status=sse_error_status,
        native_finish=native_finish,
        prompt_block=prompt_block,
        detail_types=detail_types,
    )


def _error_event(
    error: Any,
    *,
    native_finish: str | None = None,
    prompt_block: str | None = None,
) -> AdapterEvent:
    status: int | None = None
    sse_code: int | None = None
    sse_status: str | None = None
    if isinstance(error, dict):
        raw_code = error.get("code")
        if (
            isinstance(raw_code, int)
            and not isinstance(raw_code, bool)
            and 400 <= raw_code <= 599
        ):
            sse_code = raw_code
        raw_status = error.get("status")
        if isinstance(raw_status, str) and raw_status:
            sse_status = _enum_or_other(raw_status, _SSE_ERROR_STATUSES)
        elif raw_status is not None:
            sse_status = "OTHER"
        code = error.get("code")
        if isinstance(code, int) and not isinstance(code, bool):
            status = code if 400 <= code <= 599 else 502
        elif isinstance(error.get("status"), str):
            status = {
                "INVALID_ARGUMENT": 400,
                "FAILED_PRECONDITION": 400,
                "UNAUTHENTICATED": 401,
                "PERMISSION_DENIED": 403,
                "NOT_FOUND": 404,
                "RESOURCE_EXHAUSTED": 429,
                "DEADLINE_EXCEEDED": 504,
                "UNAVAILABLE": 503,
                "INTERNAL": 500,
            }.get(error["status"].upper())
    if status is None:
        status = 502
    code = f"upstream_{status}"
    return _event_error(
        code,
        status,
        native_finish=native_finish,
        prompt_block=prompt_block,
        sse_error_code=sse_code,
        sse_error_status=sse_status,
        detail_types=_detail_types(error),
    )


def parse_gemini_event(data: Mapping[str, Any]) -> list[AdapterEvent]:
    """Classify one decoded Gemini SSE data object without forwarding internals."""

    if not isinstance(data, Mapping):
        return [
            _event_error("upstream_invalid_event", 502)
        ]
    candidates = data.get("candidates")
    candidate = None
    if isinstance(candidates, list) and candidates:
        for item in candidates:
            if isinstance(item, Mapping) and item.get("index", 0) == 0:
                candidate = item
                break
        if candidate is None:
            candidate = candidates[0] if isinstance(candidates[0], Mapping) else None

    raw_finish = candidate.get("finishReason") if candidate is not None else None
    native_finish = (
        _enum_or_other(raw_finish, _NATIVE_FINISH)
        if isinstance(raw_finish, str) and raw_finish
        else None
    )
    feedback = data.get("promptFeedback")
    raw_block = feedback.get("blockReason") if isinstance(feedback, Mapping) else None
    prompt_block = (
        _enum_or_other(raw_block, _PROMPT_BLOCKS)
        if isinstance(raw_block, str) and raw_block
        else None
    )

    if data.get("error") is not None:
        return [
            _error_event(
                data.get("error"),
                native_finish=native_finish,
                prompt_block=prompt_block,
            )
        ]

    events: list[AdapterEvent] = []
    finish_reason: str | None = None
    if candidate is not None:
        content = candidate.get("content")
        if isinstance(content, Mapping):
            parts = content.get("parts")
            if isinstance(parts, list):
                texts: list[str] = []
                for part in parts:
                    if not isinstance(part, Mapping):
                        return [
                            _event_error(
                                "upstream_invalid_event",
                                502,
                                native_finish=native_finish,
                                prompt_block=prompt_block,
                            )
                        ]
                    if part.get("thought") is True:
                        continue
                    if "text" in part:
                        text = part.get("text")
                        if isinstance(text, str) and text:
                            texts.append(text)
                        continue
                    # thoughtSignature and similar metadata carry no visible
                    # text.  Tool/code/media parts are not supported by 1.0.
                    if any(
                        key in part
                        for key in (
                            "functionCall",
                            "functionResponse",
                            "executableCode",
                            "codeExecutionResult",
                            "inlineData",
                            "fileData",
                        )
                    ):
                        return [
                            _event_error(
                                "unsupported_response_part",
                                502,
                                native_finish=native_finish,
                                prompt_block=prompt_block,
                            )
                        ]
                if texts:
                    events.append(AdapterEvent(kind="text", text="".join(texts)))

        if isinstance(raw_finish, str) and raw_finish:
            key = raw_finish.upper()
            if key in _FINISH_MAP:
                finish_reason = _FINISH_MAP[key]
            elif key in ("FINISH_REASON_UNSPECIFIED",):
                finish_reason = None
            elif key in ("MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL"):
                return [
                    _event_error(
                        "unsupported_tool_call",
                        502,
                        native_finish=native_finish,
                        prompt_block=prompt_block,
                    )
                ]
            else:
                # An explicitly supplied, unknown Gemini finish reason is not
                # turned into a fake normal stop.
                finish_reason = "other"

    if finish_reason is None:
        block_reason = raw_block
        if isinstance(block_reason, str) and block_reason:
            finish_reason = "content_filter"

    if finish_reason is not None:
        events.append(
            AdapterEvent(
                kind="finish",
                finish_reason=finish_reason,
                native_finish=native_finish,
                prompt_block=prompt_block,
            )
        )
    return events
