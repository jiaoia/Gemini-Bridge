"""Strict, content-preserving cleanup of duplicate assistant status tails.

Only a complete, strictly recognized status code block at the end of an
assistant message is eligible.  The original message text and every message
boundary remain intact; only an earlier duplicate tail block is removed.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

from .stage import ARCHIVE_TITLES, SCENE_HEADER, STATE_HEADER_PREFIXES


_OPEN_FENCE_RE = re.compile(
    r"^[ \t]*(?:```text|```)[ \t]*\r?$", re.MULTILINE
)
_STATE_HEADER_RE = re.compile(
    r"^【状态[·•]([^【】\r\n]+)】(.*)$"
)
_STATE_FIELD_RE = re.compile(
    r"^(疼痛|服从|恐惧)[ \t]+(.+)$"
)
_BODY_FIELD_RE = re.compile(r"^(身|衣|规|欠|心)[:：](.*)$")
_BODY_FIELD_ORDER = ("身", "衣", "规", "欠", "心")
_STATUS_FIELD_ORDER = ("疼痛", "服从", "恐惧")


@dataclass(frozen=True)
class CleanupOutcome:
    contents: tuple[str, ...]
    removed_blocks: int
    saved_chars: int
    result: str


@dataclass(frozen=True)
class _TailBlock:
    prefix: str
    tail: str


def _split_fields(text: str) -> list[str]:
    return re.split(r"[|｜]", text)


def _valid_status_header(line: str) -> bool:
    match = _STATE_HEADER_RE.fullmatch(line)
    if match is None:
        return False
    if not match.group(1).strip():
        return False
    fields = _split_fields(match.group(2).strip())
    if len(fields) != len(_STATUS_FIELD_ORDER):
        return False
    for part, expected in zip(fields, _STATUS_FIELD_ORDER):
        field = _STATE_FIELD_RE.fullmatch(part.strip())
        if field is None or field.group(1) != expected:
            return False
        if not field.group(2).strip():
            return False
    return True


def _valid_body_fields(line: str) -> bool:
    fields = _split_fields(line)
    if len(fields) != len(_BODY_FIELD_ORDER):
        return False
    for part, expected in zip(fields, _BODY_FIELD_ORDER):
        field = _BODY_FIELD_RE.fullmatch(part.strip())
        if field is None or field.group(1) != expected:
            return False
        if not field.group(2).strip():
            return False
    return True


def _valid_status_block(content: str) -> bool:
    lines = content.splitlines()
    if len(lines) < 3:
        return False
    if any(not line.strip() for line in lines):
        return False
    if (len(lines) - 1) % 2 != 0:
        return False
    npc_count = (len(lines) - 1) // 2
    if npc_count < 1:
        return False
    for index in range(npc_count):
        if not _valid_status_header(lines[index * 2]):
            return False
        if not _valid_body_fields(lines[index * 2 + 1]):
            return False
    scene = lines[-1]
    if not scene.startswith(SCENE_HEADER):
        return False
    return bool(scene[len(SCENE_HEADER):].strip())


def _extract_tail_block(text: str) -> _TailBlock | None:
    """Return the complete strict tail block, or None for a protection boundary."""

    if any(title in text for title in ARCHIVE_TITLES):
        return None
    stripped = text.rstrip()
    if not stripped:
        return None
    closing_start = stripped.rfind("\n") + 1
    if stripped[closing_start:].strip() != "```":
        return None
    head = text[:closing_start]
    matches = list(_OPEN_FENCE_RE.finditer(head))
    if not matches:
        return None
    opening = matches[-1]
    content_start = opening.end()
    if content_start < len(head) and head[content_start] == "\n":
        content_start += 1
    content = head[content_start:closing_start]
    if not _valid_status_block(content):
        return None
    prefix = text[: opening.start()]
    if not prefix.strip():
        return None
    return _TailBlock(prefix=prefix, tail=text[opening.start():])


def cleanup_history(
    entries: Sequence[tuple[str, str]], mode: str
) -> CleanupOutcome:
    """Remove earlier duplicate status tails from assistant history.

    ``entries`` contains all raw message roles and contents in order.  Only
    assistant entries are parsed; ordinary user entries are the only allowed
    separators between assistant replies.  Any other entry or any
    unparseable/archive-bearing assistant message resets the current run.
    """

    original = tuple(content for _role, content in entries)
    if mode == "off":
        return CleanupOutcome(original, 0, 0, "off")
    if mode != "dedupe_v1":
        return CleanupOutcome(original, 0, 0, "aborted")

    try:
        segments: list[list[tuple[int, _TailBlock]]] = []
        current: list[tuple[int, _TailBlock]] = []
        for index, (role, content) in enumerate(entries):
            if role == "assistant":
                parsed = _extract_tail_block(content)
                if parsed is None:
                    if current:
                        segments.append(current)
                        current = []
                    continue
                current.append((index, parsed))
            elif role == "user":
                continue
            else:
                if current:
                    segments.append(current)
                    current = []
        if current:
            segments.append(current)

        removals: list[tuple[int, _TailBlock]] = []
        for segment in segments:
            protected = {index for index, _ in segment[-2:]}
            for position in range(len(segment) - 1):
                index, tail = segment[position]
                next_index, next_tail = segment[position + 1]
                if index in protected:
                    continue
                if tail.tail != next_tail.tail:
                    continue
                if not tail.prefix.strip():
                    continue
                removals.append((index, tail))
        removed = len(removals)
        saved = sum(len(tail.tail) for _index, tail in removals)
        work = list(original)
        for index, tail in removals:
            work[index] = tail.prefix
        if len(work) != len(entries):
            raise ValueError("message count changed")
        if any(
            work[index] != original[index]
            and entries[index][0] != "assistant"
            for index in range(len(entries))
        ):
            raise ValueError("non-assistant message changed")
        if any(not content for content in work):
            raise ValueError("message became empty")
        result = "cleaned" if removed else "no_match"
        return CleanupOutcome(tuple(work), removed, saved, result)
    except Exception:
        return CleanupOutcome(original, 0, 0, "aborted")
