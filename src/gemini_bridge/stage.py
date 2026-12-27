"""Observation of visible text progress for alpha.7 diagnostics.

This module never touches the forwarded text.  It is fed only after a text
chunk has been successfully written to the downstream response, and keeps at
most one short marker candidate for the current line.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

STAGES = (
    "NO_TEXT",
    "BODY",
    "NPC_HEADER",
    "NPC_BODY",
    "SCENE_HEADER",
    "SCENE_BODY",
    "UNKNOWN",
)
_MARKER_LIMIT = 64
ARCHIVE_TITLES = ("【阶段存档】", "【阶段存档·增量】", "【本局记录】")
STATE_HEADER_PREFIXES = ("【状态·", "【状态•")
SCENE_HEADER = "【景】"
_ARCHIVE_TITLES = ARCHIVE_TITLES


class _BodyCounter:
    """Count non-whitespace body characters until the first tail boundary.

    Boundary candidates are counted tentatively so a failed candidate can be
    put back into the body without buffering the whole response.  Standalone
    code-fence lines are excluded from the body count.
    """

    def __init__(self) -> None:
        self.body_chars = 0
        self.quality = "estimated"
        self._phase = "start"  # start | candidate | fence_watch | fence | content | stopped
        self._candidate = ""
        self._pending = 0
        self._stopped = False

    @staticmethod
    def _boundary_state(text: str) -> str:
        if len(text) > _MARKER_LIMIT:
            return "invalid"
        if text in _ARCHIVE_TITLES:
            return "boundary"
        if any(title.startswith(text) for title in _ARCHIVE_TITLES):
            return "partial"
        if text == "【":
            return "partial"
        if text == "【景":
            return "partial"
        if text == "【景】":
            return "boundary"
        if text.startswith("【景"):
            return "invalid"
        if text == "【状":
            return "partial"
        if text == "【状态":
            return "partial"
        if text.startswith("【状态"):
            rest = text[len("【状态"):]
            if not rest:
                return "partial"
            if rest[0] not in ("·", "•"):
                return "invalid"
            name = rest[1:]
            if not name:
                return "partial"
            if "】" in name:
                if name.endswith("】") and name.count("】") == 1 and len(name) > 1:
                    return "boundary"
                return "invalid"
            return "partial"
        return "invalid"

    def _count(self, char: str) -> None:
        if not char.isspace():
            self.body_chars += 1

    def _count_pending(self, char: str) -> None:
        if not char.isspace():
            self.body_chars += 1
            self._pending += 1

    def feed(self, text: str) -> None:
        for char in text:
            self._char(char)

    def _char(self, char: str) -> None:
        if self._stopped:
            return
        if char in ("\r", "\n"):
            if self._phase in ("candidate", "fence_watch"):
                self._pending = 0
            self._phase = "start"
            self._candidate = ""
            self._pending = 0
            return

        if self._phase == "start":
            if char.isspace():
                return
            if char == "【":
                self._phase = "candidate"
                self._candidate = char
                self._count_pending(char)
                return
            if char == "`":
                self._phase = "fence_watch"
                self._candidate = char
                self._count_pending(char)
                return
            self._phase = "content"
            self._count(char)
            return

        if self._phase == "fence_watch":
            if char == "`" and len(self._candidate) < 3:
                self._candidate += char
                self._count_pending(char)
                if len(self._candidate) == 3:
                    self.body_chars = max(0, self.body_chars - self._pending)
                    self._pending = 0
                    self._phase = "fence"
                    self._candidate = ""
                return
            # Fewer than three backticks at the start of a line is body text.
            self._candidate = ""
            self._pending = 0
            self._phase = "content"
            self._count(char)
            return

        if self._phase == "fence":
            return

        if self._phase == "candidate":
            self._candidate += char
            self._count_pending(char)
            state = self._boundary_state(self._candidate)
            if state == "partial":
                return
            if state == "boundary":
                self.body_chars = max(0, self.body_chars - self._pending)
                self._pending = 0
                self._stopped = True
                self.quality = "exact"
                self._candidate = ""
                self._phase = "stopped"
                return
            # Invalid candidate: its counted characters stay in the body.
            self._pending = 0
            self._phase = "content"
            self._candidate = ""
            return

        # content
        self._count(char)


@dataclass(frozen=True)
class StageSnapshot:
    last_stage: str
    seen_npc: bool
    seen_scene: bool
    partial_marker: bool
    written_chars: int
    last_write_at: float | None
    body_chars: int
    body_count_quality: str


class StageObserver:
    """Incrementally recognize the externally visible status/scene layout."""

    def __init__(self) -> None:
        self.last_stage = "NO_TEXT"
        self.seen_npc = False
        self.seen_scene = False
        self.partial_marker = False
        self.written_chars = 0
        self.last_write_at: float | None = None
        self._disabled = False
        self._body = _BodyCounter()
        self._phase = "start"  # start | candidate | fence_watch | fence | content | after_header
        self._candidate = ""
        self._active_zone: str | None = None

    def snapshot(self) -> StageSnapshot:
        return StageSnapshot(
            last_stage=self.last_stage,
            seen_npc=self.seen_npc,
            seen_scene=self.seen_scene,
            partial_marker=self.partial_marker,
            written_chars=self.written_chars,
            last_write_at=self.last_write_at,
            body_chars=self._body.body_chars,
            body_count_quality=self._body.quality,
        )

    def mark_unknown(self) -> None:
        self._disabled = True
        self.last_stage = "UNKNOWN"
        self.partial_marker = False
        self._body.quality = "unknown"

    def feed(self, text: str) -> None:
        # This is only called after the same string was written downstream.
        if not isinstance(text, str) or not text:
            return
        self.written_chars += len(text)
        try:
            self._body.feed(text)
        except Exception:
            self._body.quality = "unknown"
        try:
            if not self._disabled:
                for char in text:
                    self._char(char)
                self.partial_marker = self._phase == "candidate"
        except Exception:
            # Diagnostics must never affect forwarding or termination.
            self.mark_unknown()
        finally:
            self.last_write_at = time.monotonic()

    def _mark_content(self) -> None:
        if self._active_zone == "npc":
            self.last_stage = "NPC_BODY"
        elif self._active_zone == "scene":
            self.last_stage = "SCENE_BODY"
        else:
            self.last_stage = "BODY"
        self.partial_marker = False

    def _fallback_candidate(self) -> None:
        self._candidate = ""
        self._phase = "content"
        self._mark_content()

    def _char(self, char: str) -> None:
        if char in ("\r", "\n"):
            if self._phase == "candidate":
                self._fallback_candidate()
            elif self._phase == "fence_watch":
                self._mark_content()
            self._phase = "start"
            self._candidate = ""
            self.partial_marker = False
            return

        if self._phase == "start":
            if char in (" ", "\t"):
                return
            if char == "【":
                self._phase = "candidate"
                self._candidate = char
                self.partial_marker = True
                return
            if char == "`":
                self._phase = "fence_watch"
                self._candidate = char
                self.partial_marker = False
                return
            self._phase = "content"
            self._mark_content()
            return

        if self._phase == "fence_watch":
            if char == "`" and len(self._candidate) < 3:
                self._candidate += char
                if len(self._candidate) == 3:
                    self._phase = "fence"
                    self._candidate = ""
                return
            # A line beginning with fewer than three backticks is ordinary text.
            self._phase = "content"
            self._candidate = ""
            self._mark_content()
            return

        if self._phase == "fence":
            return

        if self._phase == "candidate":
            self._candidate += char
            state = self._marker_state(self._candidate)
            if state == "partial":
                self.partial_marker = True
                return
            if state == "invalid":
                self._fallback_candidate()
                return
            if state == "npc":
                self._phase = "after_header"
                self._candidate = ""
                self._active_zone = "npc"
                self.last_stage = "NPC_HEADER"
                self.seen_npc = True
                self.partial_marker = False
                return
            if state == "scene":
                self._phase = "after_header"
                self._candidate = ""
                self._active_zone = "scene"
                self.last_stage = "SCENE_HEADER"
                self.seen_scene = True
                self.partial_marker = False
                return
            # Defensive fallback for an unknown parser result.
            self._fallback_candidate()
            return

        if self._phase == "after_header":
            if char in (" ", "\t"):
                return
            self._phase = "content"
            self._mark_content()
            return

        # content: no line-start marker can begin in the middle of a line.

    @staticmethod
    def _marker_state(text: str) -> str:
        if len(text) > _MARKER_LIMIT:
            return "invalid"
        if text == "【":
            return "partial"
        if text == "【景":
            return "partial"
        if text == "【景】":
            return "scene"
        if text.startswith("【景"):
            return "invalid"
        if text == "【状":
            return "partial"
        if text == "【状态":
            return "partial"
        if text.startswith("【状态"):
            rest = text[len("【状态"):]
            if not rest:
                return "partial"
            if rest[0] not in ("·", "•"):
                return "invalid"
            name = rest[1:]
            if not name:
                return "partial"
            if "】" in name:
                if (
                    name.endswith("】")
                    and name.count("】") == 1
                    and len(name) > 1
                ):
                    return "npc"
                return "invalid"
            # A candidate may be complete only when the closing bracket is
            # present; until then it is held, subject to the 64-char limit.
            return "partial"
        # Any other first character cannot become an allowed marker.
        return "invalid"
