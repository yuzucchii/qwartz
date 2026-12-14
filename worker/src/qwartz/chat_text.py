"""Splits a streamed reply into its channels and cuts out the first tool call (docs/PROTOCOL.md: Chat worker, chat:
Reasoning and Tools).

The reply arrives as text pieces, and a marker such as `</think>` can be split across two of them, so the router
holds back the end of a piece that could still turn into a marker. It has four states:
- **reasoning**, until `think_end`, which switches to the answer. Tool markers here are plain reasoning text;
- **answer**, until `think_start` (back to reasoning) or `tool_start` (a tool call);
- **tool**, until `tool_end`: the call's text, markers included, comes out as one `("tool", raw)` item and the
  router is done (`tool_complete`). A chat carries at most one call, so the engine stops generating there;
- **done**: everything after is ignored.

Whitespace at the edges of each run of one channel is dropped: models write `"\\n</think>\\n\\n"` around the switch,
and the templates trim both channels when the transcript comes back. Whitespace inside a run is kept, even when it
arrives in a piece of its own (it is held until more text follows).
"""

from __future__ import annotations

REASONING, ANSWER, TOOL, DONE = "reasoning", "answer", "tool", "done"


class ChatTextRouter:
    """`feed(text)` and `finish()` return items `("delta", channel, text)` or `("tool", raw)`. `raw` is the model's
    text from the tool start marker on; it ends with the end marker when `tool_complete` is true, and otherwise (from
    `finish()`, the reply ended inside the call) it is cut off. Markers set to None are never looked for."""

    def __init__(
        self,
        start_in_reasoning: bool,
        tool_start: str | None,
        tool_end: str | None,
        think_start: str | None = "<think>",
        think_end: str | None = "</think>",
    ):
        if (tool_start is None) != (tool_end is None):
            raise ValueError("tool_start and tool_end come together, or not at all")
        self._transitions: dict[str, dict[str, str]] = {REASONING: {}, ANSWER: {}}
        if think_start and think_end:
            self._transitions[ANSWER][think_start] = REASONING
        if think_end:
            self._transitions[REASONING][think_end] = ANSWER
        if tool_start:
            self._transitions[ANSWER][tool_start] = TOOL
        self._tool_start = tool_start
        self._tool_end = tool_end
        self._state = REASONING if start_in_reasoning else ANSWER
        self._buffer = ""  # text not routed yet: the possible start of a marker
        self._run_started = False  # the current channel run has sent text (its leading whitespace is gone)
        self._space = ""  # whitespace at the end of the run so far, sent only if more text follows
        self._tool_raw = ""
        self.tool_complete = False

    def feed(self, text: str) -> list[tuple]:
        items: list[tuple] = []
        if self._state == DONE:
            return items
        self._buffer += text
        while self._buffer and self._state in (REASONING, ANSWER):
            markers = self._transitions[self._state]
            found = _earliest(self._buffer, markers)
            if found is None:
                keep = _partial_marker_length(self._buffer, markers)
                self._text(self._buffer[: len(self._buffer) - keep], end_of_run=False, items=items)
                self._buffer = self._buffer[len(self._buffer) - keep :]
                return items
            index, marker = found
            self._text(self._buffer[:index], end_of_run=True, items=items)
            self._buffer = self._buffer[index + len(marker) :]
            self._switch(markers[marker])
            if self._state == TOOL:
                self._tool_raw = marker
        if self._state == TOOL:
            self._tool_raw += self._buffer
            self._buffer = ""
            assert self._tool_start is not None and self._tool_end is not None
            end = self._tool_raw.find(self._tool_end, len(self._tool_start))
            if end >= 0:
                items.append(("tool", self._tool_raw[: end + len(self._tool_end)]))
                self.tool_complete = True
                self._state = DONE
        return items

    def finish(self) -> list[tuple]:
        """The text still held back, or the unfinished tool call. Nothing comes out after this."""
        items: list[tuple] = []
        if self._state in (REASONING, ANSWER):
            self._text(self._buffer, end_of_run=True, items=items)
        elif self._state == TOOL:
            items.append(("tool", self._tool_raw + self._buffer))
        self._buffer = ""
        self._state = DONE
        return items

    def _switch(self, state: str) -> None:
        self._state = state
        self._run_started = False
        self._space = ""

    def _text(self, text: str, *, end_of_run: bool, items: list[tuple]) -> None:
        if not self._run_started:
            text = text.lstrip()
            if not text:
                return
            self._run_started = True
        text = self._space + text
        body = text.rstrip()
        self._space = "" if end_of_run else text[len(body) :]
        if body:
            items.append(("delta", self._state, body))


def _earliest(text: str, markers: dict[str, str]) -> tuple[int, str] | None:
    """The first marker in the text, as (index, marker); the longest one when two start at the same place."""
    best: tuple[int, str] | None = None
    for marker in markers:
        index = text.find(marker)
        if index >= 0 and (best is None or index < best[0] or (index == best[0] and len(marker) > len(best[1]))):
            best = (index, marker)
    return best


def _partial_marker_length(text: str, markers: dict[str, str]) -> int:
    """How much of the end of the text could be the start of a marker, still to be completed by the next piece."""
    longest = max((len(m) for m in markers), default=0)
    for length in range(min(len(text), longest - 1), 0, -1):
        tail = text[-length:]
        if any(marker.startswith(tail) for marker in markers):
            return length
    return 0
