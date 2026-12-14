"""Splits a streamed reply into its channels and cuts out the first tool call (docs/PROTOCOL.md: Chat worker, chat:
Reasoning and Tools).

The reply arrives as text pieces, and a marker such as `</think>` can be split across two of them, so the router
holds back the end of a piece that could still turn into a marker. It has four states:
- **reasoning**, until `think_end`, which switches to the answer. Tool markers here are plain reasoning text;
- **answer**, until `think_start` (back to reasoning) or `tool_start` (a tool call);
- **tool**, until `tool_end`: the call's text, markers included, comes out as one `("tool", raw)` item and the
  router is done (`tool_complete`). A chat carries at most one call, so the engine stops generating there. A parser
  without an end marker (mlx-lm's mistral: `tool_call_end = ""`) keeps the call open to the end of the reply, as
  mlx-lm's own state machine does (generate.py), and `finish()` hands it over;
- **done**: everything after is ignored.

Whitespace at the start and the end of each channel's text is dropped: models write `"\\n</think>\\n\\n"` around the
switch, and the templates trim both channels when the transcript comes back. All other whitespace is kept, even when
it arrives in a piece of its own or sits where a channel's run was cut by the other channel (it is held until more
text of that channel follows), so a channel's texts joined are its text without the markers (PROTOCOL: chat_delta).
"""

from __future__ import annotations

REASONING, ANSWER, TOOL, DONE = "reasoning", "answer", "tool", "done"


class ChatTextRouter:
    """`feed(text)` and `finish()` return items `("delta", channel, text)` or `("tool", raw)`. `raw` is the model's
    text from the tool start marker on; it ends with the end marker when `tool_complete` is true, and otherwise (from
    `finish()`, the reply ended inside the call, or the parser has no end marker) it is cut off. Markers set to None
    or "" are never looked for."""

    def __init__(
        self,
        start_in_reasoning: bool,
        tool_start: str | None,
        tool_end: str | None,
        think_start: str | None = "<think>",
        think_end: str | None = "</think>",
    ):
        tool_start, tool_end = tool_start or None, tool_end or None
        if tool_end is not None and tool_start is None:
            raise ValueError("a tool_end needs a tool_start")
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
        self._started: set[str] = set()  # channels that have sent text (their leading whitespace is gone)
        self._space = {REASONING: "", ANSWER: ""}  # whitespace at the end of each channel's text so far, sent only
        # if more text of that channel follows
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
                self._text(self._buffer[: len(self._buffer) - keep], items)
                self._buffer = self._buffer[len(self._buffer) - keep :]
                return items
            index, marker = found
            self._text(self._buffer[:index], items)
            self._buffer = self._buffer[index + len(marker) :]
            self._state = markers[marker]
            if self._state == TOOL:
                self._tool_raw = marker
        if self._state == TOOL:
            self._tool_raw += self._buffer
            self._buffer = ""
            assert self._tool_start is not None
            end = self._tool_raw.find(self._tool_end, len(self._tool_start)) if self._tool_end is not None else -1
            if end >= 0:
                items.append(("tool", self._tool_raw[: end + len(self._tool_end)]))
                self.tool_complete = True
                self._state = DONE
        return items

    def finish(self) -> list[tuple]:
        """The text still held back, or the unfinished tool call. Nothing comes out after this."""
        items: list[tuple] = []
        if self._state in (REASONING, ANSWER):
            self._text(self._buffer, items)  # whitespace still held at the end of a channel is never sent
        elif self._state == TOOL:
            items.append(("tool", self._tool_raw + self._buffer))
        self._buffer = ""
        self._state = DONE
        return items

    def _text(self, text: str, items: list[tuple]) -> None:
        channel = self._state
        if channel not in self._started:
            text = text.lstrip()
            if not text:
                return
            self._started.add(channel)
        text = self._space[channel] + text
        body = text.rstrip()
        self._space[channel] = text[len(body) :]
        if body:
            items.append(("delta", channel, body))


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
