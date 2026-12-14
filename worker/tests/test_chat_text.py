"""ChatTextRouter: splits a streamed reply into the reasoning and answer channels and cuts out the first tool call
(docs/PROTOCOL.md: Chat worker, chat: Reasoning and Tools). Pure text, no model."""

from __future__ import annotations

import pytest

from qwartz.chat_text import ChatTextRouter

START, END = "<tool_call>", "</tool_call>"


def run(router: ChatTextRouter, *chunks: str, finish: bool = True) -> list[tuple]:
    items: list[tuple] = []
    for chunk in chunks:
        items += router.feed(chunk)
    if finish:
        items += router.finish()
    return items


def channel(items: list[tuple], name: str) -> str:
    return "".join(item[2] for item in items if item[0] == "delta" and item[1] == name)


def tools(items: list[tuple]) -> list[str]:
    return [item[1] for item in items if item[0] == "tool"]


def test_markers_split_across_chunks():
    router = ChatTextRouter(start_in_reasoning=True, tool_start=START, tool_end=END)
    first = router.feed("Let me think.</thi")
    assert first == [("delta", "reasoning", "Let me think.")]  # "</thi" is held back: it may be a marker
    second = router.feed("nk>answer")
    assert second == [("delta", "answer", "answer")]
    assert router.finish() == []


def test_a_held_back_partial_marker_that_isnt_one_is_text():
    router = ChatTextRouter(start_in_reasoning=False, tool_start=START, tool_end=END)
    assert router.feed("a <tool") == [("delta", "answer", "a")]
    assert router.feed("box> here") == [("delta", "answer", " <toolbox> here")]
    assert router.feed("<tool_ca") == []
    assert router.finish() == [("delta", "answer", "<tool_ca")]


def test_starts_in_reasoning_when_think():
    items = run(ChatTextRouter(True, START, END), "The user wants a cat.\n</think>\n\nHere it is.")
    assert channel(items, "reasoning") == "The user wants a cat."
    assert channel(items, "answer") == "Here it is."
    assert [item[1] for item in items] == ["reasoning", "answer"]  # reasoning first


def test_starts_in_answer_without_think():
    items = run(ChatTextRouter(False, START, END), "Just the answer.")
    assert items == [("delta", "answer", "Just the answer.")]


def test_think_in_the_answer_switches_back_to_reasoning():
    items = run(ChatTextRouter(False, None, None), "Hi.<think>hmm</think>Bye.")
    assert channel(items, "reasoning") == "hmm"
    assert channel(items, "answer") == "Hi.Bye."


def test_think_markers_can_be_turned_off():
    router = ChatTextRouter(False, None, None, think_start=None, think_end=None)
    assert channel(run(router, "a <think>b</think> c"), "answer") == "a <think>b</think> c"


def test_tool_call_extracted_and_completes():
    router = ChatTextRouter(start_in_reasoning=False, tool_start=START, tool_end=END)
    call = "<tool_call>\n<function=generate_image>\n<parameter=prompt>\na cat\n</parameter>\n</function>\n</tool_call>"
    items = router.feed("Making it now.\n\n" + call[:20])
    assert items == [("delta", "answer", "Making it now.")]
    assert not router.tool_complete
    items = router.feed(call[20:-5])
    assert items == [] and not router.tool_complete  # "</tool_call>" split: still inside the call
    items = router.feed(call[-5:])
    assert items == [("tool", call)]  # from the start marker to the end marker, both included
    assert router.tool_complete


def test_text_after_tool_end_is_ignored():
    router = ChatTextRouter(False, START, END)
    items = router.feed("<tool_call>x</tool_call>after")
    assert items == [("tool", "<tool_call>x</tool_call>")]
    assert router.tool_complete
    assert router.feed("more text <think> and markers <tool_call>") == []
    assert router.finish() == []


def test_tool_marker_inside_reasoning_is_text():
    router = ChatTextRouter(True, START, END)
    items = run(router, "maybe <tool_call>x</tool_call> later</think>ok")
    assert channel(items, "reasoning") == "maybe <tool_call>x</tool_call> later"
    assert channel(items, "answer") == "ok"
    assert tools(items) == [] and not router.tool_complete


def test_an_unfinished_tool_call_comes_out_at_finish_incomplete():
    router = ChatTextRouter(False, START, END)
    assert router.feed("Sure. <tool_call>\n<function=gen") == [("delta", "answer", "Sure.")]
    assert router.finish() == [("tool", "<tool_call>\n<function=gen")]
    assert not router.tool_complete


def test_no_markers_passthrough():
    router = ChatTextRouter(start_in_reasoning=False, tool_start=None, tool_end=None)
    assert router.feed("Hello") == [("delta", "answer", "Hello")]  # nothing held back: no marker can start here
    assert router.feed(", world") == [("delta", "answer", ", world")]
    assert router.feed(" a < b and c > d") == [("delta", "answer", " a < b and c > d")]
    assert router.finish() == []


def test_without_tool_markers_tool_markup_is_answer_text():
    items = run(ChatTextRouter(False, None, None), "<tool_call>x</tool_call>")
    assert channel(items, "answer") == "<tool_call>x</tool_call>"


def test_whitespace_at_the_edges_of_each_channel_run_is_dropped():
    # Qwen writes "\n</think>\n\n" around the switch: neither channel keeps those newlines.
    router = ChatTextRouter(True, START, END)
    items = run(router, "\nStep one.\n", "Step two.\n", "\n</think>", "\n\n", "Answer", " here.\n")
    assert channel(items, "reasoning") == "Step one.\nStep two."
    assert channel(items, "answer") == "Answer here."
    # Whitespace inside a run is kept, even when it arrives in its own chunk.
    items = run(ChatTextRouter(False, None, None), "a", "\n\n", "b")
    assert channel(items, "answer") == "a\n\nb"


def test_finish_is_final():
    router = ChatTextRouter(False, START, END)
    run(router, "done")
    assert router.feed("late") == []
    assert router.finish() == []


@pytest.mark.parametrize("split", range(1, len("ab</think>cd<tool_call>x</tool_call>")))
def test_any_split_gives_the_same_result(split):
    text = "ab</think>cd<tool_call>x</tool_call>"
    whole = run(ChatTextRouter(True, START, END), text)
    parts = run(ChatTextRouter(True, START, END), text[:split], text[split:])
    for items in (whole, parts):
        assert channel(items, "reasoning") == "ab"
        assert channel(items, "answer") == "cd"
        assert tools(items) == ["<tool_call>x</tool_call>"]


def test_an_end_marker_needs_a_start_marker():
    with pytest.raises(ValueError):
        ChatTextRouter(False, None, END)


@pytest.mark.parametrize("end", ["", None])
def test_a_tool_start_without_an_end_marker_runs_to_the_end_of_the_reply(end):
    # mlx-lm's mistral parser has tool_call_end = "": its state machine keeps the call open until the reply ends
    # (generate.py: an empty end adds no way out of the "tool" state). An empty end must not close the call at once.
    router = ChatTextRouter(False, "[TOOL_CALLS]", end)
    assert router.feed("Sure. [TOOL_CALLS]") == [("delta", "answer", "Sure.")]
    assert not router.tool_complete
    assert router.feed('[{"name": "generate_image", ') == []
    assert router.feed('"arguments": {"prompt": "a cat"}}]') == []
    assert router.finish() == [("tool", '[TOOL_CALLS][{"name": "generate_image", "arguments": {"prompt": "a cat"}}]')]
    assert not router.tool_complete


def test_whitespace_between_two_runs_of_one_channel_is_kept():
    # Only the start and the end of each channel's whole text lose their whitespace: an answer split by a stray
    # <think>…</think> keeps the whitespace on both sides of the cut, so its texts joined are its text.
    items = run(ChatTextRouter(False, None, None), "Hello <think>x</think> world")
    assert channel(items, "answer") == "Hello  world"
    assert channel(items, "reasoning") == "x"
    items = run(ChatTextRouter(True, None, None), "one\n</think>\n\nA.<think>\ntwo\n</think>\nB.\n")
    assert channel(items, "reasoning") == "one\n\ntwo"
    assert channel(items, "answer") == "A.\nB."
