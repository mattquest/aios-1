"""A chat picked up after hours of silence stops resending old tool traffic."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from aios.harness.context import build_messages
from aios.harness.quiet_history import QUIET_HISTORY_NOTE
from aios.models.events import Event

START = datetime(2027, 1, 4, 12, tzinfo=UTC)
QUIET = timedelta(hours=3)
KEEP = frozenset({"propose_program"})


def _event(seq: int, hours: float, role: str, content: str = "", **data: Any) -> Event:
    return Event(
        id=f"ev_{seq}",
        session_id="sess_x",
        seq=seq,
        kind="message",
        data={"role": role, "content": content, **data},
        created_at=START + timedelta(hours=hours),
    )


def _call(call_id: str, name: str) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": f"mcp__trainiq__{name}", "arguments": "{}"},
    }


def _meet_prep() -> list[Event]:
    """A full plan written in one sitting: lookups, two drafts, the answer."""
    return [
        _event(1, 0, "user", "Write my meet prep"),
        _event(
            2,
            0,
            "assistant",
            tool_calls=[_call("c1", "get_schedule"), _call("c2", "get_program")],
            reacting_to=1,
        ),
        _event(3, 0, "tool", "SCHEDULE", tool_call_id="c1", name="get_schedule"),
        _event(4, 0, "tool", "OLD PROGRAM", tool_call_id="c2", name="get_program"),
        _event(
            5,
            0,
            "assistant",
            "First draft",
            tool_calls=[_call("c3", "propose_program")],
            reacting_to=4,
        ),
        _event(6, 0, "tool", "DRAFT 1", tool_call_id="c3", name="propose_program"),
        _event(7, 0, "assistant", tool_calls=[_call("c4", "propose_program")], reacting_to=6),
        _event(8, 0, "tool", "DRAFT 2", tool_call_id="c4", name="propose_program"),
        _event(9, 0, "assistant", "Ten weeks, opener at 145.", reacting_to=8),
    ]


def _render(events: list[Event], quiet_after: timedelta | None = QUIET) -> list[dict[str, Any]]:
    return build_messages(
        events, system_prompt="sys", quiet_after=quiet_after, quiet_keep_tools=KEEP
    ).messages


def _said(messages: list[dict[str, Any]]) -> str:
    return "\n".join(str(m.get("content")) for m in messages)


def test_nothing_changes_while_the_chat_is_active() -> None:
    events = [*_meet_prep(), _event(10, 1, "user", "Swap the bench day?")]
    assert _render(events) == _render(events, None)


def test_a_quiet_chat_keeps_the_conversation_and_the_newest_plan() -> None:
    events = [*_meet_prep(), _event(10, 20, "user", "Swap the bench day?")]
    messages = _render(events)
    said = _said(messages)
    for kept in ("Write my meet prep", "First draft", "Ten weeks, opener at 145.", "DRAFT 2"):
        assert kept in said
    for cleared in ("SCHEDULE", "OLD PROGRAM", "DRAFT 1"):
        assert cleared not in said
    assert messages[-2]["content"] == QUIET_HISTORY_NOTE
    assert "Swap the bench day?" in messages[-1]["content"]
    # Every tool call still sent has its result, and the other way round.
    called = [c["id"] for m in messages for c in m.get("tool_calls") or []]
    answered = [m["tool_call_id"] for m in messages if m["role"] == "tool"]
    assert called == answered == ["c4"]


def test_later_turns_only_append() -> None:
    events = [*_meet_prep(), _event(10, 20, "user", "Swap the bench day?")]
    before = _render(events)
    events += [
        _event(11, 20, "assistant", tool_calls=[_call("c5", "get_schedule")], reacting_to=10),
        _event(12, 20, "tool", "NEW SCHEDULE", tool_call_id="c5", name="get_schedule"),
        _event(13, 20, "assistant", "Done.", reacting_to=12),
        _event(14, 21, "user", "Thanks"),
    ]
    after = _render(events)
    assert after[: len(before)] == before
    assert "NEW SCHEDULE" in _said(after)


def test_a_call_still_running_at_the_boundary_survives() -> None:
    events = [
        _event(1, 0, "user", "Research this"),
        _event(2, 0, "assistant", tool_calls=[_call("slow", "get_program")], reacting_to=1),
        _event(3, 20, "user", "Any news?"),
        _event(4, 20.1, "tool", "LATE RESULT", tool_call_id="slow", name="get_program"),
    ]
    assert "LATE RESULT" in _said(_render(events))


def test_the_watermark_is_unchanged() -> None:
    events = [*_meet_prep(), _event(10, 20, "user", "Swap the bench day?")]
    shortened = build_messages(events, system_prompt=None, quiet_after=QUIET)
    assert shortened.reacting_to == 10
