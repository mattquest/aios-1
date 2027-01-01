"""How a stop shows up in the messages the model is sent."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from aios.harness.context import STOPPED_NOTE, build_messages
from aios.models.events import Event, EventKind

NOTE = {"role": "user", "content": STOPPED_NOTE}


def _event(seq: int, kind: EventKind, data: dict[str, Any]) -> Event:
    return Event(
        id=f"evt_{seq}",
        session_id="sess_01TEST",
        seq=seq,
        kind=kind,
        data=data,
        created_at=datetime(2026, 6, 10, tzinfo=UTC),
        orig_channel=None,
        focal_channel_at_arrival=None,
    )


def _user(seq: int, content: str) -> Event:
    return _event(seq, "message", {"role": "user", "content": content})


def _stop(seq: int, **data: Any) -> Event:
    return _event(seq, "lifecycle", {"event": "interrupted", **data})


def _render(*events: Event) -> list[dict[str, Any]]:
    return build_messages(list(events), system_prompt=None).messages


def _said(message: dict[str, Any]) -> str:
    return str(message["content"]).splitlines()[-1]


def test_note_sits_where_the_user_stopped_it() -> None:
    before = [_user(1, "Plan my week"), _stop(2, cut_short=True)]
    first = _render(*before)
    assert first[1:] == [NOTE]
    after = _render(*before, _user(3, "What's a deload?"))
    assert after[:2] == first  # the earlier part of the prompt is unchanged
    assert _said(after[2]) == "What's a deload?"


def test_note_is_not_something_to_react_to() -> None:
    events = [_user(1, "Plan my week"), _stop(2, cut_short=True)]
    assert build_messages(events, system_prompt=None).reacting_to == 1


def test_no_note_when_nothing_was_cut_short() -> None:
    """``cut_short`` is absent on stops logged before it existed."""
    for stop in (_stop(2), _stop(2, cut_short=False)):
        assert len(_render(_user(1, "Plan my week"), stop)) == 1


def test_note_follows_a_message_the_last_reply_never_saw() -> None:
    """The reply was already being written when the message and the stop landed."""
    messages = _render(
        _user(1, "Plan my week"),
        _user(2, "Make it short"),
        _stop(3, cut_short=True),
        _event(4, "message", {"role": "assistant", "content": "Here you go.", "reacting_to": 1}),
        _user(5, "What's a deload?"),
    )
    assert [_said(m) for m in messages] == [
        "Plan my week",
        "Here you go.",
        "Make it short",
        STOPPED_NOTE,
        "What's a deload?",
    ]
