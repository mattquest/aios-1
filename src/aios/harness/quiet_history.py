"""Shorten the part of a session that ran before a long silence.

A chat that is picked up again hours later resends everything the model looked
up last time, at full price because the provider's prompt cache has gone cold.
Most of that bulk is finished tool traffic, which is also the part most likely
to be out of date. :func:`shorten_quiet_history` drops it and keeps every word
that was said.

It is a pure function of the event log, so the monotonicity invariant holds:
the cut sits at the newest user message that arrived after the silence, and
only another silence followed by another message can move it. The one time the
prefix is rewritten is a time when the cache was cold anyway.
"""

from __future__ import annotations

from collections.abc import Set
from datetime import timedelta
from typing import Any

from aios.models.events import Event

QUIET_HISTORY_NOTE = (
    "[Some time has passed. Tool lookups from before this point were cleared to "
    "save space; the conversation itself is complete. Look current data up again "
    "before relying on it.]"
)


def _is_message(event: Event, role: str) -> bool:
    return event.kind == "message" and event.data.get("role") == role


def _tool_name(call: dict[str, Any]) -> str:
    name: str = (call.get("function") or {}).get("name") or ""
    # MCP tools reach the model as ``mcp__<server>__<tool>``.
    return name.rsplit("__", 1)[-1] if name.startswith("mcp__") else name


def _find_boundary(events: list[Event], quiet_after: timedelta) -> int | None:
    """Seq of the newest user message that ended a silence of ``quiet_after``."""
    boundary: int | None = None
    previous: Event | None = None
    for event in events:
        if event.kind != "message":
            continue
        if (
            previous is not None
            and event.data.get("role") == "user"
            and event.created_at - previous.created_at >= quiet_after
        ):
            boundary = event.seq
        previous = event
    return boundary


def shorten_quiet_history(
    events: list[Event],
    *,
    quiet_after: timedelta,
    keep_tools: Set[str],
) -> tuple[list[Event], int | None]:
    """Return the events to render and the boundary seq (``None``: unchanged).

    Before the boundary, tool calls that had finished by then go, with their
    results. Kept: user and assistant text, calls still waiting for a result,
    and the newest call of each tool named in ``keep_tools`` (a plan proposal
    is something the agent said, not something it looked up).
    """
    boundary = _find_boundary(events, quiet_after)
    if boundary is None:
        return events, None

    finished = {
        event.data.get("tool_call_id")
        for event in events
        if event.seq < boundary and _is_message(event, "tool")
    }
    newest: dict[str, str] = {}
    for event in events:
        if event.seq < boundary and _is_message(event, "assistant"):
            for call in event.data.get("tool_calls") or []:
                if call.get("id") in finished and _tool_name(call) in keep_tools:
                    newest[_tool_name(call)] = call["id"]
    dropped = finished - set(newest.values())
    if not dropped:
        return events, None

    kept: list[Event] = []
    for event in events:
        if event.seq < boundary:
            if _is_message(event, "tool") and event.data.get("tool_call_id") in dropped:
                continue
            calls = event.data.get("tool_calls") if _is_message(event, "assistant") else None
            if calls:
                remaining = [call for call in calls if call.get("id") not in dropped]
                if not remaining and not event.data.get("content"):
                    continue
                if len(remaining) != len(calls):
                    data = {k: v for k, v in event.data.items() if k != "tool_calls"}
                    if remaining:
                        data["tool_calls"] = remaining
                    else:
                        # Reasoning that led to a cleared call has nothing left to explain.
                        data.pop("thinking_blocks", None)
                        data.pop("reasoning_content", None)
                    event = event.model_copy(update={"data": data})
        kept.append(event)
    return kept, boundary
