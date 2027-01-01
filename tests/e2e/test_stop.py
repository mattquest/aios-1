"""Stop ends the turn: nothing it cut short may start another one.

Real Postgres, the real interrupt route and the real step function; only the
model is scripted. ``needs`` is the sweep's own wake decision, the one that runs
after every tool result and every 30 seconds, so "not in needs" means that the
session stays quiet until somebody speaks.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from aios.api.routers.sessions import interrupt
from aios.harness.context import STOPPED_NOTE
from aios.models.agents import ToolSpec
from aios.models.sessions import SessionInterruptRequest
from aios.services import sessions as sessions_service
from aios.tools.registry import registry
from tests.conftest import needs_docker
from tests.e2e.conftest import wait_for_predicate
from tests.e2e.harness import (
    Harness,
    assistant,
    last_assistant_content,
    paired_calls,
    tool_call,
    tool_results,
)
from tests.e2e.test_step_preempt import _GatedModel

pytestmark = [pytest.mark.docker, needs_docker]

ACCOUNT = "acc_test_stub"


async def record_stop(harness: Harness, session_id: str) -> None:
    await interrupt(session_id, SessionInterruptRequest(), harness._pool, ACCOUNT)


async def stop(harness: Harness, session_id: str) -> None:
    """Press Stop: the route, then what the worker's listener does on its NOTIFY."""
    await record_stop(harness, session_id)
    harness._inflight_tool_registry.cancel_step(session_id)
    harness._inflight_tool_registry.cancel_session(session_id)
    await harness.wait_for_tools(session_id)


async def assert_quiet(harness: Harness, session_id: str) -> None:
    await harness.run_ghost_repair(session_id)
    assert session_id not in await harness.sessions_needing_inference(session_id)
    assert (await harness.session(session_id)).status == "idle"
    calls = len(harness.model_calls)
    await harness.run_step(session_id)  # a wake that was already queued
    assert len(harness.model_calls) == calls


def seen_by_model(harness: Harness) -> str:
    """What the last model call was shown, in order, as one text."""
    return json.dumps(harness.model_calls[-1]["messages"])


def assert_marked_between(text: str, before: str, after: str) -> None:
    """Exactly one stop note, and it sits between the two."""
    note = json.dumps(STOPPED_NOTE)[1:-1]
    assert text.count(note) == 1
    assert text.index(before) < text.index(note) < text.index(after)


class SlowTool:
    """A lookup that runs until it is released or cancelled."""

    def __init__(self, harness: Harness, name: str = "lookup") -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        harness.register_tool(name, self._run)

    async def _run(self, session_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.started.set()
        await self.release.wait()
        return {"result": "found"}

    async def wait_started(self) -> None:
        await asyncio.wait_for(self.started.wait(), timeout=5)


async def test_stop_during_a_lookup_ends_the_turn(harness: Harness) -> None:
    tool = SlowTool(harness)
    harness.script_model(
        [assistant(tool_calls=[tool_call("lookup", {}, call_id="c1")]), assistant("Hi again.")]
    )
    session = await harness.start("What's on?")
    await harness.run_step(session.id)
    await tool.wait_started()

    await stop(harness, session.id)
    assert [r["content"] for r in tool_results(await harness.events(session.id))] == [
        '{"error": "cancelled"}'
    ]
    await assert_quiet(harness, session.id)

    await harness.inject_message(session.id, "Never mind, hello")
    await harness.run_until_idle(session.id)
    events = await harness.events(session.id)
    assert last_assistant_content(events) == "Hi again."
    assert all(result for _, result in paired_calls(events))
    assert (await harness.session(session.id)).status == "idle"
    assert_marked_between(seen_by_model(harness), "cancelled", "Never mind, hello")


async def test_stop_covers_a_lookup_that_had_already_finished(harness: Harness) -> None:
    """Two lookups: one result is in and unread, the other is still running."""

    async def quick(session_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return {"result": "quick"}

    tool = SlowTool(harness)
    harness.register_tool("quick", quick)
    harness.script_model([assistant(tool_calls=[tool_call("quick", {}), tool_call("lookup", {})])])
    session = await harness.start("What's on?")
    await harness.run_step(session.id)
    await tool.wait_started()

    async def quick_is_in() -> bool:
        return bool(tool_results(await harness.events(session.id)))

    await wait_for_predicate(quick_is_in, max_wait_s=5, interval_s=0.01)

    await stop(harness, session.id)
    assert len(tool_results(await harness.events(session.id))) == 2
    await assert_quiet(harness, session.id)


async def test_stop_while_the_model_is_answering_ends_the_turn(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    gated = _GatedModel(harness)
    monkeypatch.setattr("aios.harness.completion.litellm.acompletion", gated.acompletion)
    harness.script_model([assistant("Hi again.")])
    session = await harness.start("What's on?")
    step = asyncio.create_task(harness.run_step(session.id))
    await gated.wait_entered()

    await stop(harness, session.id)
    with pytest.raises(asyncio.CancelledError):
        await step
    await assert_quiet(harness, session.id)

    await harness.inject_message(session.id, "Never mind, hello")
    await gated.run_released_step(session.id)
    assert last_assistant_content(await harness.events(session.id)) == "Hi again."
    assert_marked_between(seen_by_model(harness), "What's on?", "Never mind, hello")


async def test_a_lookup_that_finishes_as_stop_lands_stays_quiet(harness: Harness) -> None:
    tool = SlowTool(harness)
    harness.script_model([assistant(tool_calls=[tool_call("lookup", {})])])
    session = await harness.start("What's on?")
    await harness.run_step(session.id)
    await tool.wait_started()

    await record_stop(harness, session.id)
    tool.release.set()
    await harness.wait_for_tools(session.id)
    assert "found" in tool_results(await harness.events(session.id))[0]["content"]
    await assert_quiet(harness, session.id)


async def test_a_lookup_asked_for_as_stop_lands_stays_quiet(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model's request is written just after Stop, by a step that began before it."""
    tool = SlowTool(harness)
    gated = _GatedModel(harness)
    monkeypatch.setattr("aios.harness.completion.litellm.acompletion", gated.acompletion)
    harness.script_model([assistant(tool_calls=[tool_call("lookup", {})])])
    session = await harness.start("What's on?")
    step = asyncio.create_task(harness.run_step(session.id))
    await gated.wait_entered()
    await record_stop(harness, session.id)
    gated.release.set()
    await step
    await tool.wait_started()

    harness._inflight_tool_registry.cancel_session(session.id)
    await harness.wait_for_tools(session.id)
    await assert_quiet(harness, session.id)


async def test_a_message_sent_right_after_stop_is_answered(harness: Harness) -> None:
    """It can reach the log before the cancelled lookup's own result does."""
    tool = SlowTool(harness)
    harness.script_model([assistant(tool_calls=[tool_call("lookup", {})]), assistant("Hi again.")])
    session = await harness.start("What's on?")
    await harness.run_step(session.id)
    await tool.wait_started()

    await record_stop(harness, session.id)
    await harness.inject_message(session.id, "Never mind, hello")
    harness._inflight_tool_registry.cancel_session(session.id)
    await harness.run_until_idle(session.id)
    assert last_assistant_content(await harness.events(session.id)) == "Hi again."
    assert_marked_between(seen_by_model(harness), "What's on?", "Never mind, hello")


async def test_stop_after_the_worker_died_stays_quiet(harness: Harness) -> None:
    tool = SlowTool(harness)
    harness.script_model([assistant(tool_calls=[tool_call("lookup", {})])])
    session = await harness.start("What's on?")
    await harness.run_step(session.id)
    await tool.wait_started()
    await harness.simulate_sigkill(session.id)

    await record_stop(harness, session.id)
    await assert_quiet(harness, session.id)
    assert len(tool_results(await harness.events(session.id))) == 1


async def test_a_new_lookup_after_stop_gets_its_answer(harness: Harness) -> None:
    tool = SlowTool(harness)
    harness.script_model(
        [
            assistant(tool_calls=[tool_call("lookup", {}, call_id="c1")]),
            assistant(tool_calls=[tool_call("lookup", {}, call_id="c2")]),
            assistant("Found it."),
        ]
    )
    session = await harness.start("What's on?")
    await harness.run_step(session.id)
    await tool.wait_started()
    await stop(harness, session.id)

    tool.release.set()
    await harness.inject_message(session.id, "Look again")
    await harness.run_until_idle(session.id)
    assert last_assistant_content(await harness.events(session.id)) == "Found it."


async def test_approving_a_call_after_stop_gets_its_answer(harness: Harness) -> None:
    async def glob(session_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return {"result": "a.txt"}

    registry._tools.pop("glob", None)  # the fixture restores the real one
    harness.register_tool("glob", glob)
    harness.script_model(
        [assistant(tool_calls=[tool_call("glob", {}, call_id="c1")]), assistant("One file.")]
    )
    session = await harness.start(
        "Which files?", tool_specs=[ToolSpec(type="glob", permission="always_ask")]
    )
    await harness.run_step(session.id)
    await stop(harness, session.id)
    assert session.id not in await harness.sessions_needing_inference(session.id)

    await harness.confirm_tool(session.id, "c1")
    await harness.run_until_idle(session.id)
    assert last_assistant_content(await harness.events(session.id)) == "One file."


async def test_a_worker_restart_is_not_a_stop(harness: Harness) -> None:
    tool = SlowTool(harness)
    harness.script_model([assistant(tool_calls=[tool_call("lookup", {})]), assistant("Retrying.")])
    session = await harness.start("What's on?")
    await harness.run_step(session.id)
    await tool.wait_started()

    await harness._inflight_tool_registry.shutdown()
    await harness.run_until_idle(session.id)
    assert last_assistant_content(await harness.events(session.id)) == "Retrying."


async def test_a_session_that_owes_another_an_answer_carries_on(harness: Harness) -> None:
    """Its caller is parked on the response, and only another turn can send one."""
    tool = SlowTool(harness)
    harness.script_model([assistant(tool_calls=[tool_call("lookup", {})])])
    session = await harness.start("What's on?")
    await sessions_service.append_event(
        harness._pool,
        session.id,
        "lifecycle",
        {"event": "request_opened", "request_id": "r1", "caller": {"kind": "api"}},
        account_id=ACCOUNT,
    )
    await harness.run_step(session.id)
    await tool.wait_started()

    await stop(harness, session.id)
    assert session.id in await harness.sessions_needing_inference(session.id)

    # The caller still wants it, so the model isn't told otherwise.
    harness.script_model([assistant("Carrying on.")])
    await harness.run_step(session.id)
    assert STOPPED_NOTE not in seen_by_model(harness)


async def test_stop_with_nothing_to_stop_leaves_no_mark(harness: Harness) -> None:
    """Pressed just after the answer was finished, or twice."""
    tool = SlowTool(harness)
    harness.script_model(
        [
            assistant("All done."),
            assistant(tool_calls=[tool_call("lookup", {})]),
            assistant("Hi again."),
        ]
    )
    session = await harness.start("What's on?")
    await harness.run_until_idle(session.id)
    await stop(harness, session.id)

    await harness.inject_message(session.id, "And tomorrow?")
    await harness.run_step(session.id)
    await tool.wait_started()
    assert STOPPED_NOTE not in seen_by_model(harness)
    await stop(harness, session.id)
    await stop(harness, session.id)

    await harness.inject_message(session.id, "Never mind, hello")
    await harness.run_until_idle(session.id)
    assert_marked_between(seen_by_model(harness), "And tomorrow?", "Never mind, hello")
