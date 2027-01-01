"""One chat that moves from Grok to Claude and back, against stand-in providers.

Only the two companies' servers are fake: the event log, the context builder,
LiteLLM and the spend meter are real. The Claude stand-in refuses what the real
API refuses about replayed turns, and the Grok one refuses Claude's fields.
"""

from __future__ import annotations

import asyncio
import http.server
import itertools
import json
import threading
from collections.abc import Iterator
from typing import Any, ClassVar
from unittest import mock

import litellm
import pytest

from aios.db import queries
from aios.harness.context import STOPPED_NOTE
from aios.services import agents as agents_service
from aios.services import sessions as sessions_service
from tests.conftest import needs_docker
from tests.e2e.harness import Harness, last_assistant_content
from tests.e2e.test_stop import record_stop, stop
from tests.unit.test_completion_claude_contract import COACH_PARAMS

ACCOUNT = "acc_test_stub"
GROK = "xai/grok-4.6"
CLAUDE = "anthropic/claude-sonnet-5-6"
GROK_COST = 0.0123
# 1,000 new tokens at $2 and 100 out at $10 a million.
CLAUDE_COST = 0.003

REAL_ACOMPLETION = litellm.acompletion
REAL_CHUNK_BUILDER = litellm.stream_chunk_builder


class _Providers(http.server.BaseHTTPRequestHandler):
    """Each asks for the tool after a user message and answers after a result."""

    seen: ClassVar[list[tuple[str, dict[str, Any]]]] = []

    def log_message(self, format: str, *args: Any) -> None:
        return None

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        claude = self.path.endswith("/messages")
        self.seen.append(("claude" if claude else "grok", body))
        problem = _claude_problem(body) if claude else _grok_problem(body)
        if problem:
            self._send(400, {"error": {"type": "invalid_request_error", "message": problem}})
        else:
            self._send(200, _claude_answer(body) if claude else _grok_answer(body))

    def _send(self, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def _claude_problem(body: dict[str, Any]) -> str | None:
    open_calls: set[str] = set()
    for message in body["messages"]:
        blocks = message["content"] if isinstance(message["content"], list) else []
        results = {b["tool_use_id"] for b in blocks if b["type"] == "tool_result"}
        if results != open_calls:
            return "tool_use without tool_result"
        open_calls = {b["id"] for b in blocks if b["type"] == "tool_use"}
        for block in blocks:
            if block["type"] == "thinking" and block != _thinking():
                return "thinking blocks cannot be modified"
    return None


def _grok_problem(body: dict[str, Any]) -> str | None:
    if "thinking_blocks" in json.dumps(body["messages"]):
        return "unknown field"
    open_calls: set[str] = set()
    for message in body["messages"]:
        if message["role"] == "tool":
            if message["tool_call_id"] not in open_calls:
                return "tool result without a tool call"
            open_calls.remove(message["tool_call_id"])
        elif open_calls:
            return "tool call without a tool result"
        else:
            open_calls = {call["id"] for call in message.get("tool_calls") or []}
    return None


def _thinking() -> dict[str, str]:
    return {"type": "thinking", "thinking": "claude plan", "signature": "SIG"}


def _claude_answer(body: dict[str, Any]) -> dict[str, Any]:
    last = body["messages"][-1]["content"]
    done = isinstance(last, list) and last[-1]["type"] == "tool_result"
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": body["model"],
        "content": [
            _thinking(),
            {"type": "text", "text": "Claude says 100 kg."}
            if done
            else {
                "type": "tool_use",
                "id": f"toolu_{len(_Providers.seen)}",
                "name": "lookup",
                "input": {},
            },
        ],
        "stop_reason": "end_turn" if done else "tool_use",
        "usage": {"input_tokens": 1_000, "output_tokens": 100},
    }


def _grok_answer(body: dict[str, Any]) -> dict[str, Any]:
    done = body["messages"][-1]["role"] == "tool"
    message: dict[str, Any] = {
        "role": "assistant",
        "content": "Grok says 90 kg." if done else "",
        "reasoning_content": "grok plan",
    }
    if not done:
        message["tool_calls"] = [
            {
                "id": f"call-{len(_Providers.seen)}",
                "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
            }
        ]
    return {
        "id": "c1",
        "object": "chat.completion",
        "created": 1,
        "model": body["model"],
        "choices": [
            {"index": 0, "finish_reason": "stop" if done else "tool_calls", "message": message}
        ],
        "usage": {
            "prompt_tokens": 1_000,
            "completion_tokens": 100,
            "total_tokens": 1_100,
            "cost_in_usd_ticks": round(GROK_COST * 10**10),
        },
    }


@pytest.fixture
def providers() -> Iterator[str]:
    _Providers.seen.clear()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Providers)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


@needs_docker
async def test_a_chat_moves_from_grok_to_claude_and_back(harness: Harness, providers: str) -> None:
    async def lookup(session_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return {"output": "last squat: 95 kg"}

    harness.register_tool("lookup", lookup)
    session = await harness.start("How heavy today?")
    pool = harness._pool

    async def switch(model: str, extra: dict[str, Any]) -> None:
        """What the app does when the coach's model setting changes."""
        assert session.agent_id is not None
        agent = await agents_service.get_agent(pool, session.agent_id, account_id=ACCOUNT)
        updated = await agents_service.update_agent(
            pool,
            agent.id,
            account_id=ACCOUNT,
            expected_version=agent.version,
            model=model,
            litellm_extra={**extra, "api_key": "x"},
        )
        await sessions_service.update_session(
            pool,
            session.id,
            account_id=ACCOUNT,
            agent_id=agent.id,
            agent_version=updated.version,
        )

    async def spent() -> float:
        async with pool.acquire() as conn:
            return await queries.get_account_spent_microusd(conn, ACCOUNT) / 1_000_000

    grok = {"extra_body": {"reasoning_effort": "medium"}, "api_base": f"{providers}/v1"}
    claude = {**COACH_PARAMS, "api_base": providers}
    with (
        mock.patch("aios.harness.completion.litellm.acompletion", REAL_ACOMPLETION),
        mock.patch("aios.harness.completion.litellm.stream_chunk_builder", REAL_CHUNK_BUILDER),
    ):
        costs = [await spent()]
        for number, (model, extra) in enumerate(
            [(GROK, grok), (CLAUDE, claude), (CLAUDE, claude), (GROK, grok), (CLAUDE, claude)]
        ):
            await switch(model, extra)
            if number:
                await harness.inject_message(session.id, f"And set {number}?")
            await harness.run_until_idle(session.id)
            assert (await harness.session(session.id)).stop_reason == {"type": "end_turn"}
            costs.append(await spent())

    assert [who for who, _ in _Providers.seen] == [
        *["grok"] * 2,
        *["claude"] * 4,
        *["grok"] * 2,
        *["claude"] * 2,
    ]
    # Every company saw the whole chat, whoever had answered before.
    last = json.dumps(_Providers.seen[-1][1]["messages"])
    for said in ("How heavy today?", "Grok says 90 kg.", "Claude says 100 kg.", "And set 4?"):
        assert said in last
    # Claude gets its own signed thinking back unchanged, and never Grok's.
    assert '"signature": "SIG"' in last
    assert "grok plan" not in last
    assert [round(b - a, 6) for a, b in itertools.pairwise(costs)] == pytest.approx(
        [2 * GROK_COST, 2 * CLAUDE_COST, 2 * CLAUDE_COST, 2 * GROK_COST, 2 * CLAUDE_COST]
    )


@needs_docker
@pytest.mark.parametrize("model", [GROK, CLAUDE])
async def test_a_stopped_chat_still_reads_as_a_valid_one(
    harness: Harness, providers: str, model: str
) -> None:
    """Each way a Stop can leave the log, then a message that gets an answer."""
    started = asyncio.Event()
    hold = True

    async def lookup(session_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        started.set()
        if hold:
            await asyncio.Event().wait()
        return {"output": "last squat: 95 kg"}

    harness.register_tool("lookup", lookup)
    session = await harness.start("How heavy today?")
    pool = harness._pool
    assert session.agent_id is not None
    agent = await agents_service.get_agent(pool, session.agent_id, account_id=ACCOUNT)
    extra = (
        {**COACH_PARAMS, "api_base": providers}
        if model == CLAUDE
        else {"extra_body": {"reasoning_effort": "medium"}, "api_base": f"{providers}/v1"}
    )
    await agents_service.update_agent(
        pool,
        agent.id,
        account_id=ACCOUNT,
        expected_version=agent.version,
        model=model,
        litellm_extra={**extra, "api_key": "x"},
    )
    with (
        mock.patch("aios.harness.completion.litellm.acompletion", REAL_ACOMPLETION),
        mock.patch("aios.harness.completion.litellm.stream_chunk_builder", REAL_CHUNK_BUILDER),
    ):
        # Stopped during a lookup.
        await harness.run_step(session.id)
        await asyncio.wait_for(started.wait(), timeout=5)
        await stop(harness, session.id)
        await harness.run_until_idle(session.id)
        assert len(_Providers.seen) == 1

        # Stopped before the model said anything.
        await harness.inject_message(session.id, "And tomorrow?")
        await stop(harness, session.id)
        await harness.run_until_idle(session.id)
        assert len(_Providers.seen) == 1

        # Stopped during a lookup, with the next message in before its result.
        started.clear()
        await harness.inject_message(session.id, "And Friday?")
        await harness.run_step(session.id)
        await asyncio.wait_for(started.wait(), timeout=5)
        await record_stop(harness, session.id)
        hold = False
        await harness.inject_message(session.id, "And Sunday?")
        harness._inflight_tool_registry.cancel_session(session.id)
        await harness.run_until_idle(session.id)

    assert (await harness.session(session.id)).stop_reason == {"type": "end_turn"}
    assert last_assistant_content(await harness.events(session.id)).endswith("kg.")
    last = json.dumps(_Providers.seen[-1][1]["messages"])
    for said in ("How heavy today?", "And tomorrow?", "And Friday?", "And Sunday?"):
        assert said in last
    assert last.count("cancelled") == 2
    assert last.count(json.dumps(STOPPED_NOTE)[1:-1]) == 3
