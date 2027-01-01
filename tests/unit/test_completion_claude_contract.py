"""Claude Messages API wire contract for the settings the Lift Mas coach sends."""

from __future__ import annotations

import copy
import http.server
import json
import threading
from collections.abc import Iterator
from typing import Any

import litellm
import pytest

from aios.harness import completion
from tests.unit.test_completion_timeouts import _StubPool

MODEL = "anthropic/claude-sonnet-5-6"
COACH_PARAMS: dict[str, Any] = {
    "max_tokens": 64_000,
    "thinking": {
        "type": "adaptive",
        "display": "summarized",
        "block_binding": {"prefix_mismatch_behavior": "drop_block"},
    },
    "output_config": {"effort": "medium"},
    "extra_headers": {"anthropic-beta": "thinking-binding-controls-2026-08-01"},
}
USAGE = {
    "input_tokens": 43_000,
    "output_tokens": 500,
    "cache_read_input_tokens": 40_000,
    "cache_creation_input_tokens": 2_000,
}
# 1,000 new at $2, 2,000 written for an hour at $4, 40,000 cached at $0.10, 500 out at $10.
USAGE_COST = 0.019


def _events(model: str) -> list[dict[str, Any]]:
    def block(index: int, start: dict[str, Any], *deltas: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {"type": "content_block_start", "index": index, "content_block": start},
            *({"type": "content_block_delta", "index": index, "delta": d} for d in deltas),
            {"type": "content_block_stop", "index": index},
        ]

    return [
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "usage": {
                    "input_tokens": 1_000,
                    "cache_read_input_tokens": 40_000,
                    "cache_creation_input_tokens": 2_000,
                    "cache_creation": {
                        "ephemeral_5m_input_tokens": 0,
                        "ephemeral_1h_input_tokens": 2_000,
                    },
                    "output_tokens": 1,
                },
            },
        },
        *block(
            0,
            {"type": "thinking", "thinking": "", "signature": ""},
            {"type": "thinking_delta", "thinking": "plan"},
            {"type": "signature_delta", "signature": "SIG"},
        ),
        *block(
            1,
            {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}},
            {"type": "input_json_delta", "partial_json": '{"a":"b"}'},
        ),
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use"},
            "usage": {"output_tokens": 500},
        },
        {"type": "message_stop"},
    ]


@pytest.fixture
def claude_server() -> Iterator[tuple[str, list[tuple[dict[str, str], dict[str, Any]]]]]:
    seen: list[tuple[dict[str, str], dict[str, Any]]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            seen.append(({k.lower(): v for k, v in self.headers.items()}, body))
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            for event in _events(body["model"]):
                self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", seen
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_coach_request_continues_a_chat_another_company_started(
    claude_server: tuple[str, list[tuple[dict[str, str], dict[str, Any]]]],
) -> None:
    api_base, seen = claude_server
    request = completion.LlmRequest(
        messages=[
            {"role": "system", "content": "You are the coach."},
            {"role": "user", "content": "hi"},
            {
                # What a Grok turn leaves in the history.
                "role": "assistant",
                "content": "Looking.",
                "reasoning_content": "grok thoughts",
                "tool_calls": [
                    {
                        "id": "call-9",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-9", "content": "found"},
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "d",
                    "parameters": {"type": "object", "properties": {"a": {"type": "string"}}},
                },
            }
        ],
        params={**copy.deepcopy(COACH_PARAMS), "api_base": api_base, "api_key": "x"},
        session_id="sess_1",
    )

    response = await completion.stream_litellm(request, model=MODEL, pool=_StubPool())

    headers, body = seen[0]
    assert "thinking-binding-controls-2026-08-01" in headers["anthropic-beta"]
    assert body["max_tokens"] == 64_000
    assert body["thinking"] == COACH_PARAMS["thinking"]
    assert body["output_config"] == {"effort": "medium"}
    hour = {"type": "ephemeral", "ttl": "1h"}
    assert body["system"][0]["cache_control"] == hour
    assert body["tools"][-1]["cache_control"] == hour
    assert body["messages"][-1]["content"][0]["content"][0]["cache_control"] == hour
    assert [block["type"] for block in body["messages"][1]["content"]] == ["text", "tool_use"]
    assert "grok thoughts" not in json.dumps(body)

    assert response.finish_reason == "tool_calls"
    assert response.usage == USAGE
    assert response.message["thinking_blocks"] == [
        {"type": "thinking", "thinking": "plan", "signature": "SIG"}
    ]
    cost = (
        response.cost
        if response.cost is not None
        else completion.estimate_cost_usd(MODEL, response.usage)
    )
    assert cost == pytest.approx(USAGE_COST)


@pytest.mark.asyncio
async def test_forbidding_tools_still_sends_them(
    claude_server: tuple[str, list[tuple[dict[str, str], dict[str, Any]]]],
) -> None:
    api_base, seen = claude_server
    request = completion.LlmRequest(
        messages=[
            {"role": "system", "content": "You are the coach."},
            {"role": "user", "content": "thanks"},
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "d",
                    "parameters": {"type": "object"},
                },
            }
        ],
        params={
            **copy.deepcopy(COACH_PARAMS),
            "tool_choice": "none",
            "api_base": api_base,
            "api_key": "x",
        },
        session_id="sess_1",
    )
    await completion.stream_litellm(request, model=MODEL, pool=_StubPool())

    _, body = seen[0]
    assert body["tool_choice"]["type"] == "none"
    assert [tool["name"] for tool in body["tools"]] == ["lookup"]


def test_prices_survive_a_failed_price_list_download(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {k: v for k, v in litellm.model_cost.items() if "claude-sonnet-5-6" not in k},
    )
    completion.register_missing_claude_prices()

    assert completion.estimate_cost_usd(MODEL, USAGE) == pytest.approx(USAGE_COST)


def test_a_claude_model_without_prices_is_never_free() -> None:
    assert completion.estimate_cost_usd("anthropic/claude-sonnet-99", USAGE) == pytest.approx(
        2 * USAGE_COST
    )
