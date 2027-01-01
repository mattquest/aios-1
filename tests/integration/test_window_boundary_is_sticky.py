"""Integration: the window boundary only moves forward.

The boundary used to be recomputed from scratch on every model call from a
token ratio that shifts between calls. In one live chat dropped history came
back and left again within seconds, and each move re-billed the conversation.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Literal

import asyncpg
import pytest

from aios.db import queries
from aios.db.pool import create_pool
from aios.harness.window import WindowedEvents
from tests.integration.conftest import seed_agent_env_session

pytestmark = pytest.mark.integration

_ACCOUNT = "acc_window"


@pytest.fixture
async def pool_and_session(
    migrated_db_url: str, _reset_db_state: None
) -> AsyncIterator[tuple[asyncpg.Pool[Any], str]]:
    pool = await create_pool(migrated_db_url, min_size=1, max_size=4)
    try:
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO accounts (id, parent_account_id, can_mint_children, display_name) "
                "VALUES ($1, NULL, TRUE, 'window-test')",
                _ACCOUNT,
            )
        _agent, _env, session = await seed_agent_env_session(
            pool, account_id=_ACCOUNT, prefix="window-test"
        )
        yield pool, session.id
    finally:
        await pool.close()


async def test_a_shifting_ratio_never_brings_history_back(
    pool_and_session: tuple[asyncpg.Pool[Any], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    pool, session_id = pool_and_session
    ratio = 1.0

    async def shifting(*_args: Any, **_kwargs: Any) -> dict[str, float]:
        return {"text": ratio}

    monkeypatch.setattr(queries, "model_token_class_ratios", shifting)

    async with pool.acquire() as conn:

        async def say(count: int) -> None:
            for i in range(count):
                role = "assistant" if i % 2 else "user"
                await queries.append_event(
                    conn,
                    account_id=_ACCOUNT,
                    session_id=session_id,
                    kind="message",
                    data={"role": role, "content": "squat " * 100},
                )

        async def step(new_ratio: float) -> WindowedEvents:
            nonlocal ratio
            ratio = new_ratio
            window = await queries.read_windowed_events(
                conn,
                session_id,
                account_id=_ACCOUNT,
                window_min=2_000,
                window_max=6_000,
                model="test",
                overhead_local=0,
            )
            await queries.append_event(
                conn,
                account_id=_ACCOUNT,
                session_id=session_id,
                kind="span",
                data={"event": "read_window_end", "window_drop": window.drop},
            )
            return window

        await say(40)
        first = await step(1.5)
        assert first.drop > 0
        assert first.omission is not None

        # Same log, ratio drifting either way: the same messages, byte for byte.
        for drifted in (1.4, 1.52, 1.1):
            again = await step(drifted)
            assert again.drop == first.drop
            assert [e.id for e in again.events] == [e.id for e in first.events]
            assert again.omission == first.omission

        # New messages only append until the window is full, then it moves on.
        await say(2)
        grown = await step(1.4)
        assert [e.id for e in grown.events][: len(first.events)] == [e.id for e in first.events]
        await say(40)
        assert (await step(1.4)).drop > first.drop


async def test_a_long_turn_keeps_the_request_it_is_working_on(
    pool_and_session: tuple[asyncpg.Pool[Any], str],
) -> None:
    """A coach read a whole plan and rewrote it in one turn. Two snaps inside
    that turn dropped the lifter's request, and the reply skipped half of it."""
    pool, session_id = pool_and_session

    async with pool.acquire() as conn:

        async def log(kind: Literal["message", "span"], data: dict[str, Any]) -> None:
            await queries.append_event(
                conn, account_id=_ACCOUNT, session_id=session_id, kind=kind, data=data
            )

        async def message(role: str, content: str) -> None:
            await log("message", {"role": role, "content": content})

        async def tool_round(number: int, words: int) -> None:
            function = {"name": "get_program", "arguments": "{}"}
            call = {"id": f"call_{number}", "type": "function", "function": function}
            await log("message", {"role": "assistant", "content": "", "tool_calls": [call]})
            result = {"role": "tool", "tool_call_id": call["id"], "content": "squat " * words}
            await log("message", result)

        async def step(*, keep_open_turn: bool = True) -> WindowedEvents:
            window = await queries.read_windowed_events(
                conn,
                session_id,
                account_id=_ACCOUNT,
                window_min=2_000,
                window_max=6_000,
                model="test",
                overhead_local=0,
                keep_open_turn=keep_open_turn,
            )
            await log("span", {"event": "read_window_end", "window_drop": window.drop})
            return window

        def texts(window: WindowedEvents) -> list[str]:
            return [e.data["content"] for e in window.events if e.data["role"] != "tool"]

        for _ in range(10):
            await message("user", "squat " * 200)
            await message("assistant", "squat " * 200)
        await message("assistant", "Lighter squats in week 3?")
        await message("user", "Yes, and move Thursday to Friday")

        kept = ["Lighter squats in week 3?", "Yes, and move Thursday to Friday"]
        drops = []
        for number in range(3):
            await tool_round(number, 2_000)
            window = await step()
            drops.append(window.drop)
            assert [t for t in texts(window) if t][-2:] == kept
        assert 0 < drops[0] < drops[2]
        assert texts(window)[0] == kept[0], "everything before the open turn has gone"

        # A turn past the ceiling is cut like any other history.
        await tool_round(3, 4_000)
        assert kept[1] not in texts(await step())


async def test_only_a_turn_in_progress_may_pass_the_window(
    pool_and_session: tuple[asyncpg.Pool[Any], str],
) -> None:
    pool, session_id = pool_and_session
    async with pool.acquire() as conn:

        async def message(data: dict[str, Any]) -> None:
            await queries.append_event(
                conn, account_id=_ACCOUNT, session_id=session_id, kind="message", data=data
            )

        async def drop(*, keep_open_turn: bool = True) -> int:
            window = await queries.read_windowed_events(
                conn,
                session_id,
                account_id=_ACCOUNT,
                window_min=0,
                window_max=5_000,
                model="test",
                overhead_local=0,
                keep_open_turn=keep_open_turn,
            )
            return window.drop

        for _ in range(6):
            await message({"role": "user", "content": "squat " * 1_000})
        assert await drop() > 0, "unanswered messages alone are ordinary history"

        function = {"name": "get_program", "arguments": "{}"}
        call = {"id": "call_0", "type": "function", "function": function}
        await message({"role": "assistant", "content": "", "tool_calls": [call]})
        assert await drop() == 0
        # The provider refused the prompt as too long, so the retry must cut.
        assert await drop(keep_open_turn=False) > 0
