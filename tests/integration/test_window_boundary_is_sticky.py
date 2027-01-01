"""Integration: the window boundary only moves forward.

The boundary used to be recomputed from scratch on every model call from a
token ratio that shifts between calls. In one live chat dropped history came
back and left again within seconds, and each move re-billed the conversation.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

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
            for _ in range(count):
                await queries.append_event(
                    conn,
                    account_id=_ACCOUNT,
                    session_id=session_id,
                    kind="message",
                    data={"role": "user", "content": "squat " * 100},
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
        await say(5)
        grown = await step(1.4)
        assert [e.id for e in grown.events][: len(first.events)] == [e.id for e in first.events]
        await say(40)
        assert (await step(1.4)).drop > first.drop
