"""Bridge the fork's pre-rebase stamps to the unchanged upstream ladder."""

from __future__ import annotations

from sqlalchemy import Connection, text


def reconcile_legacy_fork_revision(conn: Connection) -> bool:
    """Reset only a positively identified legacy fork to the common ancestor.

    Fork 0159..0162 collide with upstream revision numbers. Its context tables
    survive the replay; 0182..0185 validate/adopt them. Upstream 0159 creates
    connection_changes atomically with its stamp, so that table also makes a
    retry after any subsequent upstream migration resume without resetting.
    Caller commits the bridge before running Alembic's concurrent-index DDL.
    """
    if conn.execute(text("SELECT to_regclass('alembic_version')")).scalar() is None:
        return False
    current = set(conn.execute(text("SELECT version_num FROM alembic_version")).scalars())
    if len(current) != 1 or not current <= {"0159", "0160", "0161", "0162"}:
        return False
    legacy = conn.execute(
        text(
            "SELECT to_regclass('public.context_variables') IS NOT NULL "
            "AND to_regclass('public.connection_changes') IS NULL"
        )
    ).scalar()
    if not legacy:
        return False
    # A missing component means this is not the known fork schema. Refuse to
    # reinterpret a stamp rather than silently advancing a damaged database.
    complete = conn.execute(
        text(
            "SELECT to_regclass('public.context_variable_grants') IS NOT NULL "
            "AND to_regclass('public.rlm_ledgers') IS NOT NULL"
        )
    ).scalar()
    if not complete:
        raise RuntimeError("incomplete legacy fork context schema; cannot reconcile revision")
    conn.execute(text("UPDATE alembic_version SET version_num = '0158'"))
    return True
