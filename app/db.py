"""Neon-backed lookup of which student registration numbers may use the
proxy, and enforcement of a per-registration_number request rate limit."""

import datetime
from typing import Optional

import asyncpg

from app.config import NEON_DATABASE_URL

_POOL_STATE: dict[str, Optional[asyncpg.Pool]] = {"pool": None}


async def get_pool() -> asyncpg.Pool:
    """Return the shared connection pool, creating it on first use."""
    if _POOL_STATE["pool"] is None:
        _POOL_STATE["pool"] = await asyncpg.create_pool(
            NEON_DATABASE_URL, min_size=1, max_size=5
        )
    return _POOL_STATE["pool"]


async def close_pool() -> None:
    """Close the shared connection pool, if one was created."""
    pool = _POOL_STATE["pool"]
    if pool is not None:
        await pool.close()
        _POOL_STATE["pool"] = None


async def is_enrollment_active(registration_number: str) -> bool:
    """Check whether `registration_number` is registered and active in Neon.

    Used as defense in depth after JWT verification: a token stays valid
    for its whole TTL (see pgl_auth_server, 4h) even if the student is
    deactivated mid-window, so every request re-checks the live roster.

    Parameters
    ----------
    registration_number:
        The student enrollment number to look up.

    Returns
    -------
    bool
        True if a row exists for `registration_number` with
        `is_active = true`, False otherwise (including when the
        registration number is unknown).
    """
    pool = await get_pool()
    row = await pool.fetchrow(
        "SELECT is_active FROM pgl_proxy.students WHERE registration_number = $1",
        registration_number,
    )
    return row is not None and row["is_active"]


#: Tables of fixed-window counters, one per kind of quota. Each row is keyed by
#: the student's registration number, so the quotas are kept apart.
RATE_LIMIT_TABLES: dict[str, str] = {
    "chat": "rate_limits",
    "embeddings": "embedding_rate_limits",
}


async def check_and_increment_rate_limit(
    registration_number: str,
    max_requests: int,
    window_seconds: int,
    kind: str = "chat",
) -> bool:
    """Atomically check and consume one request of `registration_number`'s quota.

    Implements a fixed-window counter in the table of the quota `kind`
    (`pgl_proxy.rate_limits` for chat, `pgl_proxy.embedding_rate_limits` for
    embeddings): the row is locked with `FOR UPDATE` before it's read and
    written, so concurrent requests from the same registration number can't
    race past the limit.

    Parameters
    ----------
    registration_number:
        The student enrollment number making the request.
    max_requests:
        How many requests `registration_number` may make within `window_seconds`.
    window_seconds:
        Length of the fixed window, in seconds.
    kind:
        Which quota is consumed: a key of `RATE_LIMIT_TABLES`.

    Returns
    -------
    bool
        True if the request is within the limit (and has been counted),
        False if `registration_number` has already used up its quota for
        the current window (the request should be rejected, and is not
        counted again).

    Raises
    ------
    ValueError
        If `kind` is not a key of `RATE_LIMIT_TABLES`.
    """
    if kind not in RATE_LIMIT_TABLES:
        raise ValueError(f"Unknown rate limit kind: {kind!r}")
    table = f"pgl_proxy.{RATE_LIMIT_TABLES[kind]}"

    pool = await get_pool()
    window = datetime.timedelta(seconds=window_seconds)

    async with pool.acquire() as conn:
        async with conn.transaction():
            row = await conn.fetchrow(
                f"""
                SELECT window_start, request_count
                FROM {table}
                WHERE registration_number = $1
                FOR UPDATE
                """,
                registration_number,
            )

            now = datetime.datetime.now(datetime.timezone.utc)

            if row is None:
                await conn.execute(
                    f"""
                    INSERT INTO {table} (registration_number, window_start, request_count)
                    VALUES ($1, $2, 1)
                    """,
                    registration_number,
                    now,
                )
                return True

            window_expired = now - row["window_start"] >= window

            if window_expired:
                await conn.execute(
                    f"""
                    UPDATE {table}
                    SET window_start = $2, request_count = 1
                    WHERE registration_number = $1
                    """,
                    registration_number,
                    now,
                )
                return True

            if row["request_count"] >= max_requests:
                return False

            await conn.execute(
                f"""
                UPDATE {table}
                SET request_count = request_count + 1
                WHERE registration_number = $1
                """,
                registration_number,
            )
            return True
