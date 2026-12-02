"""Shared connection pool to the Neon Postgres database.

The repositories in ``app.repositories`` use this pool to run their queries.
This module only creates and closes the pool.
"""

from typing import Optional

import asyncpg

from app.config import NEON_DATABASE_URL

_POOL_STATE: dict[str, Optional[asyncpg.Pool]] = {"pool": None}


async def get_pool() -> asyncpg.Pool:
    """Return the shared connection pool, creating it on first use.

    Returns
    -------
    asyncpg.Pool
        The pool that every repository query runs on.
    """
    if _POOL_STATE["pool"] is None:
        _POOL_STATE["pool"] = await asyncpg.create_pool(
            NEON_DATABASE_URL, min_size=1, max_size=5
        )
    return _POOL_STATE["pool"]


async def close_pool() -> None:
    """Close the shared connection pool, if one was created.

    Example
    -------
    >>> import asyncio
    >>> asyncio.run(close_pool())  # no pool yet, so this does nothing
    """
    pool = _POOL_STATE["pool"]
    if pool is not None:
        await pool.close()
        _POOL_STATE["pool"] = None
