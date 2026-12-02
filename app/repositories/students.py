"""Queries on the student roster stored in pgl_proxy.students."""

from app.db import get_pool


async def is_enrollment_active(registration_number: str) -> bool:
    """Check whether `registration_number` is registered and active in Neon.

    Used as defense in depth after JWT verification: a token stays valid
    for its whole TTL (see pgl_auth_server, 4h) even if the student is
    deactivated mid-window, so every request re-checks the live roster.

    Parameters
    ----------
    registration_number : str
        The student enrollment number to look up.

    Returns
    -------
    bool
        True if a row exists for `registration_number` with
        `is_active = true`, False otherwise (including when the
        registration number is unknown).

    Example
    -------
    >>> # Requires a reachable Neon database, so it is not run as a doctest.
    >>> # await is_enrollment_active("20230001")
    """
    pool = await get_pool()
    row = await pool.fetchrow(
        "SELECT is_active FROM pgl_proxy.students WHERE registration_number = $1",
        registration_number,
    )
    return row is not None and row["is_active"]
