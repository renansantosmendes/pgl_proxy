import datetime
from contextlib import asynccontextmanager

import pytest

from app.repositories import rate_limits

REGISTRATION_NUMBER = "20230001"
WINDOW_SECONDS = 60
MAX_REQUESTS = 5


class FakeConnection:
    """Stand-in for an asyncpg connection that returns a preset counter row.

    Parameters
    ----------
    row : dict | None
        The counter row `fetchrow` returns, or None when no row exists.
    """

    def __init__(self, row):
        self.row = row
        self.executed_queries = []

    async def fetchrow(self, query, *args):
        """Return the preset row, ignoring the query.

        Parameters
        ----------
        query : str
            The SQL text, not used by the fake.
        *args
            Bound parameters, ignored.

        Returns
        -------
        dict | None
            The preset row.
        """
        return self.row

    async def execute(self, query, *args):
        """Record the statement that would have been executed.

        Parameters
        ----------
        query : str
            The SQL text to record.
        *args
            Bound parameters, recorded with the query.
        """
        self.executed_queries.append((query, args))

    @asynccontextmanager
    async def transaction(self):
        """Stand-in for a transaction block that does nothing.

        Yields
        ------
        None
            Control returns to the caller immediately.
        """
        yield


class FakePool:
    """Stand-in for an asyncpg pool that hands out one fake connection.

    Parameters
    ----------
    connection : FakeConnection
        The connection `acquire` yields.
    """

    def __init__(self, connection):
        self.connection = connection

    @asynccontextmanager
    async def acquire(self):
        """Yield the fake connection.

        Yields
        ------
        FakeConnection
            The connection this pool was built with.
        """
        yield self.connection


@pytest.fixture
def connection_with_row(monkeypatch):
    """Build a fake pool whose counter row is set by the test.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Used to replace the shared pool getter.

    Returns
    -------
    callable
        Takes a row and returns the FakeConnection that will serve it.
    """

    def build(row):
        connection = FakeConnection(row)
        pool = FakePool(connection)

        async def fake_get_pool():
            return pool

        monkeypatch.setattr(rate_limits, "get_pool", fake_get_pool)
        return connection

    return build


async def test_unknown_kind_raises_value_error(connection_with_row):
    connection_with_row(None)

    with pytest.raises(ValueError, match="Unknown rate limit kind"):
        await rate_limits.check_and_increment_rate_limit(
            REGISTRATION_NUMBER, MAX_REQUESTS, WINDOW_SECONDS, kind="unknown"
        )


async def test_first_request_inserts_a_counter_row(connection_with_row):
    connection = connection_with_row(None)

    allowed = await rate_limits.check_and_increment_rate_limit(
        REGISTRATION_NUMBER, MAX_REQUESTS, WINDOW_SECONDS
    )

    assert allowed is True
    assert len(connection.executed_queries) == 1
    query, _ = connection.executed_queries[0]
    assert "INSERT INTO pgl_proxy.rate_limits" in query


async def test_request_under_the_limit_increments_the_counter(connection_with_row):
    connection = connection_with_row(
        {"window_start": datetime.datetime.now(datetime.timezone.utc), "request_count": 2}
    )

    allowed = await rate_limits.check_and_increment_rate_limit(
        REGISTRATION_NUMBER, MAX_REQUESTS, WINDOW_SECONDS
    )

    assert allowed is True
    query, _ = connection.executed_queries[0]
    assert "request_count = request_count + 1" in query


async def test_request_at_the_limit_is_rejected_without_writing(connection_with_row):
    connection = connection_with_row(
        {"window_start": datetime.datetime.now(datetime.timezone.utc), "request_count": MAX_REQUESTS}
    )

    allowed = await rate_limits.check_and_increment_rate_limit(
        REGISTRATION_NUMBER, MAX_REQUESTS, WINDOW_SECONDS
    )

    assert allowed is False
    assert connection.executed_queries == []


async def test_expired_window_resets_the_counter(connection_with_row):
    expired_start = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(
        seconds=WINDOW_SECONDS + 1
    )
    connection = connection_with_row(
        {"window_start": expired_start, "request_count": MAX_REQUESTS}
    )

    allowed = await rate_limits.check_and_increment_rate_limit(
        REGISTRATION_NUMBER, MAX_REQUESTS, WINDOW_SECONDS
    )

    assert allowed is True
    query, _ = connection.executed_queries[0]
    assert "request_count = 1" in query


async def test_embeddings_kind_uses_its_own_table(connection_with_row):
    connection = connection_with_row(None)

    await rate_limits.check_and_increment_rate_limit(
        REGISTRATION_NUMBER, MAX_REQUESTS, WINDOW_SECONDS, kind="embeddings"
    )

    query, _ = connection.executed_queries[0]
    assert "pgl_proxy.embedding_rate_limits" in query
