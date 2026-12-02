import pytest

from app.repositories import students


class FakeRosterPool:
    """Stand-in for an asyncpg pool that returns a preset roster row.

    Parameters
    ----------
    row : dict | None
        The row `fetchrow` returns, or None when the student is unknown.
    """

    def __init__(self, row):
        self.row = row

    async def fetchrow(self, query, *args):
        """Return the preset row.

        Parameters
        ----------
        query : str
            The SQL text, ignored.
        *args
            Bound parameters, ignored.

        Returns
        -------
        dict | None
            The preset row.
        """
        return self.row


@pytest.fixture
def roster_row(monkeypatch):
    """Replace the shared pool getter with a fake roster pool.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Used to replace the shared pool getter.

    Returns
    -------
    callable
        Takes a row and installs a fake pool that returns it.
    """

    def install(row):
        pool = FakeRosterPool(row)

        async def fake_get_pool():
            return pool

        monkeypatch.setattr(students, "get_pool", fake_get_pool)

    return install


async def test_unknown_registration_number_is_not_active(roster_row):
    roster_row(None)

    assert await students.is_enrollment_active("00000000") is False


async def test_active_student_is_active(roster_row):
    roster_row({"is_active": True})

    assert await students.is_enrollment_active("20230001") is True


async def test_inactive_student_is_not_active(roster_row):
    roster_row({"is_active": False})

    assert await students.is_enrollment_active("20230001") is False
