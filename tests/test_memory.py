"""The same playlist does not repeat its songs for two weeks, as long as the pool can spare them."""

from types import SimpleNamespace

from backend import variety

POOL = [SimpleNamespace(rating_key=str(n), artist=f"A{n}", title=f"Unique song number {n}") for n in range(10)]


def played(n, hours, schedule=None):
    return {"artist": f"A{n}", "title": f"Unique song number {n}", "hours_ago": hours, "schedule_id": schedule}


def test_own_songs_for_two_weeks_others_for_a_day():
    recent = [played(1, 200, "s1"), played(2, 200, "s2"), played(3, 5, "s2"), played(4, 200)]
    assert variety.songs_to_skip(POOL, recent, "s1", set(), 5) == {"1", "3"}
    assert variety.songs_to_skip(POOL, recent, None, set(), 5) == {"3", "4"}


def test_a_small_pool_forgets_sooner():
    recent = [played(n, 200) for n in range(6)] + [played(7, 5)]
    assert variety.songs_to_skip(POOL, recent, None, set(), 5) == {"7"}
    assert variety.songs_to_skip(POOL, recent, None, set(), 10) == set()
