"""The same playlist does not repeat its songs for two weeks, as long as the pool can spare them."""

from types import SimpleNamespace

from backend import variety

POOL = [SimpleNamespace(rating_key=str(n), artist=f"A{n}", title=f"Unique song number {n}") for n in range(10)]


def played(n, hours, schedule=None):
    return {"artist": f"A{n}", "title": f"Unique song number {n}", "hours_ago": hours, "schedule_id": schedule}


def test_own_songs_for_two_weeks_others_for_a_day():
    recent = [played(1, 200, "s1"), played(2, 200, "s2"), played(3, 5, "s2"), played(4, 200)]
    assert variety.songs_to_skip(POOL, recent, "s1", set(), 5) == {"1", "2", "3", "4"}  # a schedule: every playlist
    assert variety.songs_to_skip(POOL, recent, "s1", set(), 8) == {"1", "3"}            # smaller pool: its own + today
    assert variety.songs_to_skip(POOL, recent, None, set(), 5) == {"3", "4"}


def test_a_small_pool_forgets_sooner():
    recent = [played(n, 200) for n in range(6)] + [played(7, 5)]
    assert variety.songs_to_skip(POOL, recent, None, set(), 5) == {"7"}
    assert variety.songs_to_skip(POOL, recent, None, set(), 10) == set()


def test_no_vocals_is_recognised():
    from backend import audio
    for yes in ("Rustige jazz bij het lezen, zonder zang", "instrumentale filmmuziek", "piano, no vocals"):
        assert audio.wants_no_vocals(yes), yes
    for no in ("Weinig zang", "niet instrumentaal graag", "zangers uit de jaren 70", "", None):
        assert not audio.wants_no_vocals(no), no


def test_lead_artist_of_a_shared_credit():
    from backend.listening import _lead_artist
    known = {"benfolds", "rupertgregsonwilliams", "earthwindfire", "simongarfunkel", "simon"}
    assert _lead_artist("Ben Folds & Rupert Gregson-Williams", known) == "Ben Folds"
    assert _lead_artist("Earth, Wind & Fire", known) == "Earth, Wind & Fire"
    assert _lead_artist("Simon & Garfunkel", known) == "Simon & Garfunkel"


def test_a_track_left_paused_is_not_logged_as_played(monkeypatch):
    from backend import roon_plays
    done = []
    monkeypatch.setattr(roon_plays, "_finish", lambda zone, cur: done.append(cur["title"]))
    monkeypatch.setattr(roon_plays, "_zones", {})

    def zone(title, state):
        return {"state": state, "display_name": "Z", "now_playing": {"length": 200, "seek_position": 80,
                                                                       "three_line": {"line1": title}}}
    roon_plays.observe("z", zone("Old", "paused"), 1000)
    roon_plays.observe("z", zone("New", "playing"), 1010)
    roon_plays.observe("z", zone("Next", "playing"), 1200)
    assert done == ["New"]
