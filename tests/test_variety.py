"""Fork addition: one version per song, and variety across the day's playlists (backend/variety.py)."""

from backend import variety
from backend.models import Track


def track(key, artist, title, album="Album", year=None, rating=None):
    return Track(rating_key=key, title=title, artist=artist, album=album, duration_ms=200000, year=year,
                 genres=[], art_url="", user_rating=rating)


def test_the_album_original_is_kept_with_the_earliest_year():
    pool = [
        track("1", "Norah Jones", "Don't Know Why (192kHz/24bit)", "Come Away With Me (Hi-Res)", 2002),
        track("2", "Norah Jones", "Don't Know Why", "Come Away With Me", 2002),
        track("3", "Otis Redding", "(Sittin' on) The Dock of the Bay (2020 Remaster)", "Dock of the Bay Sessions",
              2020),
        track("4", "Otis Redding", "(Sittin’ on) The Dock of the Bay", "The Very Best of Otis Redding", 1992),
        track("5", "The Beatles", "Here Comes The Sun (2019 Mix)", "Abbey Road (Super Deluxe)", 2019),
        track("6", "The Beatles", "Here Comes The Sun", "Abbey Road", 1969, rating=10),
        track("7", "Sade", "Smooth Operator", "Diamond Life", 1984),
    ]
    scores = {"1": 3.0, "5": 2.0}
    kept, dropped = variety.best_versions(pool, scores)
    keys = {t.rating_key for t in kept}
    assert dropped == 3
    assert "2" in keys and "6" in keys and "7" in keys
    assert scores["2"] == 3.0 and scores["6"] == 2.0          # the kept version inherits the best score
    otis = next(t for t in kept if t.artist == "Otis Redding")
    assert otis.year == 1992                                    # earliest year of the song


def test_other_playlists_songs_are_avoided_in_any_version():
    recent = [{"rating_key": "9", "artist": "Bill Withers", "title": "Just the Two of Us", "run": "a"},
              {"rating_key": "8", "artist": "Otis Redding", "title": "(Sittin' on) The Dock of the Bay", "run": "a"},
              {"rating_key": "7", "artist": "Sting", "title": "Home", "run": "b"}]
    pool = [track("1", "Grover Washington, Jr.", "Just the Two of Us"),        # same long title, other credit
            track("2", "Otis Redding", "(Sittin’ on) The Dock of the Bay (2020 Remaster)"),
            track("3", "Michael Bublé", "Home"),                              # short title, other artist: a new song
            track("4", "Sting", "Fields of Gold")]
    assert variety.recent_song_keys(pool, recent) == {"1", "2"}


def test_artists_from_earlier_playlists_count_a_little_less():
    recent = [{"artist": "Al Green", "title": "a", "run": "r1"}, {"artist": "Al Green", "title": "b", "run": "r1"},
              {"artist": "Al Green", "title": "c", "run": "r2"}, {"artist": "Sade", "title": "d", "run": "r2"}]
    pool = [track("1", "Al Green", "x"), track("2", "Sade", "y"), track("3", "Bonnie Raitt", "z")]
    p = variety.artist_penalties(pool, recent)
    assert p["1"] == -1.2 and p["2"] == -0.6 and "3" not in p   # per playlist, not per track


def test_an_artist_in_every_daypart_sinks_and_older_playlists_weigh_half():
    recent = [{"artist": "Mark Knopfler", "title": str(i), "run": f"r{i}", "hours_ago": 6 * i} for i in range(8)]
    p = variety.artist_penalties([track("1", "Mark Knopfler", "x")], recent)
    assert p["1"] == -variety.ARTIST_PENALTY_MAX                 # 7 playlists in 2 days: capped, beats any habit
    older = [{"artist": "Beck", "title": "a", "run": "old", "hours_ago": 60}]
    assert variety.artist_penalties([track("2", "Beck", "y")], older)["2"] == -0.3


def test_album_version_is_the_original():
    pool = [track("1", "Seal", "Kiss from a Rose", "Best 1991 - 2004", 1991),
            track("2", "Seal", "Kiss from a Rose (Album Version)", "Seal", 1994),
            track("3", "Seal", "Kiss from a Rose (Acoustic)", "Best 1991 - 2004", 2004)]
    kept, _ = variety.best_versions(pool, {})
    assert [t.rating_key for t in kept] == ["2"]
