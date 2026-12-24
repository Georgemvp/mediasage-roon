"""Playlist generation with library validation."""

import json
import logging
import os
import random
import re
import threading
import time
from collections import Counter
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

from backend.llm_client import get_llm_client
from backend.models import GenerateResponse, Track
from backend.plex_client import PlexQueryError
from backend.config import get_current_media_client
from backend import audio, balance, dayparts, lb_recs, library_cache, listening, runlog, seasons, sonic, taste, variety, weather, widen

logger = logging.getLogger(__name__)


NARRATIVE_ATTEMPTS = 2
NARRATIVE_RETRY_DELAY = 2.0  # seconds; a second request right after generation can hit rate limits


def _get_ci(result: dict, *keys: str) -> str:
    """First non-empty string value among keys, matching keys case-insensitively."""
    lowered = {str(k).lower(): v for k, v in result.items()}
    for key in keys:
        value = lowered.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _fallback_title(user_request: str) -> str:
    """Name the playlist after the request when the AI title isn't available."""
    words = user_request.split()
    title = ""
    for word in words:
        if len(title) + len(word) > 40:
            break
        title = f"{title} {word}".strip()
    return title.title() if title else "Playlist"


def generate_narrative(
    track_selections: list[dict],
    llm_client,
    user_request: str = "",
    calls: list | None = None,
) -> tuple[str, str]:
    """Generate a creative title and narrative for the playlist.

    Args:
        track_selections: List of track dicts with artist, title, album, reason
        llm_client: LLM client instance
        user_request: Original user prompt/request for context
        calls: If given, each LLM response is appended to it, so the caller can count the cost

    Returns:
        Tuple of (playlist_title with date, narrative). If the AI call keeps failing,
        the title is based on user_request and the narrative is empty.
    """
    # Build input for Query 2: track list with reasons
    tracks_with_reasons = "\n".join(
        f"- {sel.get('artist', 'Unknown')} - \"{sel.get('title', 'Unknown')}\": {sel.get('reason', 'Selected for this playlist')}"
        for sel in track_selections[:15]  # Limit to first 15 for context efficiency
    )

    # Include user request for context
    if user_request:
        narrative_prompt = f"User's request: {user_request}\n\nSelected tracks:\n{tracks_with_reasons}"
    else:
        narrative_prompt = f"Selected tracks:\n{tracks_with_reasons}"
    if playlist_language():
        narrative_prompt += f"\n\nWrite the title and the narrative in {playlist_language()}. {language_rules()}"

    date_suffix = datetime.now().strftime("%b %Y")

    for attempt in range(1, NARRATIVE_ATTEMPTS + 1):
        try:
            # Use analysis model for better creative writing quality
            response = llm_client.analyze(narrative_prompt, NARRATIVE_SYSTEM)
            if calls is not None:
                calls.append(response)
            result = llm_client.parse_json_response(response)

            # Handle array-wrapped responses (some LLMs wrap in [])
            if isinstance(result, list) and result:
                result = result[0]
            if not isinstance(result, dict):
                raise ValueError(f"expected a JSON object, got {type(result).__name__}")

            raw_title = _get_ci(result, "title", "name", "playlist_title", "playlist_name")
            narrative = _get_ci(result, "narrative", "description", "text", "content", "story")
            if not raw_title:
                raise ValueError(f"no title in response (keys: {list(result.keys())})")
            if not narrative:
                logger.warning("Narrative missing from response. Keys: %s", list(result.keys()))
            return f"{raw_title} - {date_suffix}", narrative

        except Exception as e:
            logger.warning("Narrative generation failed (attempt %d of %d): %s", attempt, NARRATIVE_ATTEMPTS, e)
            if attempt < NARRATIVE_ATTEMPTS:
                time.sleep(NARRATIVE_RETRY_DELAY)

    return f"{_fallback_title(user_request)} - {date_suffix}", ""


def _cached_track_to_model(cached: dict) -> Track:
    """Convert a cached track dict to a Track model."""
    return Track(
        rating_key=cached["rating_key"],
        title=cached["title"],
        artist=cached["artist"],
        album=cached["album"],
        duration_ms=cached.get("duration_ms") or 0,
        year=cached.get("year"),
        genres=cached.get("genres") or [],
        art_url=f"/api/art/{cached['rating_key']}",
        user_rating=cached.get("user_rating"),
    )


def _get_tracks_from_cache_or_plex(
    plex_client,
    genres: list[str] | None,
    decades: list[str] | None,
    exclude_live: bool,
    min_rating: int,
    max_tracks_to_ai: int,
    artists: list[str] | None = None,
    exclude_artists: list[str] | None = None,
    include_untagged: bool = False,
) -> list[Track]:
    """Get tracks from cache if available, otherwise from the media server.

    Returns:
        List of Track objects
    """
    has_filters = genres or include_untagged or decades or min_rating > 0 or artists or exclude_artists
    effective_limit = max_tracks_to_ai if max_tracks_to_ai > 0 else 2000

    # Try cache first
    if library_cache.has_cached_tracks():
        logger.info("Using cached tracks for generation")
        cached_tracks = library_cache.get_tracks_by_filters(
            genres=genres,
            decades=decades,
            min_rating=min_rating,
            exclude_live=exclude_live,
            limit=effective_limit,
            artists=artists,
            exclude_artists=exclude_artists,
            include_untagged=include_untagged,
        )
        return [_cached_track_to_model(t) for t in cached_tracks]

    logger.info("Cache empty, fetching from the media server")
    if not has_filters:
        return plex_client.get_random_tracks(
            count=effective_limit,
            exclude_live=exclude_live,
        )

    # The servers can't filter by artist, so fetch everything else that matches, then narrow
    by_artist = artists or exclude_artists
    tracks = plex_client.get_tracks_by_filters(
        genres=genres,
        decades=decades,
        exclude_live=exclude_live,
        min_rating=min_rating,
        limit=0 if by_artist else effective_limit,
    )
    if by_artist:
        include = {a.lower() for a in artists or []}
        exclude = {a.lower() for a in exclude_artists or []}
        tracks = [
            t for t in tracks
            if (not include or t.artist.lower() in include) and t.artist.lower() not in exclude
        ]
        if len(tracks) > effective_limit:
            tracks = random.sample(tracks, effective_limit)
    return tracks


HABIT_BONUS = 0.4    # artists you often play at this moment (was 0.75: the same ones came back every daypart)
TASTE_MIN = 8        # tracks played to the end before their sound counts as taste
TASTE_BONUS = 0.4    # at most; the mood match (1 per mood, model bonus) stays leading
# How much a track's place in your taste counts among those that fit the request: +1.2 when it is close, down to -1.2
# for the furthest. (At a 0.5 bonus for the top 5,000 it was lost in the tie-break noise.)
TASTE_WEIGHT = 1.2
# From this place on every track is equally close: taste keeps out what does not suit you, it does not chase the very
# closest. Without this ceiling the mixes narrowed to the same 1980s hits (147 -> 130 different artists in 8 mixes).
TASTE_CLOSE = 0.8
TASTE_FAR = 0.45
TASTE_SAY = 0.5      # in the final choice: how far your taste may move a pick, against the AI's own order (0-1)
SPARE_PICKS = 0.4    # extra picks asked for, so there is something to choose from
NAMED_ARTIST_MAX = 3   # tracks by an artist the request itself names; others get one
RECENT_HOURS = 36   # tracks any playlist got this recently are left out of the next ones


def generate_playlist_stream(
    prompt: str | None = None,
    seed_track: Track | None = None,
    selected_dimensions: list[str] | None = None,
    additional_notes: str | None = None,
    refinement_answers: list[str | None] | None = None,
    refinement_questions: list[str] | None = None,
    genres: list[str] | None = None,
    decades: list[str] | None = None,
    track_count: int = 25,
    exclude_live: bool = True,
    min_rating: int = 0,
    max_tracks_to_ai: int = 500,
    artists: list[str] | None = None,
    exclude_artists: list[str] | None = None,
    include_untagged: bool = False,
    save_to_history: bool = True,
    avoid_keys: list[str] | None = None,
    seasonal: str = "subtle",
    today=None,
    moment_weekday: int | None = None,
    moment_daypart: str | None = None,
    use_weather: bool = True,
    moment_auto: bool = False,
    now=None,
    energy_arc: str = "auto",
    discovery: bool = False,
    genre_hint: bool = False,
    keep_keys: list[str] | None = None,
    leave_out_keys: list[str] | None = None,
    log_context: dict | None = None,
) -> Generator[str, None, None]:
    """Generate a playlist with streaming progress updates.

    Yields SSE-formatted events with progress updates and final result.
    Scheduled refreshes pass save_to_history=False, and the tracks of the previous run as avoid_keys.
    """
    def emit(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    # Fork addition: every run is logged in full (data/logs/runs.jsonl) so the playlists can be tuned over time
    trace = runlog.Trace(
        **(log_context or {"source": "ui"}),
        request={
            "prompt": prompt, "seed": seed_track.rating_key if seed_track else None,
            "genres": genres or [], "decades": decades or [], "artists": artists or [],
            "exclude_artists": exclude_artists or [], "track_count": track_count, "min_rating": min_rating,
            "max_tracks_to_ai": max_tracks_to_ai, "seasonal": seasonal, "use_weather": use_weather,
            "moment_weekday": moment_weekday, "moment_daypart": moment_daypart, "moment_auto": moment_auto,
            "energy_arc": energy_arc, "avoid": len(avoid_keys or []), "discovery": discovery, "genre_hint": genre_hint,
        },
    )

    def fail(message: str, exc: BaseException | None = None) -> str:
        trace.finish("error", error=message, exc=exc)
        return emit("error", {"message": message})

    try:
        logger.info("Starting playlist generation (streaming)")
        llm_client = get_llm_client()
        media_client = get_current_media_client()

        if not llm_client:
            yield fail("LLM client not initialized")
            return
        if not media_client:
            yield fail("Media server not connected")
            return

        has_filters = genres or include_untagged or decades or min_rating > 0 or artists or exclude_artists

        # Step 1: Fetch tracks from cache or Plex
        using_cache = library_cache.has_cached_tracks()
        if using_cache:
            yield emit("progress", {"step": "fetching", "message": "Loading tracks from cache..."})
        elif not has_filters:
            yield emit("progress", {"step": "fetching", "message": "Sampling random tracks from library..."})
        else:
            yield emit("progress", {"step": "fetching", "message": "Fetching tracks from library..."})

        logger.info("Fetching tracks: genres=%s, decades=%s, min_rating=%s, using_cache=%s",
                    genres, decades, min_rating, using_cache)
        # Fork addition: the date (season, holidays) colours the choice; see backend/seasons.py
        if moment_auto and moment_weekday is None:
            moment_weekday, moment_daypart = dayparts.coming(now)
        day = dayparts.target_day(today or seasons.today(), moment_weekday)
        season_text = seasons.context(day, seasonal)
        # Fork addition: the moment it is for (Friday evening...) and the weather expected then
        moment_text = dayparts.context(moment_weekday, moment_daypart)
        weather_text, weather_now = "", None
        if use_weather:
            try:
                if moment_text:
                    start, end, en = dayparts.DAYPARTS[moment_daypart]
                    # The night after a day falls on the next calendar date
                    weather_day = day + timedelta(days=1) if start == 0 else day
                    weather_text, weather_now = weather.for_moment(
                        weather_day, start, end, f"{dayparts.DAY_EN[moment_weekday]} {en}")
                elif not today:
                    weather_text, weather_now = weather.for_now()
            except Exception as e:
                logger.warning("Weather context failed: %s", e)
        if weather_now:
            yield emit("progress", {"step": "fetching",
                                    "message": f"Weather: {weather_now['en']}, {weather_now['temp']}°C"})

        # Fork addition: rank the pool by Plex moods / sonic neighbours instead of sampling it blindly
        mood_calls: list = []
        wanted_moods: list[str] = []
        track_moods: dict[str, list[str]] = {}
        track_feats: dict[str, dict] = {}
        habit_artists: list[str] = []
        discovery_text = ""
        lb_picked: set[str] = set()   # tracks that got a ListenBrainz recommendation bonus
        scores: dict[str, float] = {}
        places: dict[str, float] = {}     # each track's place in the listener's taste, 0-1 (backend/taste.py)
        track_groups: dict[str, str] = {}  # heard before / known artist / new artist (backend/balance.py)
        arc = audio.arc_for(energy_arc, moment_daypart)
        use_sonic = using_cache and sonic.has_moods()
        trace.stage("context", day=day.isoformat(), weekday=moment_weekday, daypart=moment_daypart, moment=moment_text, weather=weather_text, season=season_text,
                    arc=arc, using_cache=using_cache, sonic=use_sonic)
        pool_info: dict = {}
        ask = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ask")  # two short questions, while the pool loads
        try:
            if use_sonic:
                names_answer = moods_answer = None
                if genre_hint and not artists and not seed_track and not discovery:
                    names_answer = ask.submit(widen.fitting_artists, llm_client, prompt or "")
                if not seed_track:
                    request_text = " ".join(filter(None, [
                        prompt, additional_notes,
                        ", ".join(a for a in (refinement_answers or []) if a),
                        moment_text, weather_text, season_text,
                    ]))
                    moods_answer = ask.submit(sonic.choose_moods, llm_client, request_text, sonic.mood_vocabulary())
                pool = [_cached_track_to_model(t) for t in library_cache.get_tracks_by_filters(
                    genres=genres, decades=decades, min_rating=min_rating, exclude_live=exclude_live,
                    limit=0, artists=artists, exclude_artists=exclude_artists, include_untagged=include_untagged,
                )]
                if discovery:
                    yield emit("progress", {"step": "fetching", "message": "Finding a corner you rarely play..."})
                    from backend import discovery as discovery_mod

                    pool, info, discovery_text = discovery_mod.restrict(pool, remember=not save_to_history)
                    pool_info.update(info)
                scores: dict[str, float] = {}
                if names_answer:
                    yield emit("progress", {"step": "fetching", "message": "Thinking of artists that fit..."})
                    everything = [_cached_track_to_model(t) for t in library_cache.get_tracks_by_filters(
                        genres=[], decades=decades, min_rating=min_rating, exclude_live=exclude_live,
                        limit=0, artists=[], exclude_artists=exclude_artists, include_untagged=include_untagged,
                    )] if genres else pool
                    names, names_response = names_answer.result()
                    if names_response is not None:
                        mood_calls.append(names_response)
                    pool_info["tagged"] = len(pool)
                    pool, fitting = widen.widen(pool, everything, names)
                    scores.update(fitting)
                    pool_info.update(artists_named=len(names), genre_bonus=len(fitting))
                if seed_track:
                    wanted_moods = sonic.moods_for([seed_track.rating_key]).get(seed_track.rating_key, [])
                    scores.update(sonic.seed_neighbour_scores(media_client, seed_track.rating_key))
                else:
                    yield emit("progress", {"step": "fetching", "message": "Matching your request to moods..."})
                    wanted_moods, mood_response = moods_answer.result()
                    if mood_response is not None:
                        mood_calls.append(mood_response)
                mood_hits = sonic.mood_scores(wanted_moods)
                for key, n in mood_hits.items():
                    scores[key] = scores.get(key, 0) + n
                # Fork addition: tracks that *sound* like the mood matches count too (audio analyzer vectors)
                if seed_track:
                    sound_seeds = [seed_track.rating_key]
                else:
                    best = max(mood_hits.values(), default=0)
                    sound_seeds = [k for k, n in mood_hits.items() if n >= max(1, best - 1)][:600]
                sound_bonus: dict[str, float] = {}
                if not seed_track and wanted_moods:
                    tagged_moods = {} if audio.has_cached_mood_model(wanted_moods) else sonic.plex_moods()
                    sound_bonus, model_info = audio.mood_model_scores(wanted_moods, tagged_moods)
                    pool_info.update(model_info)
                if not sound_bonus and len(sound_seeds) >= (1 if seed_track else 5):
                    sound_bonus = audio.similarity_scores(sound_seeds)
                for key, bonus in sound_bonus.items():
                    scores[key] = scores.get(key, 0) + bonus
                pool_info.update(pool=len(pool), moods=wanted_moods, mood_hits=len(mood_hits),
                                 sound_seeds=len(sound_seeds))
                # Favourites (rated 4+ stars) a little higher
                pool_info["favourites"] = sum(1 for t in pool if (t.user_rating or 0) >= 8)
                for t in pool:
                    if (t.user_rating or 0) >= 8:
                        scores[t.rating_key] = scores.get(t.rating_key, 0) + (1.0 if t.user_rating >= 9 else 0.75)
                # What was played / skipped (ListenBrainz), and what is usually played at this moment
                # Taken out by the user: gone for good, unlike `avoid`, which a small pool may fall back on
                gone = set(leave_out_keys or []) - set(keep_keys or [])
                pool = [t for t in pool if t.rating_key not in gone]
                no_vocals_text = " ".join(filter(None, [
                    prompt, additional_notes, ", ".join(a for a in (refinement_answers or []) if a)
                ]))
                no_vocals_requested = audio.wants_no_vocals(no_vocals_text)
                if no_vocals_requested:
                    quiet = audio.without_vocals(t.rating_key for t in pool)
                    if len(quiet) >= track_count:
                        pool = [t for t in pool if t.rating_key in quiet]
                        pool_info["instrumental_only"] = len(pool)
                avoid = set(avoid_keys or [])
                schedule_id = (log_context or {}).get("schedule_id")
                try:
                    listening.sync()
                    played, leave_out = listening.feedback(schedule_id=schedule_id)
                    for key, delta in played.items():
                        if key in scores or delta < 0:
                            scores[key] = scores.get(key, 0) + delta
                    avoid |= leave_out
                    pool_info.update(feedback_scored=len(played), feedback_down=sum(1 for d in played.values() if d < 0),
                                     left_out=len(leave_out))
                    # Taste: every track that fits moves up or down with its place in what you play
                    places, taste_info = taste.ranks()
                    pool_info.update(taste_info)
                    for key, place in places.items():
                        if scores.get(key, 0) > 0:
                            scores[key] += TASTE_WEIGHT * (2 * _closeness(place) - 1)
                    taste_bonus: dict[str, float] = {}
                    if not places:
                        seeds = list(listening.roon_completed())
                        if len(seeds) >= TASTE_MIN:
                            taste_bonus = audio.similarity_scores(seeds, bonus=TASTE_BONUS)
                            pool_info["taste_seeds"] = len(seeds)
                    for key, bonus in taste_bonus.items():
                        if key in scores or bonus < 0:
                            scores[key] = scores.get(key, 0) + bonus
                    # Read cached ListenBrainz recommendations without blocking SSE (refresh runs in background)
                    if not lb_recs.has_fetched():
                        threading.Thread(target=lb_recs.refresh, name="lb-recs-bg", daemon=True).start()
                    recommended = 0
                    for key, bonus in lb_recs.bonuses().items():
                        if scores.get(key, 0) > 0:
                            scores[key] += bonus
                            lb_picked.add(key)
                            recommended += 1
                    pool_info["lb_recommended"] = recommended
                    # Only without a taste model: checked over 11 fortnights, a preference per daypart predicted
                    # nothing beyond the overall taste, it just brought the same few artists back every day
                    habit_artists = [] if places else listening.moment_artists(moment_weekday, moment_daypart)
                    if habit_artists:
                        habits = {a.lower() for a in habit_artists}
                        for t in pool:
                            if t.artist.lower() in habits:
                                scores[t.rating_key] = scores.get(t.rating_key, 0) + HABIT_BONUS
                except Exception as e:
                    logger.warning("Listening feedback failed: %s", e)
                    pool_info["feedback_error"] = str(e)[:200]
                limit = max_tracks_to_ai if max_tracks_to_ai > 0 else 2000
                # One version per song (the album original), and the song's earliest year
                avoided_songs = {variety.song_key(t.artist, t.title) for t in pool if t.rating_key in avoid}
                pool, dropped = variety.best_versions(pool, scores)
                avoid |= {t.rating_key for t in pool if variety.song_key(t.artist, t.title) in avoided_songs}
                pool_info["versions_dropped"] = dropped
                # What the other playlists already played today: not again, in any version (unless asked for by
                # artist, or the pool is too small to spare them); their artists count a little less
                if not artists:
                    recent_runs = runlog.recent_tracks(variety.MEMORY_DAYS * 24)
                    recent = variety.songs_to_skip(pool, recent_runs, (log_context or {}).get("schedule_id"), avoid,
                                                   2 * min(limit, len(pool)) // 3, RECENT_HOURS)
                    avoid |= recent
                    pool_info["recent_avoided"] = len(recent)
                    penalties = variety.artist_penalties(
                        pool, [t for t in recent_runs if t["hours_ago"] <= variety.ARTIST_DAYS * 24], RECENT_HOURS)
                    for key, p in penalties.items():
                        scores[key] = scores.get(key, 0) + p
                    pool_info["artist_penalised"] = len(penalties)
                filtered_tracks = sonic.rank_pool(pool, scores, limit, avoid=avoid,
                                                  explore_weights={k: _closeness(p) ** 3 for k, p in places.items()})
                in_pool = {t.rating_key for t in filtered_tracks}
                seasonal_extra = [t for t in seasons.keyword_tracks(pool, day, seasonal)
                                  if t.rating_key not in in_pool and t.rating_key not in avoid]
                if seasonal_extra:
                    # Keep total prompt size within limit by trimming tail if needed
                    if limit > 0 and len(filtered_tracks) + len(seasonal_extra) > limit:
                        keep_n = max(track_count * 2, limit - len(seasonal_extra))
                        filtered_tracks = filtered_tracks[:keep_n] + seasonal_extra
                    else:
                        filtered_tracks = filtered_tracks + seasonal_extra
                    logger.info("Seasonal: %d extra tracks named after the moment", len(seasonal_extra))
                track_moods = sonic.moods_for(t.rating_key for t in filtered_tracks)
                track_feats = audio.features_for(t.rating_key for t in filtered_tracks)
                try:
                    track_groups = balance.groups(filtered_tracks)
                except Exception as e:
                    logger.warning("Heard / new per track unavailable: %s", e)
                if places:
                    known = [places[t.rating_key] for t in filtered_tracks if t.rating_key in places]
                    pool_info["taste_place"] = round(sum(known) / len(known), 3) if known else None
                pool_info.update(habit_artists=habit_artists[:12], avoided=len(avoid), scored=len(scores),
                                 seasonal_extra=len(seasonal_extra), analysed=len(track_feats))
                logger.info("Sonic pool: %d of %d tracks, moods=%s, scored=%d, avoided=%d, analysed=%d",
                            len(filtered_tracks), len(pool), wanted_moods, len(scores), len(avoid),
                            len(track_feats))
                if wanted_moods:
                    yield emit("progress", {"step": "fetching",
                                            "message": "Leaning towards: " + ", ".join(wanted_moods).lower()})
            else:
                filtered_tracks = _get_tracks_from_cache_or_plex(
                    plex_client=media_client,
                    genres=genres,
                    decades=decades,
                    exclude_live=exclude_live,
                    min_rating=min_rating,
                    max_tracks_to_ai=max_tracks_to_ai,
                    artists=artists,
                    exclude_artists=exclude_artists,
                    include_untagged=include_untagged,
                )
        except PlexQueryError as e:
            yield fail(f"Plex server error: {e}")
            return
        finally:
            ask.shutdown(wait=False)

        logger.info("Got %d tracks", len(filtered_tracks))
        trace.stage("pool", candidates=len(filtered_tracks), **pool_info)

        if not filtered_tracks:
            yield fail("No tracks match the selected filters. Try broadening your selection.")
            return

        # Step 2: Report track count (sampling already done server-side)
        if has_filters:
            yield emit("progress", {"step": "filtering", "message": f"Using {len(filtered_tracks)} tracks..."})
        else:
            yield emit("progress", {"step": "filtering", "message": f"Using {len(filtered_tracks)} random tracks..."})

        # Step 3: Build track list
        yield emit("progress", {"step": "preparing", "message": f"Preparing {len(filtered_tracks)} tracks for AI..."})

        def track_line(i: int, t: Track) -> str:
            line = f"{i+1}. {t.artist} - {t.title} ({t.album}, {t.year or 'Unknown year'})"
            mood_text = "; ".join(filter(None, [
                sonic.describe(track_moods.get(t.rating_key, []), wanted_moods),
                audio.describe(track_feats.get(t.rating_key)),
                _taste_note(places.get(t.rating_key), track_groups.get(t.rating_key)),
            ]))
            return f"{line} [{mood_text}]" if mood_text else line

        track_list = "\n".join(track_line(i, t) for i, t in enumerate(filtered_tracks))

        # Build the generation prompt
        generation_parts = []

        if prompt:
            generation_parts.append(f"User's request: {prompt}")

        if seed_track:
            generation_parts.append(
                f"Seed track: {seed_track.title} by {seed_track.artist} "
                f"(from {seed_track.album}, {seed_track.year or 'Unknown year'})"
            )
            if selected_dimensions:
                generation_parts.append(f"Explore these dimensions: {', '.join(selected_dimensions)}")

        if artists:
            generation_parts.append(
                f"The user asked for these artists, so every track is by them: {', '.join(artists)}"
            )

        if additional_notes:
            generation_parts.append(f"Additional notes: {additional_notes}")

        if refinement_answers:
            answered = [a for a in refinement_answers if a]
            if answered:
                generation_parts.append(f"User preferences: {', '.join(answered)}")

        if moment_text:
            generation_parts.append(f"Moment: {moment_text}")
        if weather_text:
            generation_parts.append(weather_text)
        if season_text:
            generation_parts.append(f"Time of year: {season_text}")

        if wanted_moods:
            generation_parts.append(f"Target moods (Plex sonic analysis): {', '.join(wanted_moods)}")
        if arc:
            generation_parts.append(f"Energy shape: {audio.ARCS[arc]}. Pick tracks whose energy covers that range.")
        if discovery_text:
            generation_parts.append(
                "This is a discovery mix: every listed track comes from one corner of the library (by sound) that the "
                f"listener rarely plays and has not played in the past year. What is in that corner: {discovery_text}. "
                "Pick the most rewarding tracks from it, with a few accessible ones as a way in.")
        if habit_artists and not discovery:
            generation_parts.append(
                "Artists the listener often plays at this moment (a hint, not a rule): " + ", ".join(habit_artists))

        # What the listener loves, and what the notes per track mean. A scheduled mix also gets a target for how much
        # is familiar and how much is new; a typed request says itself what it wants
        quota: dict[str, int] | None = None
        if places or track_groups:
            try:
                about = balance.profile_text()
            except Exception as e:
                logger.warning("Listener profile unavailable: %s", e)
                about = ""
            if about:
                generation_parts.append(about)
            generation_parts.append(
                "Each track may end with 'taste close' or 'taste far' (how near it is to what this listener plays; no "
                "note is in between) and whether they 'heard' it before, know the artist but not the song "
                "('unheard'), or have never played the artist ('new artist'). Leave out 'taste far' unless the "
                "request really asks for it. Closer is not better in itself: do not pile up the obvious hits, but "
                "spread your choice over different eras, styles and lesser-known tracks, as this listener does.")
            if track_groups and not save_to_history and not discovery and not artists:
                share = balance.shares()
                quota = balance.quotas(track_count, share)
                pool_info["mix_target"] = {g: round(v, 2) for g, v in share.items()}
                generation_parts.append(
                    f"Aim for about {quota[balance.HEARD]} heard, {quota[balance.ARTIST]} unheard and "
                    f"{quota[balance.NEW]} new-artist tracks out of {track_count}.")

        # Scheduled mixes (no artists asked for): one track per artist, so a mix isn't half a few names
        # A free request too, except for artists it names itself ("in the style of Dire Straits")
        one_per_artist = not artists and (not save_to_history or genre_hint)
        named_in_prompt = f" {re.sub(r'[^a-z0-9]+', ' ', (prompt or '').lower()).strip()} " if genre_hint else ""
        if one_per_artist:
            generation_parts.append("Pick at most one track per artist" + (
                f", or up to {NAMED_ARTIST_MAX} by an artist the request names." if genre_hint else "."))
        if use_sonic and no_vocals_requested and "instrumental_only" not in pool_info:
            generation_parts.append("CRITICAL: Only pick instrumental tracks with NO vocals or singing.")
        if lb_picked and use_sonic:
            lb_names = [f"{t.artist} - {t.title}" for t in filtered_tracks if t.rating_key in lb_picked][:10]
            if lb_names:
                generation_parts.append(
                    "Tracks recommended for this listener (use only if they truly fit the mood): " + "; ".join(lb_names))

        kept = [_cached_track_to_model(t) for t in library_cache.get_tracks_by_keys(keep_keys or [])][:track_count - 1]
        if kept:
            generation_parts.append(
                "The listener keeps these tracks from the previous version. Do not pick them again; choose the rest so "
                "it fits the request and sits well next to them:\n"
                + "\n".join(f"- {t.artist} - {t.title}" for t in kept))
        wanted_picks = track_count - len(kept) + max(3, round(track_count * (SPARE_PICKS if places else 0.2)))
        generation_parts.append(
            f"\nSelect {wanted_picks} tracks from this list, best first (the last few are spares in case a pick "
            f"cannot be used). Only tracks from this list exist in the library:\n{track_list}")

        if playlist_language():
            generation_parts.append(f"Write every reason in {playlist_language()}. {language_rules()}")
        generation_prompt = "\n\n".join(generation_parts)

        # Step 4: Call LLM
        yield emit("progress", {"step": "ai_working", "message": "AI is curating your playlist..."})

        logger.info("Calling LLM with prompt length: %d chars", len(generation_prompt))
        response = llm_client.generate(generation_prompt, GENERATION_SYSTEM)
        logger.info("LLM response received: %d input, %d output tokens", response.input_tokens, response.output_tokens)
        trace.stage("llm", prompt_chars=len(generation_prompt), input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens, model=getattr(response, "model", None))

        # Step 5: Parse response
        yield emit("progress", {"step": "parsing", "message": "Parsing AI selections..."})

        track_selections = llm_client.parse_json_response(response)

        if not isinstance(track_selections, list):
            yield fail("LLM returned invalid track selection format")
            return
        # Small models sometimes return plain strings instead of {"artist", "title"} objects
        track_selections = [sel for sel in track_selections if isinstance(sel, dict)]
        if places or quota:
            track_selections = _weigh_by_taste(track_selections, filtered_tracks, places, track_groups, quota)

        # Step 6: Match tracks
        yield emit("progress", {"step": "matching", "message": f"Matching {len(track_selections)} selections to library..."})

        matched_tracks: list[Track] = []
        used_keys: set[str] = set()
        used_songs: set[str] = set()  # fork addition: one version of a song (remaster, alternate take...)
        track_reasons: dict[str, str] = {}

        if seed_track:
            used_keys.add(seed_track.rating_key)

        unmatched: list[str] = []
        duplicates = by_number = 0
        used_artists: Counter = Counter()
        artist_spares: list[tuple[Track, str]] = []  # second tracks by an artist, used only if picks run short
        for track in kept:
            matched_tracks.append(track)
            used_keys.add(track.rating_key)
            used_songs.add(song_key(track))
            used_artists[audio.primary_artist(track.artist)] += 1
        for selection in track_selections:
            if len(matched_tracks) >= track_count:
                break
            track = _pick_track(selection, filtered_tracks, used_keys)
            if track is None:
                unmatched.append(f"{selection.get('artist', '')} - {selection.get('title', '')}")
                continue
            by_number += track is _numbered(selection, filtered_tracks)
            song = song_key(track)
            if song in used_songs:
                duplicates += 1
                continue
            artist_key = audio.primary_artist(track.artist)
            artist_tokens = re.sub(r"[^a-z0-9]+", " ", (track.artist or "").lower()).strip()
            artist_primary_tokens = re.sub(r"[^a-z0-9]+", " ", re.split(r"[;,&]| feat\.? | with ", (track.artist or "").lower())[0]).strip()
            is_named = bool(genre_hint and (
                (artist_primary_tokens and len(artist_primary_tokens) >= 3 and f" {artist_primary_tokens} " in named_in_prompt)
                or (artist_tokens and len(artist_tokens) >= 3 and f" {artist_tokens} " in named_in_prompt)
            ))
            allowed = NAMED_ARTIST_MAX if is_named else 1
            if one_per_artist and used_artists[artist_key] >= allowed:
                artist_spares.append((track, selection.get("reason") or ""))
                used_songs.add(song)
                used_keys.add(track.rating_key)
                continue
            used_artists[artist_key] += 1
            used_songs.add(song)
            matched_tracks.append(track)
            used_keys.add(track.rating_key)
            if selection.get("reason"):
                track_reasons[track.rating_key] = selection["reason"]
        artist_repeats = 0
        for track, reason in artist_spares:
            if len(matched_tracks) >= track_count:
                break
            matched_tracks.append(track)
            artist_repeats += 1
            if reason:
                track_reasons[track.rating_key] = reason

        # Automatic backfill when LLM picks fall short (e.g. model copied "(Album, 1989)" or hallucinated)
        backfilled = 0
        if matched_tracks and len(matched_tracks) < track_count:
            chosen_keys = [t.rating_key for t in matched_tracks]
            sim_bonus = audio.similarity_scores(chosen_keys, top=max(200, len(filtered_tracks)), bonus=1.0) if use_sonic else {}
            candidates = [
                t for t in filtered_tracks
                if t.rating_key not in used_keys and t.rating_key not in (avoid if use_sonic else set())
            ]
            candidates.sort(key=lambda t: (scores.get(t.rating_key, 0.0) + sim_bonus.get(t.rating_key, 0.0)), reverse=True)
            for cand in candidates:
                if len(matched_tracks) >= track_count:
                    break
                sk = song_key(cand)
                ak = audio.primary_artist(cand.artist)
                if sk in used_songs or (one_per_artist and used_artists[ak] >= 1):
                    continue
                used_keys.add(cand.rating_key)
                used_songs.add(sk)
                used_artists[ak] += 1
                matched_tracks.append(cand)
                backfilled += 1
                track_reasons[cand.rating_key] = (
                    "Aanvulling uit dezelfde klankwereld om de lijst compleet te maken."
                    if (playlist_language() or "").lower() == "dutch"
                    else "Added from the same sound pool to complete the playlist."
                )

        trace.stage("match", picks=len(track_selections), matched=len(matched_tracks), wanted=track_count,
                    unmatched=len(unmatched), unmatched_examples=unmatched[:8], by_number=by_number,
                    duplicates=duplicates, artist_skipped=len(artist_spares) - artist_repeats,
                    artist_repeats=artist_repeats, backfilled=backfilled, mix_target=pool_info.get("mix_target"),
                    mix=dict(Counter(track_groups[t.rating_key] for t in matched_tracks if t.rating_key in track_groups)),
                    taste_place=_mean_place(matched_tracks, places),
                    **_pick_ranks(matched_tracks, filtered_tracks, scores))
        if not matched_tracks:
            if track_selections:
                message = (
                    f"None of the AI's {len(track_selections)} picks matched tracks in your library. "
                    "The model probably made up track names; try again, or use a more capable model."
                )
            else:
                message = "The AI didn't pick any tracks. Try again, or rephrase your request."
            yield fail(message)
            return

        # A/B test (fork addition): half of the scheduled runs get an energy line that zigzags around the arc;
        # run_insights compares the skips of both shapes
        wave = not save_to_history and random.random() < 0.5
        keys = [t.rating_key for t in matched_tracks]
        flow_feats = audio.features_for(keys) if use_sonic else {}
        if use_sonic:
            yield emit("progress", {"step": "matching", "message": "Ordering tracks so they flow..."})
            vectors = audio.embedding_distances(keys)
            try:
                distances, hoods = sonic.sonic_map(media_client, keys, light={a for a, _ in vectors})
            except Exception as e:
                logger.warning("Sonic distances failed: %s", e)
                distances, hoods = {}, {}
            flow_moods = sonic.moods_for(keys)
            matched_tracks = sonic.order_by_flow(
                matched_tracks, flow_moods, distances, hoods,
                emb=vectors, feats=flow_feats, arc=arc, wave=audio.WAVE if wave else 0.0,
            )
        else:
            matched_tracks = spread_artists(matched_tracks)
        trace.stage("flow", shape="wave" if wave and arc else "smooth", **_flow_summary(matched_tracks, flow_feats, arc))

        # Step 7: Generate narrative from the ACTUAL matched & ordered tracks (not raw LLM picks)
        yield emit("progress", {"step": "narrative", "message": "Writing playlist narrative..."})

        user_request = prompt or (f"Inspired by {seed_track.title}" if seed_track else "")
        narrative_calls: list = []
        matched_for_narrative = [
            {"artist": t.artist, "title": t.title, "reason": track_reasons.get(t.rating_key, "")}
            for t in matched_tracks
        ]
        playlist_title, narrative = generate_narrative(matched_for_narrative, llm_client, user_request, narrative_calls)
        logger.info("Generated narrative: title='%s', narrative_len=%d", playlist_title, len(narrative))
        trace.stage("narrative", title=playlist_title, chars=len(narrative))

        # Emit narrative event for frontend
        yield emit("narrative", {
            "playlist_title": playlist_title,
            "narrative": narrative,
            "track_reasons": track_reasons,
            "user_request": prompt or "",
        })

        # Step 8: Complete
        logger.info("Track matching complete. Matched %d tracks", len(matched_tracks))
        logger.info("Emitting 'Playlist ready!' progress event")
        yield emit("progress", {"step": "complete", "message": "Playlist ready!"})

        # Track selection plus the narrative call(s)
        calls = [*mood_calls, response, *narrative_calls]
        token_count = sum(call.total_tokens for call in calls)
        estimated_cost = sum(call.estimated_cost() for call in calls)
        logger.info("Building GenerateResponse: tokens=%s, cost=%s", token_count, estimated_cost)

        try:
            result = GenerateResponse(
                tracks=matched_tracks,
                token_count=token_count,
                estimated_cost=estimated_cost,
                playlist_title=playlist_title,
                narrative=narrative,
                track_reasons=track_reasons,
            )
            logger.info("GenerateResponse built successfully with %d tracks", len(result.tracks))
        except Exception as e:
            logger.exception("Failed to build GenerateResponse: %s", e)
            yield fail(f"Failed to build response: {e}")
            return

        # Send tracks in batches to work around iOS Safari dropping large SSE events.
        # Safari Mobile has undocumented buffering limits that can cause large events
        # to be silently dropped. Batching keeps each event small (~2KB).
        tracks_data = [t.model_dump(mode="json") for t in result.tracks]
        batch_size = 5
        for i in range(0, len(tracks_data), batch_size):
            batch = tracks_data[i:i + batch_size]
            logger.info("Emitting track batch %d-%d", i, i + len(batch))
            yield emit("tracks", {"batch": batch, "index": i})

        # Save result to history before emitting the final event
        result_id = None
        try:
            result_type = "seed_playlist" if seed_track else "prompt_playlist"
            # Title: always use the LLM-generated playlist title
            result_title = playlist_title
            # Use first track's rating key for card thumbnail
            first_art_key = matched_tracks[0].rating_key if matched_tracks else None
            # Subtitle: seed playlists show origin track, prompt playlists show prompt + count
            if seed_track:
                result_subtitle = f"From: {seed_track.title} by {seed_track.artist} \u00b7 {len(matched_tracks)} tracks"
            elif prompt:
                result_subtitle = f"{prompt} \u00b7 {len(matched_tracks)} tracks"
            else:
                result_subtitle = f"{len(matched_tracks)} tracks"
            # GenerateRequest fields, kept so a prompt playlist can be regenerated on a schedule
            request = None if seed_track else {
                "prompt": prompt,
                "refinement_answers": refinement_answers,
                "refinement_questions": refinement_questions,
                "genres": genres or [],
                "decades": decades or [],
                "include_untagged": include_untagged,
                "artists": artists or [],
                "exclude_artists": exclude_artists or [],
                "track_count": track_count,
                "exclude_live": exclude_live,
                "min_rating": min_rating,
                "max_tracks_to_ai": max_tracks_to_ai,
                "seasonal": seasonal,
                "moment_weekday": moment_weekday,
                "moment_daypart": moment_daypart,
                "use_weather": use_weather,
                "moment_auto": moment_auto,
                "energy_arc": energy_arc,
                "discovery": discovery,
                "genre_hint": genre_hint,
            }
            if save_to_history:
                result_id = library_cache.save_result(
                    result_type=result_type,
                    title=result_title,
                    prompt=prompt or "",
                    snapshot=result.model_dump(mode="json"),
                    track_count=len(matched_tracks),
                    art_rating_key=first_art_key,
                    subtitle=result_subtitle,
                    request=request,
                )
        except Exception as e:
            logger.warning("Failed to save result: %s", e)

        # Emit small complete event with just metadata
        logger.info("Emitting complete event")
        complete_data = {
            "track_count": len(result.tracks),
            "token_count": result.token_count,
            "estimated_cost": result.estimated_cost,
            "playlist_title": result.playlist_title,
            "narrative": result.narrative,
            "track_reasons": result.track_reasons,
        }
        if moment_text:
            complete_data["moment_label"] = dayparts.label_nl(moment_weekday, moment_daypart).capitalize()
        trace.finish(
            "ok", cost=estimated_cost, tokens=token_count, title=playlist_title,
            tracks=[{"rating_key": t.rating_key, "artist": t.artist, "title": t.title, "year": t.year,
                     "reason": track_reasons.get(t.rating_key, ""),
                     **{k: (flow_feats.get(t.rating_key) or {}).get(k) for k in ("bpm", "bpm_conf", "camelot", "key_conf", "energy")},
                     **({"group": track_groups[t.rating_key]} if t.rating_key in track_groups else {}),
                     **({"taste": round(places[t.rating_key], 2)} if t.rating_key in places else {}),
                     **({"lb": True} if t.rating_key in lb_picked else {})}
                    for t in matched_tracks],
        )
        complete_data["run_id"] = trace.run_id
        if result_id:
            complete_data["result_id"] = result_id
            complete_data["schedulable"] = not seed_track
        yield emit("complete", complete_data)
        logger.info("Complete event emitted successfully")

        # Trailing padding to push complete event through network buffers (iOS Safari fix)
        # SSE comments (lines starting with ':') are ignored by the parser but help flush buffers
        yield ": heartbeat\n\n"

    except Exception as e:
        logger.exception("Error during playlist generation")
        yield fail(str(e), e)


_GROUP_NOTE = {balance.HEARD: "heard", balance.ARTIST: "unheard", balance.NEW: "new artist"}


def _closeness(place: float) -> float:
    """0-1, level from TASTE_CLOSE up."""
    return min(1.0, place / TASTE_CLOSE)


def _taste_note(place: float | None, group: str | None) -> str:
    """"taste close, unheard": what the listener's own history says about a track, for the AI."""
    near = "" if place is None or TASTE_FAR <= place < TASTE_CLOSE else "taste far" if place < TASTE_FAR else "taste close"
    return ", ".join(filter(None, [near, _GROUP_NOTE.get(group or "", "")]))


def _mean_place(tracks: list[Track], places: dict[str, float]) -> float | None:
    known = [places[t.rating_key] for t in tracks if t.rating_key in places]
    return round(sum(known) / len(known), 3) if known else None


def _weigh_by_taste(selections: list[dict], candidates: list[Track], places: dict[str, float],
                    groups: dict[str, str], quota: dict[str, int] | None) -> list[dict]:
    """The AI gives more picks than needed, best first; this decides which make it. Its order and the listener's taste
    count together, and a group (heard / known artist / new artist) that is full waits until the others had their turn.
    Picks that match nothing go first: they are skipped, and counted, anyway."""
    unknown, found = [], []
    for i, selection in enumerate(selections):
        track = _pick_track(selection, candidates, set())
        if track is None:
            unknown.append(selection)
            continue
        value = 1 - i / max(1, len(selections)) + TASTE_SAY * _closeness(places.get(track.rating_key, 0.5))
        found.append((value, selection, groups.get(track.rating_key)))
    found.sort(key=lambda f: -f[0])
    if not quota:
        return unknown + [selection for _, selection, _ in found]
    room = dict(quota)
    first, later = [], []
    for _, selection, group in found:
        if group in room and room[group] <= 0:
            later.append(selection)
        else:
            if group in room:
                room[group] -= 1
            first.append(selection)
    return unknown + first + later


def _pick_ranks(picked: list[Track], candidates: list[Track], scores: dict[str, float]) -> dict:
    """Where the AI's picks sat in the candidate pool, ranked by score (1 = best). Shows whether a smaller pool
    would have held them, and how often the AI took one of the random 'explore' tracks (score 0)."""
    if not scores or not picked:
        return {}
    ranked = sorted(candidates, key=lambda t: -scores.get(t.rating_key, 0.0))
    rank = {t.rating_key: i + 1 for i, t in enumerate(ranked)}
    ranks = sorted(rank[t.rating_key] for t in picked if t.rating_key in rank)
    if not ranks:
        return {}
    return {
        "pick_rank_median": ranks[len(ranks) // 2], "pick_rank_p90": ranks[min(len(ranks) - 1, int(len(ranks) * 0.9))],
        "pick_rank_max": ranks[-1], "picks_in_top_500": sum(1 for r in ranks if r <= 500),
        "picks_in_top_1000": sum(1 for r in ranks if r <= 1000),
        "picks_explore": sum(1 for t in picked if scores.get(t.rating_key, 0.0) <= 0),
        "pool_size": len(candidates),
    }


def _flow_summary(tracks: list[Track], feats: dict[str, dict], arc: str | None) -> dict:
    """How well the final order flows: harmonic steps, tempo jumps and the energy line (for the run log)."""
    steps, jumps = [], []
    unknown_keys = 0  # transitions where a key is not sure enough to judge: not counted as harmonic or clashing
    for a, b in zip(tracks, tracks[1:]):
        fa, fb = feats.get(a.rating_key), feats.get(b.rating_key)
        step = audio.camelot_steps((fa or {}).get("camelot"), (fb or {}).get("camelot"))
        jump = audio.tempo_jump(fa, fb)
        if step is not None and audio.key_sure(fa) and audio.key_sure(fb):
            steps.append(step)
        else:
            unknown_keys += 1
        if jump is not None:
            jumps.append(abs(jump))
    energy = [round(feats[t.rating_key]["energy"], 2) for t in tracks
              if (feats.get(t.rating_key) or {}).get("energy") is not None]
    return {
        "arc": arc, "analysed": sum(1 for t in tracks if t.rating_key in feats),
        "harmonic": sum(1 for x in steps if x <= 1), "clashing": sum(1 for x in steps if x >= 3),
        "keys_unsure": unknown_keys,
        "tempo_jump_mean": round(sum(jumps) / len(jumps), 3) if jumps else None,
        "tempo_jump_max": round(max(jumps), 3) if jumps else None,
        "energy_jump_mean": round(sum(abs(x - y) for x, y in zip(energy, energy[1:])) / (len(energy) - 1), 3)
        if len(energy) > 1 else None,
        "energy_jump_max": round(max(abs(x - y) for x, y in zip(energy, energy[1:])), 2) if len(energy) > 1 else None,
        "energy": energy,
    }


GENERATION_SYSTEM = """You are a music curator creating a playlist from a user's music library.

You will be given:
1. A description of what the user wants (prompt, seed track dimensions, or both)
2. A numbered list of tracks that are available in their library

Your task is to select tracks that best match the user's request. For each track, include a brief reason (1 sentence) explaining why it fits.
The order of the playlist is decided afterwards, so a reason must describe the track itself (its sound, mood, story) and never its place: no "opener", "to close", "after the peak", "first", "last" or "transition".

Guidelines:
- Select tracks that fit the mood, era, style, and other aspects of the request
- Vary the selection - don't pick too many tracks from the same album, or from the same artist unless the user asked for specific artists
- Tracks may end in [brackets] with mood tags and measurements from audio analysis (tempo in bpm,
  low/mid/high energy, dark/bright, acoustic, instrumental). They describe how the track actually sounds:
  trust them over what you assume from the title, especially for unknown artists
- If using a seed track, don't include the seed track itself in the results

Only pick tracks from the numbered list: a track you know but that is not on the list is not in the library.

Return ONLY a JSON array like:
[
  {"n": 412, "artist": "Artist Name", "title": "Track Title", "reason": "Brief explanation of why this track fits."},
  ...
]
where n is the track's number in the list.

No markdown formatting, no explanations - just the JSON array."""


NARRATIVE_SYSTEM = """You are a music connoisseur writing a brief liner note for a playlist.

Given the user's original request and the track selections (with reasons), create:
1. A creative playlist title (2-5 words, evocative, do NOT include any date)
2. A brief narrative (3 sentences, under 400 characters) that:
   - Reflects the mood or theme the user asked for
   - Mentions 3-4 specific songs by name (use single quotes around song names, e.g. 'Skinny Love')

Sound like a passionate music lover. Be concise.
Write the title and narrative in the language of the user's request.

Return ONLY valid JSON:
{"title": "Creative Title Here", "narrative": "Your brief narrative with 'song names' in single quotes..."}

No markdown formatting, no explanations - just the JSON object."""


_VERSION_NOISE = re.compile(r"\s*[\(\[][^\)\]]*[\)\]]|\s+-\s+.*$")


def playlist_language() -> str:
    """Fork addition: PLAYLIST_LANGUAGE (e.g. "Dutch") fixes the language of titles, narratives and reasons;
    unset, the model follows the request (which it does not always do)."""
    return (os.environ.get("PLAYLIST_LANGUAGE") or "").strip()


def language_rules() -> str:
    """Fork addition: the model mixed in foreign or invented words ("perfeitamente", "gentiele") in Dutch text.
    Spell it out: one language, real words, spelling checked."""
    lang = playlist_language()
    return (f"Use only real, correctly spelled {lang} words: no Portuguese, Spanish, Italian or English words mixed in, "
            f"and no invented words. Song titles and artist names stay as they are. Read your text back once and fix any mistake.")


def song_key(track: Track) -> str:
    """Same song regardless of version: title without "(Remastered)", "[Live]", " - 2013 Remaster", and the main artist."""
    from backend.plex_client import simplify_string

    title = _VERSION_NOISE.sub("", track.title or "") or (track.title or "")
    artist = re.split(r"[;,&]| feat\.? | with ", (track.artist or "").lower())[0].strip()
    return f"{simplify_string(artist)}|{simplify_string(title)}"


def spread_artists(tracks: list[Track]) -> list[Track]:
    """Reorder so the same artist never plays twice in a row where that can be avoided (fork addition).

    Keeps the AI's order otherwise: each slot takes the earliest remaining track by a different artist.
    """
    def key(t: Track) -> str:
        return re.split(r"[;,&]| feat\.? | with ", (t.artist or "").lower())[0].strip()

    remaining, ordered = list(tracks), []
    while remaining:
        pick = next((i for i, t in enumerate(remaining) if not ordered or key(t) != key(ordered[-1])), 0)
        ordered.append(remaining.pop(pick))
    return ordered


_PROMPT_SUFFIX = re.compile(r"\s*\([^()]*,\s*(?:\d{4}|unknown\s+year)\)\s*$", re.IGNORECASE)


def _clean_llm_title(title: str) -> str:
    """Strip '(Album Name, 1989)' suffixes that models occasionally copy verbatim from the candidate list."""
    return _PROMPT_SUFFIX.sub("", str(title or "")).strip()


def _numbered(selection: dict, candidates: list[Track]) -> Track | None:
    """The candidate the AI referred to by its list number, verifying title AND artist roughly agree."""
    from rapidfuzz import fuzz
    from backend.plex_client import simplify_string

    try:
        n = int(selection.get("n"))
    except (TypeError, ValueError):
        return None
    if not 1 <= n <= len(candidates):
        return None
    track = candidates[n - 1]
    title = _clean_llm_title(selection.get("title") or "")
    if title and fuzz.ratio(simplify_string(title), simplify_string(track.title)) < 60:
        return None
    artist = str(selection.get("artist") or "").strip()
    if artist and fuzz.partial_ratio(simplify_string(artist), simplify_string(track.artist)) < 55:
        return None
    return track


def _pick_track(selection: dict, candidates: list[Track], used: set[str]) -> Track | None:
    """A pick: by list number first, then by artist and title."""
    track = _numbered(selection, candidates)
    if track is not None and track.rating_key not in used:
        return track
    artist, title = str(selection.get("artist", "")), _clean_llm_title(selection.get("title", ""))
    return next((t for t in candidates if t.rating_key not in used and _tracks_match(artist, title, t)), None)


def _tracks_match(llm_artist: str, llm_title: str, library_track: Track) -> bool:
    """Check if LLM selection matches a library track.

    Uses fuzzy matching to handle slight variations in naming.
    """
    from rapidfuzz import fuzz
    from backend.plex_client import simplify_string, normalize_artist, FUZZ_THRESHOLD

    # Compare titles (after stripping any copied "(Album, Year)" suffix)
    simplified_llm_title = simplify_string(_clean_llm_title(llm_title))
    simplified_lib_title = simplify_string(library_track.title)

    if fuzz.ratio(simplified_llm_title, simplified_lib_title) < FUZZ_THRESHOLD:
        return False

    # Compare artists (with variations)
    for artist_variant in normalize_artist(llm_artist):
        simplified_artist = simplify_string(artist_variant)
        simplified_lib_artist = simplify_string(library_track.artist)
        if fuzz.ratio(simplified_artist, simplified_lib_artist) >= FUZZ_THRESHOLD:
            return True

    return False
