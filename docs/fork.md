# What this fork does, in detail

The [README](../README.md) has the short version. This page says how each part works, which file it lives in and
what was measured. Everything here is an addition to [ecwilsonaz/mediasage](https://github.com/ecwilsonaz/mediasage);
without the settings or data a part needs, the app falls back to upstream behaviour.

- [Roon](#roon)
- [Choosing the candidates](#choosing-the-candidates)
- [Learning your taste](#learning-your-taste)
- [Listening feedback](#listening-feedback)
- [Mixes that fit the moment](#mixes-that-fit-the-moment)
- [Journey and discovery mix](#journey-and-discovery-mix)
- [Audio analysis](#audio-analysis)
- [Order and energy](#order-and-energy)
- [Schedules](#schedules)
- [Interface](#interface)
- [Logs and measuring](#logs-and-measuring)

## Roon

**Playlists** (`backend/roon_export.py`): every playlist saved to (or refreshed in) Plex is also written as an M3U8
into a Roon watched folder (`ROON_PLAYLIST_DIR`), so scheduled playlists show up in Roon too.

**Playback** (`backend/roon_control.py`): MediaSage registers as a Roon extension. Enable it once in Roon under
Settings -> Extensions (`ROON_CORE_HOST`, `ROON_CORE_PORT`; `ROON_CONTROL=off` turns it off). The bar at the top shows
what is playing, with transport and mute; playlists and albums start on the zone you pick.

**What was played** (`backend/roon_plays.py`): zones are watched live, so plays and skips are exact and don't depend on
scrobbling.

## Choosing the candidates

**Moods** (`backend/sonic.py`, ideas from [MusicSeed](https://musicseed.org/), needs Plex Pass sonic analysis): the
per-track Plex moods are cached (refreshed about daily, or `POST /api/moods/sync`). The AI first maps a request to the
library's own mood tags, and the candidate pool is ranked by them (25% random for discovery) instead of sampled
blindly. The AI sees each candidate's moods, and a seed track's sonic neighbours (`/nearest`) are favoured.

**Wider than the genre** (`backend/widen.py`): the AI also names artists that fit. Their tracks always join the pool with a
head start, and when fewer than 500 tracks carry the guessed genres, every track in those decades may take part. In a
blind comparison (three to five requests, three rounds, judged by a larger model) this scored 92 against 82 for the
genre filter alone. `genre_hint: true` on a generate request says the genres were guessed from the prompt. Without
genre groups, prompt analysis offers the 30 *most used* genres instead of the first 30 alphabetically.

**No vocals**: "zonder zang", "instrumentaal" or "no vocals" in a request keeps only tracks that measure as instrumental
(0.55 or more; Paul Desmond scores 0.56-0.85, Nat King Cole and Queen stay below 0.5).

**No repeats** (`backend/variety.py`):
- a playlist does not get its own songs again for 14 days, a scheduled one not those of any other playlist either
- nothing you heard in the last 14 days or any playlist had in the last 36 hours, as long as the pool can spare them
- one version per song; the album original wins
- one track per artist, up to three by an artist the request names. Scheduled mixes add a second only when the picks
  fall short (`match.artist_repeats` in the run log)
- artists played in the last 4 days get a penalty that fades

The candidate list holds 2,000 tracks. A smaller one (800) was neither clearly faster nor more varied.

A library sync leaves out tracks Plex marked as deleted (file gone).

## Learning your taste

**Taste model** (`backend/taste.py`, `backend/affinity.py`): learns from ListenBrainz and Roon what you will want to hear.
It combines the sound of a track (a logistic model on the CLAP vectors, once over two years and once over the last
months) with artist, album, genre, era, popularity and how long ago you played them. How much each of those counts is
not set by hand: at every training it goes back to earlier fortnights, looks at what was known then and what you played
next, and learns the weights from that. So it follows your taste as it shifts. Skips and thumbs down count against a
track and its artist. It retrains as new listens come in (at most every 6 hours) and is only used while it predicts the
last three fortnights better than sound alone; otherwise the sound model stays.

Walked back over 22 fortnights of 2026, on one library of 72,700 tracks with sound vectors. The share of what was really
played next that was among the 2,000 best guesses:

| | Sound only | Learned model |
|---|---|---|
| All songs | 11% | 30% |
| Songs never heard before | 9% | 15% (better in 14 of 22) |

`/api/health` -> `taste` has the current check figures and weights.

**What it does with it** (`backend/generator.py`): among the tracks that fit the request, one far from your taste sinks (up
to 1.2) and one close to it rises. The closest fifth of the library all counts the same: taste keeps out what does not
suit you, it does not chase the very closest, because then every mix narrows to the same hits. The random quarter of
the candidates leans towards your taste too. The AI gets a short profile of you, and per track whether it is close or
far and whether you know it. It picks 40% more tracks than needed; its order and your taste together decide which make
it.

Trial of 8 scheduled mixes before and after, same AI model:

| | Before | After |
|---|---|---|
| Tracks from the half furthest from your taste | 8.5% | 1% |
| Songs repeated when asking the same thing twice | 18 | 15 |
| Different artists, of 200 tracks | 147 | 135 |
| Mood match score | 1.78 | 1.53 |
| Cost per mix | $0.024 | $0.029 |

**Familiar and new** (`backend/balance.py`): a scheduled mix aims for a share of songs you heard before (at most 40%), new
songs by artists you know, and artists new to you. It starts from your own listening and corrects itself from what you
sit through and what you skip in the mixes; a playlist nobody started does not count. `GET /api/taste/profile` shows
the profile, the shares and the tally.

**ListenBrainz recommendations** (`backend/lb_recs.py`): once a day the 1000 collaborative-filtering recommendations for
`LISTENBRAINZ_USER` and the latest *Weekly Exploration* playlist are matched to the library. A recommended track that
already fits the request gets a bonus; it never pulls in tracks that don't fit. Status in `/api/health`
(`listening.recommendations`), hits in `pool.lb_recommended`.

Tried and left out, because they predicted nothing extra: preferences per part of the day, what was played earlier the
same day, recently added albums, ListenBrainz similar artists, and a separate model for new songs.

## Listening feedback

`backend/listening.py`, `LISTENBRAINZ_USER`: listens scrobbled to ListenBrainz show which tracks of a generated playlist
were heard and which were skipped (passed over while it played in order, or cut off before half way). Often skipped
tracks stay out, played ones get a small bonus, and tracks played in the last 3 days wait. Listens also match by
MusicBrainz id, and an unmatched listen in a gap makes a skip "uncertain" instead of counting it. The whole history is
fetched once in the background; the regular sync only reads new listens. `GET /api/listening`.

`POST /api/feedback` gives a thumbs up (Plex rating 10) or down (never again in that playlist, removed now).

## Mixes that fit the moment

**Dayparts and weather** (`backend/dayparts.py`, `backend/weather.py`): a request can be *for* a moment (`moment_weekday` +
`moment_daypart` ochtend/middag/avond/nacht, or `moment_auto` for the coming daypart). The AI hears what that moment is
like (Friday evening: the weekend starts; Sunday afternoon: mellow) and the Open-Meteo forecast for it (no key;
`WEATHER_LAT`/`WEATHER_LON`, default De Bilt; `WEATHER=off`).

`POST /api/dayparts/playlist` creates ONE playlist ("Dagdeelmix") that is refilled an hour before every daypart (05, 11,
17, 23 o'clock), so Roon shows a single playlist that always fits the moment.

**Time of year** (`backend/seasons.py`): each generation, and each refresh on the day it runs, tells the AI the date, the
(meteorological) season and nearby occasions on the Dutch calendar (Sinterklaas, Christmas, New Year's Eve, carnival,
Easter, King's Day, ...). `seasonal`: `off`, `subtle` (default; a few seasonal tracks at most) or `strong` (holiday tracks
welcome); the latter two also add library tracks named after the occasion to the pool. `GET /api/seasons/now`.

## Journey and discovery mix

**Musical journey** (`backend/journey.py`, `POST /api/journey/stream` with `start_key`, `end_key`, `track_count`): a playlist
that walks from one track to another through the CLAP sound space. Each step aims at the next point on the great circle
between both tracks and stays close to the previous one; one track per artist and per song. In the UI: the seed track
step, "Or: a musical journey".

**Weekly discovery mix** (`backend/discovery.py`): the library is grouped into 48 sound corners (k-means on the CLAP
vectors). Each week the mix picks a corner you visit rarely (5-50% of the plays its size suggests), nearest to the sound
of what you do play, that didn't overlap a corner of the last weeks; only tracks you haven't played in a year count.
`POST /api/discovery/playlist` creates the playlist "Ontdekkingsmix" (`title`, `weekday` 0-6 = Mon-Sun, default Friday,
`hour` 7, `track_count` 25) with a weekly schedule.

## Audio analysis

`tools/export_analyzer_features.py` turns a RoonSage Analyzer database into `data/analyzer-features.db`
(`AUDIO_FEATURES_DB`), matched to the library by artist + title after every sync (`backend/audio.py`). It adds tempo,
Camelot key, energy, valence and a CLAP sound vector per track. Candidates are described to the AI ("118 bpm, high
energy, bright"), tracks that *sound* like the mood matches join the pool, and the analyzer's descriptive tags (Dreamy,
Driving...) join the mood vocabulary. `POST /api/audio/import` re-reads the file.

The taste model, journey and discovery mix need these vectors.

**Accuracy**, measured on one library: the analyzer's "energy" was the RMS level (r = 0.98 with loudness) and its keys
often swapped major and minor. So `tools/verify_analysis.py` measures every Plex track again with Essentia (on the host,
resumable, folder by folder), and `backend/audio.py` reconciles:
- a tempo counts when two of analyzer, Essentia and Deezer agree or one is sure
- a key counts only when Essentia is sure
- energy is a model on the CLAP vectors trained on Plex moods (cross-validated AUC 0.92), with Essentia cues or arousal
  for tracks without a vector

Quality figures are in `/api/health` (`audio.quality`).

## Order and energy

The final list is ordered so neighbouring tracks sound alike, without tempo jumps, key clashes or the same artist twice
in a row, and follows an energy arc (`energy_arc`: auto = by daypart, build, peak, high, steady, wind_down, none).

**A/B test**: half of the scheduled mixes follow their arc with a zigzag of +/-0.12 (alternating energy, after
[an album sequencing study](https://arxiv.org/abs/2408.04383)), the other half a smooth line. The run log has
`flow.shape` (`wave`/`smooth`); `GET /api/insights` compares the skip rates.

## Schedules

- Rename (Plex + Roon file) or change the prompt, filters, size or season: `PATCH /api/schedules/{id}` with
  `playlist_title` / `request`
- Delete together with the playlist: `DELETE /api/schedules/{id}?delete_playlist=true`
- Refreshes skip the tracks of the last few runs (8 for a daypart mix)
- Refreshed playlists get a cover from their own album art with the moment on it (`backend/covers.py`)
- Each run is kept with its moment, cost, duration, the AI's reason per track and how it was listened to
  (`/api/schedules/{id}/history`, `/tracks`)
- Replacing a playlist keeps the tracks that are in both versions, in the new order (they used to disappear)
- To adjust a playlist, pass `keep_keys` (tracks that stay) and `leave_out_keys` (tracks that must not come back)

## Interface

- **Results**: tempo, key and energy per track, an energy curve, and per track pin, swap, thumbs and reorder
- **Roon bar**: now playing with controls, and "Meer zoals dit" to start a playlist from that track
- **Inzichten**: what the taste model knows about you, what it weighs, and how familiar and new songs do in your mixes
- **Ideas and presets**: suggestions from your listening history, and saved prompts with their filters

The additions are labelled in Dutch. `PLAYLIST_LANGUAGE` (e.g. `Dutch`) fixes the language of titles, narratives and
reasons.

## Logs and measuring

**Run logs** (`backend/runlog.py`, in `data/logs/` or `LOG_DIR`): every generation writes one JSON line to `runs.jsonl` with
its request, moment, weather, energy arc, each stage with timings (pool and moods, listening feedback, LLM tokens,
matched and unmatched picks, transition quality) and the tracks with reason, tempo, key and energy. Lines with
`"test": true` do not count.

| File | One line per |
|---|---|
| `runs.jsonl` | generation |
| `refreshes.jsonl` | scheduled refresh |
| `feedback.jsonl` | listening report of the run a refresh replaces (same `run_id`) |
| `votes.jsonl` | thumb up or down |
| `roon.jsonl` | playlist started on Roon |
| `mediasage.log` | the ordinary log |

`GET /api/logs/{kind}` reads them. `python3 tools/analyse_runs.py` and `GET /api/insights` sum them up: skip rate by
position, energy, tempo, arc and moment, with their n, and only differences that hold up (|z| >= 2).
