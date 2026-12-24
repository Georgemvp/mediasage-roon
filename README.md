# MediaSage for Plex and Jellyfin

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![GHCR](https://img.shields.io/badge/ghcr-ecwilsonaz%2Fmediasage-blue)](https://github.com/ecwilsonaz/mediasage/pkgs/container/mediasage)
[![Python 3.14+](https://img.shields.io/badge/python-3.14+-blue.svg)](https://www.python.org/downloads/)

> **This is a fork** ([Georgemvp/mediasage-roon](https://github.com/Georgemvp/mediasage-roon)) of
> [ecwilsonaz/mediasage](https://github.com/ecwilsonaz/mediasage) that adds:
> - **Roon**: every playlist saved to (or refreshed in) Plex is also written as an M3U8 into a Roon
>   watched folder (`ROON_PLAYLIST_DIR`), so scheduled playlists show up in Roon too. See
>   `backend/roon_export.py`.
> - **Mistral** as a first-class AI provider (`MISTRAL_API_KEY`).
> - Prompt analysis without genre groups offers the 30 *most used* genres instead of the first 30
>   alphabetically, and generated playlists no longer play the same artist twice in a row.
>
> **Sonic-aware generation** (ideas from [MusicSeed](https://musicseed.org/), Plex Pass sonic analysis,
> `backend/sonic.py`): the per-track Plex moods are cached (refreshed about daily, or
> `POST /api/moods/sync`); the AI first maps a request to the library's own mood tags and the candidate
> pool is ranked by them (25% random for discovery) instead of sampled blindly; the AI sees each
> candidate's moods; a seed track's sonic neighbours (`/nearest`) are favoured; scheduled refreshes skip
> the tracks of the previous run; and the final list is ordered so neighbouring tracks sound alike.
> Without Plex moods everything falls back to upstream behaviour.
>
> **Time of year** (`backend/seasons.py`): each generation, and each scheduled refresh on the day it runs,
> tells the AI the date, the (meteorological) season and nearby occasions on the Dutch calendar
> (Sinterklaas, Christmas, New Year's Eve, January, carnival, Easter, King's Day, ...). `seasonal`:
> `off`, `subtle` (default; a few seasonal tracks at most) or `strong` (holiday tracks welcome); the
> latter two also add library tracks named after the occasion to the candidate pool.
>
> **Schedules** can be renamed (Plex + Roon file), have their prompt/filters/size/season changed
> (`PATCH /api/schedules/{id}` with `playlist_title` / `request`), and be deleted together with the
> playlist (`DELETE ...?delete_playlist=true`). `GET /api/seasons/now` shows what the date means today.
>
> **Dayparts and weather** (`backend/dayparts.py`, `backend/weather.py`): a request can be *for* a moment
> (`moment_weekday` + `moment_daypart` ochtend/middag/avond/nacht, or `moment_auto` for the coming daypart);
> the AI hears what that moment is like (Friday evening: the weekend starts; Sunday afternoon: mellow...) and
> the Open-Meteo forecast for it (no key; `WEATHER_LAT`/`WEATHER_LON`, default De Bilt; `WEATHER=off`).
> `POST /api/dayparts/playlist` creates ONE playlist ("Dagdeelmix") with the schedule frequency `dayparts`:
> it is refilled an hour before every daypart (05, 11, 17, 23 o'clock), so Roon shows a single playlist that
> always fits the moment. `GET /api/dayparts` shows the current and coming daypart.
>
> **Audio analysis** (`backend/audio.py`): `tools/export_analyzer_features.py` turns a RoonSage Analyzer
> database into `data/analyzer-features.db` (`AUDIO_FEATURES_DB`), matched to the library by artist + title
> after every sync. It adds tempo, Camelot key, energy, valence and a CLAP sound vector per track: candidates
> are described to the AI ("118 bpm, high energy, bright"), tracks that *sound* like the mood matches join the
> pool, the analyzer's descriptive tags (Dreamy, Driving...) join the mood vocabulary, and the final order
> avoids tempo jumps and key clashes and follows an energy arc (`energy_arc`: auto = by daypart, build, peak,
> high, steady, wind_down, none). `POST /api/audio/import` re-reads the file.
>
> **Listening feedback** (`backend/listening.py`, `LISTENBRAINZ_USER`): listens scrobbled to ListenBrainz
> show which tracks of a generated playlist were heard and which were skipped (passed over while it played in
> order, or cut off before half way). Often skipped tracks stay out, played ones get a small bonus, tracks
> played in the last 3 days wait, and the artists usually played at a weekday + daypart are a hint for that
> moment. Refreshes also stay away from the last few runs (8 for a daypart mix). `GET /api/listening`.
>
> **Insight and control**: each run is kept with its moment, cost, duration, the AI's reason per track and how
> it was listened to (`GET /api/schedules/{id}/history`, `/tracks`); `POST /api/feedback` gives a thumbs up
> (Plex rating 10) or down (never again in that playlist, removed now); `GET /api/listening/week` summarises the
> week. Refreshed playlists get a cover from their own album art with the moment on it (`backend/covers.py`).
> `genre_hint: true` on a generate request says the genres were guessed from the prompt. The AI then also names artists that
> fit; their tracks always join the pool with a head start, and when fewer than 500 tracks carry the guessed genres every
> track in those decades may take part (`backend/widen.py`). In a blind comparison (three to five requests, three rounds,
> judged by a larger model) this scored 92 against 82 for the genre filter alone. One track per artist, up to three by an
> artist the request names.
>
> **No vocals:** "zonder zang", "instrumentaal" or "no vocals" in a request keeps only tracks that measure as instrumental
> (0.55 or more; Paul Desmond scores 0.56-0.85, Nat King Cole and Queen stay below 0.5).
>
> **No repeats:** a playlist does not get its own songs again for 14 days, a scheduled one not those of any other playlist
> either (`variety.songs_to_skip`), nor anything you heard
> in the last 14 days or any playlist had in the last 36 hours, as long as the pool can spare them. A smaller candidate list
> (800 instead of 2000) was neither clearly faster nor more varied, so 2000 stays. Run-log lines with `"test": true` do not count.
>
> Replacing a playlist keeps the tracks that are
> in both versions, in the new order (they used to disappear).
>
> To adjust a playlist, pass `keep_keys` (tracks that stay) and `leave_out_keys` (tracks that must not come back).
>
> `PLAYLIST_LANGUAGE` (e.g. `Dutch`) fixes the language of titles, narratives and reasons. With Roon,
> MediaSage registers as an extension (enable once in Roon: Settings -> Extensions; `ROON_CORE_HOST`,
> `ROON_CORE_PORT`, `ROON_CONTROL=off`) and `POST /api/roon/play` starts a playlist on a zone.
>
> **Accurate analysis** (measured on this library): the analyzer's "energy" was the RMS level (r = 0.98 with
> loudness) and its keys often swapped major and minor. Now `tools/verify_analysis.py` measures every Plex track
> again with Essentia (tempo + confidence, key + strength, loudness-independent energy cues; on the host, resumable,
> folder by folder, nightly for new files via MacStatus), and `backend/audio.py` reconciles: a tempo counts when two
> of analyzer/Essentia/Deezer agree or one is sure; a key only when Essentia is sure; energy is a model on the CLAP
> vectors trained on Plex moods (cross-validated AUC 0.92), with Essentia cues or arousal for tracks without a
> vector. Quality figures are in `/api/health` (`audio.quality`). Roon plays are watched live
> (`backend/roon_plays.py`) for exact skips; ListenBrainz listens also match by MusicBrainz id, and an unmatched
> listen in a gap makes a skip "uncertain" instead of counting it. `GET /api/insights` (and
> `tools/analyse_runs.py`) report skip rates with their n and only differences that hold up (|z| >= 2).
>
> **Run logs** (`backend/runlog.py`, in `data/logs/` or `LOG_DIR`): every generation writes one JSON line to
> `runs.jsonl` with its request, moment, weather, energy arc, each stage with timings (pool and moods, listening
> feedback, LLM tokens, matched and unmatched picks, transition quality) and the tracks with reason, tempo, key
> and energy. `refreshes.jsonl` has one line per scheduled refresh, `feedback.jsonl` the listening report of the
> run it replaces (same `run_id`), `votes.jsonl` and `roon.jsonl` the thumbs and plays; the ordinary log goes to
> `mediasage.log`. `GET /api/logs/{kind}` reads them; `python3 tools/analyse_runs.py` sums them up (skip rate
> by position, energy, tempo, arc and moment; slow stages; unmatched AI picks) to see what to tune next.
>
> **Variety**: one version per song (the album original wins), tracks another playlist got in the last 36 hours
> stay out, a daypart mix doesn't repeat its own tracks for a week, artists played in the last 4 days get a
> penalty that fades, and scheduled mixes take at most one track per artist (a second only when the picks fall
> short; `match.artist_repeats` in the run log). The habit hint for a weekday + daypart (0.4) only plays without a
> taste model: it predicted nothing beyond the overall taste.
> A library sync leaves out tracks Plex marked as deleted (file gone).
>
> **Taste model** (`backend/taste.py`, `backend/affinity.py`): learns from ListenBrainz and Roon what you will want to
> hear. It combines the sound of a track (a logistic model on the CLAP vectors, once over two years and once over the
> last months) with artist, album, genre, era, popularity and how long ago you played them. How much each of those
> counts is not set by hand: at every training it goes back to earlier fortnights, looks at what was known then and
> what you played next, and learns the weights from that. So it follows your taste as it shifts. Skips and thumbs
> down count against a track and its artist. It retrains as new listens come in (at most every 6 hours) and is only
> used while it predicts the last three fortnights better than sound alone; otherwise the sound model stays.
> Walked back over 22 fortnights of 2026: of what was really played next, 30% was among its 2,000 best guesses out of
> 72,700 tracks (sound only: 11%); of songs never heard before 15% (sound only: 9%). `/api/health` -> `taste` has the current check
> figures and weights.
>
> **What it does with it**: among the tracks that fit the request, a track far from your taste sinks (up to 1.2) and one
> close to it rises. The closest fifth of the library all counts the same: taste keeps out what does not suit you, it
> does not chase the very closest, because then every mix narrows to the same hits. The random quarter of the
> candidates leans towards your taste too. The AI gets a short profile of you, and per track whether it is close or
> far and whether you know it. It picks 40% more tracks than needed; its order and your taste together decide which
> make it. Trial of 8 scheduled mixes before and after, same model: tracks from the half furthest from your taste 8.5% -> 1%, songs
> repeated when asking the same thing twice 18 -> 15, different artists 147 -> 135 of 200, mood match score -14%,
> about $0.005 more per mix.
>
> **Familiar and new** (`backend/balance.py`): a scheduled mix aims for a share of songs you heard before (at most
> 40%), new songs by artists you know, and artists new to you. It starts from your own listening and corrects itself
> from what you sit through and what you skip in the mixes; a playlist nobody started does not count.
> `GET /api/taste/profile` shows the profile, the shares and the tally.
>
> The whole ListenBrainz history is fetched once in the background (`listening.backfill()`; the regular sync only
> reads new listens).
>
> **ListenBrainz recommendations** (`backend/lb_recs.py`): once a day the 1000 collaborative-filtering
> recommendations for `LISTENBRAINZ_USER` and the latest *Weekly Exploration* playlist are matched to the library.
> A recommended track that already fits the request gets a bonus (up to 0.35, Weekly Exploration 0.5); it never
> pulls in tracks that don't fit. Status in `/api/health` (`listening.recommendations`), hits in `pool.lb_recommended`.
>
> **Energy line A/B test**: half of the scheduled mixes follow their energy arc with a zigzag of +/-0.12
> (alternating energy, after [an album sequencing study](https://arxiv.org/abs/2408.04383)), the other half a smooth
> line. The run log has `flow.shape` (`wave`/`smooth`); `GET /api/insights` compares the skip rates per shape and
> for ListenBrainz-recommended tracks.
>
> **Musical journey** (`backend/journey.py`, `POST /api/journey/stream` with `start_key`, `end_key`,
> `track_count`): a playlist that walks from one track to another through the CLAP sound space. Each step aims
> at the next point on the great circle between both tracks and stays close to the previous track; one track per
> artist and per song. In the UI: the seed track step, "Or: a musical journey". Same SSE events as a generation.
>
> **Weekly discovery mix** (`backend/discovery.py`): the library is grouped into 48 sound corners (k-means on
> the CLAP vectors). Each week the mix picks a corner you visit rarely (5-50% of the plays its size suggests),
> nearest to the sound of what you do play, that didn't overlap a corner of the last weeks; only tracks you
> haven't played in a year count. `POST /api/discovery/playlist` creates the playlist "Ontdekkingsmix"
> (`title`, `weekday` 0-6 = Mon-Sun, default Friday, `hour` 7, `track_count` 25) with a weekly schedule; the
> chosen corner is in `pool.discovery_*` of the run log. `GET /api/discovery` shows whether it is being made.

**AI-powered playlists and album recommendations for Plex and Jellyfin—using only music you actually own.**

MediaSage is a self-hosted web app that creates playlists and recommends albums by combining LLM intelligence with your Plex or Jellyfin music library. Every suggestion is guaranteed playable because it only considers music you have.

*Sample Generated Playlist:*
![MediaSage Screenshot](docs/images/screenshot-playlist.png)

*Sample Generated Album Recommendation:*
![MediaSage Screenshot](docs/images/screenshot-album.png)

*Home Screen:*
![MediaSage Screenshot](docs/images/screenshot-home.png)

*Playlist Flow:*
![MediaSage Screenshot](docs/images/screenshot-playlist-start.png)

*Album Flow:*
![MediaSage Screenshot](docs/images/screenshot-album-start.png)

---

## Quick Start

```bash
docker run -d \
  --name mediasage \
  -p 5765:5765 \
  -v mediasage-data:/app/data \
  --restart unless-stopped \
  ghcr.io/ecwilsonaz/mediasage:latest
```

Open **http://localhost:5765** — a setup wizard walks you through connecting Plex or Jellyfin, choosing an AI provider, and syncing your library.

You can also pass credentials as environment variables to skip the wizard. See [Configuration](#configuration) for details.

**Requirements:** Docker, a Plex server with music and a [Plex token](https://support.plex.tv/articles/204059436-finding-an-authentication-token-x-plex-token/) (or a Jellyfin server with music and a Jellyfin API key), and an API key from Google, Anthropic, or OpenAI (or a local model via Ollama).

---

## Contents

- [Why MediaSage?](#why-mediasage)
- [Features](#features)
- [Installation](#installation)
- [Configuration](#configuration)
- [How It Works](#how-it-works)
- [Development](#development)
- [API Reference](#api-reference)

---

## Why MediaSage?

**Plex users with personal music libraries have few good options for AI playlists.**

Plexamp's built-in Sonic Sage used ChatGPT to generate playlists, but it was designed around Tidal streaming. The AI recommended tracks from an unlimited catalog, and Tidal made them playable. The "limit to library" setting just hid results you didn't own—so if you asked for 25 tracks and only 4 existed in your library, you got a 4-track playlist.

When [Tidal integration ended in October 2024](https://forums.plex.tv/t/tidal-integration-with-plex-ending-october-28-2024/885728), Sonic Sage lost its foundation. Generic tools like ChatGPT have the same problem: they recommend from an infinite catalog with no awareness of what you actually own.

**MediaSage inverts the approach:**

| Filter-Last (Sonic Sage, ChatGPT) | Filter-First (MediaSage) |
|-----------------------------------|-------------------------|
| AI recommends from infinite catalog | AI only sees your library |
| Hide missing tracks after | No missing tracks possible |
| Near-empty playlists | Full playlists, every time |

The result: every track in every playlist exists in your library and plays immediately.

---

## Features

### Playlist Generation

Create playlists two ways:

**Describe what you want** — Natural language prompts like:
- "Melancholy 90s alternative for a rainy day"
- "Upbeat instrumental jazz for a dinner party"
- "Late night electronic, nothing too aggressive"

**Start from a song** — Pick a track you love, then explore musical dimensions: mood, era, instrumentation, genre, production style. Select which qualities you want more of.

### Album Recommendations

Describe a mood or moment, answer two quick questions about your preferences, and get a single perfect album to listen to—with an editorial pitch explaining why it fits.

- **Library mode** — recommends albums you own, ready for instant playback
- **Discovery mode** — suggests albums you don't own yet, based on your taste profile
- **Familiarity control** — choose between comfort picks, hidden gems, or rediscoveries
- **Show Me Another** — regenerate without starting over
- Primary recommendation with a full write-up, plus two secondary picks

### Smart Filtering

Before the AI sees anything, you control the pool:
- **Genres** — Select from your library's actual genre tags (for Plex, album, artist and track genres combined, so genres you curate on artists count)
- **Decades** — Filter by era
- **Artists** — Only include, or leave out, specific artists. Ask for "a Radiohead playlist" and the artist filter is filled in for you (matched on album artist, so tracks on "Various Artists" compilations aren't included)
- **Minimum rating** — Only tracks rated 3+, 4+, etc. (Plex only; Jellyfin has no star ratings)
- **Exclude live versions** — Skip concert recordings automatically

Real-time track counts show exactly how your filters narrow results. Your last genre selection is remembered and used as the starting point whenever the AI has no suggestion of its own.

Genre tags that hold several genres in one string ("Rock; Pop") are split on `;` and `,` when the library is synced.

### Smart Genre Grouping

Libraries tagged from several sources can end up with hundreds of genre tags: "Hip-Hop", "Hip Hop" and "Rap/Hip-Hop" side by side, plus things that aren't genres at all ("seen live", "melancholy"). Turn on **Settings → Smart Genre Grouping** and your AI provider sorts the tags into a short list of groups.

- **Off by default.** Settings shows what grouping your library would cost before you turn it on. A Jellyfin library with 200 tags took about 4,500 tokens, under a cent on Gemini 3.8 Flash, and 20 seconds
- **The genre filter gets a grouped view**: one chip per group, which you can expand to pick individual tags. "All tags" switches back to the raw list. Selecting a group selects the tags in it; filtering always works on your original tags, and nothing is changed on your media server
- **Non-genre tags** and **Untagged** tracks are listed separately and left out unless you select them
- **Prompt analysis picks from the groups**, so "mellow jazz" finds every spelling of your jazz tags
- **Later syncs are cheap**: nothing is sent when the tag list hasn't changed, and otherwise only the new tags are, so existing groups stay put. If more than 30% of the tags are new, everything is regrouped
- **Regenerate Genre Groups** in Settings regroups everything from scratch; existing groups may change
- If the AI call fails, or no provider is configured, the previous groups (or the plain tag list) keep working

### Local Library Cache

MediaSage syncs your music library to a local SQLite database. After a one-time sync (about 30 seconds to 2 minutes for 20,000 tracks), all library operations—filtering, counting, sending to AI—happen locally in milliseconds instead of waiting on the media server.

- **Setup wizard** walks you through first-run configuration and sync
- **Footer status** shows track count and last sync time
- **Auto-refresh** re-syncs once the cache is older than the interval in Settings (daily by default; every 6 or 12 hours, weekly, or off)
- **Incremental refresh** (Plex) picks up newly added tracks and tag edits every hour in between, without a full sync. Plays, ratings and deleted tracks are picked up by the next full sync
- **Large libraries** sync in pages (about 10 minutes for ~390,000 tracks); a failed sync never replaces a good cache, and an interrupted one restarts by itself
- **Shrink protection**: an automatic sync that would cut the cache to less than half is treated as a server problem and skipped. If the library really did shrink, refreshing it by hand accepts the smaller library
- **Manual refresh** available anytime, e.g. right after adding music
- **Switching servers** between Plex and Jellyfin, or picking a different music library, re-syncs automatically

### Multi-Provider Support

Bring your own API key—or run locally:

| Provider | Max Tracks | Typical Cost | Best For |
|----------|------------|--------------|----------|
| **Google Gemini** | ~22,000 | $0.03 – $0.25 | Large libraries, lowest cost |
| **Anthropic Claude** | ~22,000 | $0.01 – $0.40 | Nuanced recommendations |
| **OpenAI GPT** | ~23,000 | $0.01 – $0.20 | Solid all-around |
| **Ollama** ⚗️ | Varies | Free | Privacy, local inference |
| **Custom** ⚗️ | Configurable | Free | Self-hosted, OpenAI-compatible APIs |

⚗️ *Local LLM support is experimental. [Report issues](https://github.com/ecwilsonaz/mediasage/issues).*

> **Free option:** Google Gemini offers a free API tier that's more than enough for personal use — no credit card required. See the [Gemini free credit guide](docs/gemini-free-credit-guide.md) for setup instructions and details.

Estimated cost displays before you generate. MediaSage auto-detects your provider based on which key you configure, and you can pick each provider's models in Settings.

### Play and Save

- **Play Now** — send tracks directly to any Plex device for instant playback (Plex only)
- **Create** a new playlist, **replace** an existing one, or **append** tracks to one
- Device picker shows all active Plex clients with status indicators
- Duplicate detection when appending to existing playlists
- Preview tracks with album art before saving
- Remove tracks you don't want
- Rename the playlist
- See actual token usage and cost

### Scheduled Refresh

- After saving a playlist made from a prompt, choose **Schedule automatic refreshes** to have MediaSage regenerate it every day or every week at a set hour, replacing its tracks with new picks from the same request and filters
- **Every refresh calls your AI provider and costs what generating the playlist cost.** The dialog shows the cost per refresh and per month before you confirm; local models (Ollama, custom) cost nothing
- Manage schedules under **Settings → Scheduled Playlists**: edit, pause, resume, run now, delete, and see the last result, the next run and the total spent
- A schedule pauses itself after 3 failed runs in a row, and a failed run waits for its next slot instead of retrying
- Runs missed while MediaSage was stopped happen once when it starts again
- Refreshes don't appear in the history; on Plex the playlist's description is updated with the new curator note (Jellyfin playlists have no description)
- Playlists made from a seed track can't be scheduled yet

MediaSage has no login, so anyone who can reach it can create a schedule that spends your AI credit. Keep it on a trusted network.

---

## Installation

### Docker Compose (Recommended)

```bash
mkdir mediasage && cd mediasage
curl -O https://raw.githubusercontent.com/ecwilsonaz/mediasage/main/docker-compose.yml
curl -O https://raw.githubusercontent.com/ecwilsonaz/mediasage/main/.env.example
mv .env.example .env
```

Start it and open **http://localhost:5765** to run the setup wizard:

```bash
docker compose up -d
```

`.env` is optional. To manage some settings there instead of in the UI, uncomment them in `.env`, for example:

```bash
PLEX_URL=http://your-plex-server:32400
PLEX_TOKEN=your-plex-token
GEMINI_API_KEY=your-gemini-key
# Or for Jellyfin: JELLYFIN_URL, JELLYFIN_TOKEN
```

### NAS Platforms

<details>
<summary><strong>Synology (Container Manager)</strong></summary>

**GUI:**
1. **Container Manager** → **Registry** → Search `ghcr.io/ecwilsonaz/mediasage`
2. Download `latest` tag
3. **Container** → **Create**
4. Port: 5765 → 5765
5. Volume: a folder such as `/docker/mediasage/data` → `/app/data`
6. Start it, open port 5765 and complete the setup wizard

**Docker Compose:**
```bash
mkdir -p /volume1/docker/mediasage && cd /volume1/docker/mediasage
curl -O https://raw.githubusercontent.com/ecwilsonaz/mediasage/main/docker-compose.yml
curl -O https://raw.githubusercontent.com/ecwilsonaz/mediasage/main/.env.example
mv .env.example .env && nano .env
```
Then in **Container Manager** → **Project** → **Create**, point to `/volume1/docker/mediasage`.

**No Docker?** Some Synology models (especially ARM-based units) don't support Docker/Container Manager. See [Bare Metal](#bare-metal-no-docker) below for running MediaSage directly with Python.

</details>

<details>
<summary><strong>Unraid</strong></summary>

A submission-ready Community Apps template is included at
[`unraid/mediasage.xml`](unraid/mediasage.xml). Until MediaSage is listed in
Community Apps, install it through **Docker → Add Container**:

1. Repository: `ghcr.io/ecwilsonaz/mediasage:latest`
2. Port: 5765 → 5765
3. App data: `/mnt/user/appdata/mediasage` → `/app/data`
4. Open the WebUI and complete the setup wizard

The template runs the container as Unraid's standard `nobody:users` account
(`99:100`) so Docker-created appdata is writable.

Maintainers can publish the template by submitting this repository through the
[Unraid Community Apps portal](https://ca.unraid.net/submit). The portal still
requires repository-owner review even when the XML is already present.

</details>

<details>
<summary><strong>TrueNAS SCALE</strong></summary>

1. **Apps** → **Discover Apps** → **Custom App**
2. Image: `ghcr.io/ecwilsonaz/mediasage`, Tag: `latest`
3. Port: 5765
4. Storage: a host path or volume mounted at `/app/data` (settings and the library cache live here)
5. Start it, open port 5765 and complete the setup wizard

</details>

<details>
<summary><strong>Portainer</strong></summary>

**Stacks** → **Add Stack**:

```yaml
services:
  mediasage:
    image: ghcr.io/ecwilsonaz/mediasage:latest
    ports:
      - "5765:5765"
    volumes:
      - ./data:/app/data
    restart: unless-stopped
```

</details>

### Bare Metal (No Docker)

Docker isn't required. MediaSage is Python + FastAPI with no native dependencies, so it runs on any machine with Python 3.11+ — including ARM-based Synology NAS models, Raspberry Pis, or any Linux/macOS/Windows box.

```bash
git clone https://github.com/ecwilsonaz/mediasage.git
cd mediasage
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Start the server, then complete the setup wizard in your browser:

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 5765
```

Access at **http://your-machine-ip:5765**.

<details>
<summary><strong>Running as a background service (systemd)</strong></summary>

To keep MediaSage running after you close your terminal, create a systemd service:

```ini
# /etc/systemd/system/mediasage.service
[Unit]
Description=MediaSage
After=network.target

[Service]
Type=simple
User=your-user
WorkingDirectory=/path/to/mediasage
EnvironmentFile=/path/to/mediasage/.env
ExecStart=/path/to/mediasage/venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port 5765
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable mediasage
sudo systemctl start mediasage
```

</details>

---

## Configuration

### Settings and Setup Wizard

The usual way to configure MediaSage is the setup wizard on first launch, then the **Settings** page. Settings are saved to `config.user.yaml` in the data directory and persist across restarts, so mount `/app/data` as a volume.

### Environment Variables

Environment variables are optional, for scripted or automated installs. A variable with a value overrides what's saved in Settings, and the matching field in Settings is locked with a note naming the variable. Empty variables are ignored, so the compose file's `PLEX_URL=${PLEX_URL:-}`-style lines are harmless when `.env` leaves them unset.

| Variable | Description |
|----------|-------------|
| `MEDIA_SERVER` | `plex` or `jellyfin`. If unset, Jellyfin is used only when `JELLYFIN_URL` is set and `PLEX_URL` isn't |
| `PLEX_URL` | Plex server URL (e.g., `http://192.168.1.100:32400`) |
| `PLEX_PUBLIC_URL` | Plex URL as reached from browsers and players, if different from `PLEX_URL` (e.g. `PLEX_URL=http://plex:32400` inside Docker, `PLEX_PUBLIC_URL=https://plex.example.com`). Used for "Open in Plex" links and for Play Now on devices that can't reach `PLEX_URL` |
| `PLEX_TOKEN` | [Plex authentication token](https://support.plex.tv/articles/204059436-finding-an-authentication-token-x-plex-token/) |
| `PLEX_MUSIC_LIBRARY` | Plex library name if not "Music" |
| `JELLYFIN_URL` | Jellyfin server URL (e.g., `http://192.168.1.100:8096`) |
| `JELLYFIN_TOKEN` | Jellyfin API key |
| `JELLYFIN_MUSIC_LIBRARY` | Jellyfin library name if not "Music" |
| `GEMINI_API_KEY` | Google Gemini API key |
| `MISTRAL_API_KEY` | Mistral API key |
| `ANTHROPIC_API_KEY` | Anthropic API key |
| `OPENAI_API_KEY` | OpenAI API key |
| `LLM_PROVIDER` | Force provider: `gemini`, `anthropic`, `openai`, `ollama`, `custom` |
| `LLM_MODEL_ANALYSIS` / `LLM_MODEL_GENERATION` | Force the analysis or generation model |
| `LLM_TIMEOUT` | Seconds to wait for an AI response (default: 600). Also in Settings as Request Timeout |
| `LIBRARY_SYNC_HOURS` | Re-sync the library cache once it's this many hours old (default: 24; `0` turns automatic re-syncs off). Also in Settings as Auto-Refresh Library |
| `LIBRARY_INCREMENTAL_MINUTES` | Plex: read only added/changed tracks once the cache is this many minutes old (default: 60; `0` turns it off). Plays, ratings and deleted tracks are picked up by the next full sync |
| `LIBRARY_CHECK_SECONDS` | How often the cache is checked for an empty, interrupted, stale or incremental sync (default: 300; `0` turns the periodic check off, leaving one check at startup) |
| `LIBRARY_RETRY_MINUTES` | Wait this long after a failed sync before trying again (default: 30) |
| `PLEX_TIMEOUT` | Seconds to wait for a Plex request (default: 300) |
| `PLEX_SYNC_PAGE_SIZE` | Tracks per Plex request during a sync (default: 5000) |
| `OLLAMA_URL` | Ollama server URL (default: `http://localhost:11434`) |
| `OLLAMA_CONTEXT_WINDOW` | Override detected context window for Ollama (default: 32768) |
| `CUSTOM_LLM_URL` | Custom OpenAI-compatible API base URL |
| `ROON_PLAYLIST_DIR` | Also write every saved playlist as an M3U8 into this folder (inside a Roon watched folder). Mount it at the same path as on the Plex host |
| `ROON_PATH_FROM` | Optional: path prefix as Plex reports it, rewritten to `ROON_PATH_TO` in the M3U8 |
| `ROON_PATH_TO` | Optional: the same folder as seen from the Roon playlist folder's host |
| `CUSTOM_LLM_API_KEY` | API key for custom provider (if required) |
| `CUSTOM_LLM_MODEL` | Model name for the custom provider, used for analysis and generation |
| `CUSTOM_CONTEXT_WINDOW` | Context window size for custom provider (default: 32768) |

### Jellyfin

Choose **Jellyfin** in the setup wizard or under **Settings → Server Type**, then enter:

- **Server URL**, e.g. `http://192.168.1.100:8096`
- **API key**: create one in Jellyfin under **Dashboard → API Keys**
- **Music library** name (defaults to "Music"; if it isn't found, the first music library is used)

Playlist generation, album recommendations, saving, and replacing or appending to playlists all work as with Plex. A few things differ:

- **No Play Now.** Sending tracks straight to a player is Plex-only, so save a playlist and play it from Jellyfin.
- **No rating filter.** Jellyfin has no star ratings.
- **Genres come from your music's tags**, since Jellyfin's genre index can be empty for music libraries.
- **Playlists** are created as the server's first administrator, since API keys aren't tied to a user. The playlist picker also lists `.m3u` playlists Jellyfin imported from your music folders.

Switching between Plex and Jellyfin re-syncs the library cache automatically.

### Advanced: config.yaml

Mount a config file for additional options:

```yaml
plex:
  music_library: "Music"

llm:
  provider: "gemini"
  model_analysis: "gemini-3.5-flash-lite"
  model_generation: "gemini-3.5-flash-lite"
  smart_generation: false  # true = use smarter model for both (higher quality, ~3-5x cost)

defaults:
  track_count: 25
```

### Model Selection

MediaSage uses a two-model strategy by default:

| Role | Purpose | Models Used |
|------|---------|-------------|
| **Analysis** | Interpret prompts, suggest filters, analyze seed tracks | claude-sonnet-5-5 / gpt-6.1-sol / gemini-3.5-flash-lite |
| **Generation** | Select tracks from filtered list | claude-haiku-5-5 / gpt-6-luna / gemini-3.5-flash-lite |

This balances quality with cost. Choose other models in Settings, or with `LLM_MODEL_ANALYSIS` / `LLM_MODEL_GENERATION` (which override Settings). For Claude, Haiku 5.5 bills a request at five times its base rate once the prompt passes 100,000 tokens (about 3,000 tracks), so sending more tracks than that costs noticeably more. Enable `smart_generation: true` to use the analysis model for everything.

### Local LLM Setup (Experimental)

Run MediaSage with local models for privacy and zero API costs.

<details>
<summary><strong>Ollama</strong></summary>

1. Install [Ollama](https://ollama.ai) and pull a model:
   ```bash
   ollama pull llama3:8b
   ```

2. Configure MediaSage in Settings, or with environment variables:
   ```bash
   LLM_PROVIDER=ollama
   OLLAMA_URL=http://localhost:11434
   ```

3. Select your model in Settings → the context window is auto-detected.

**Recommended models:** `llama3:8b`, `qwen3:8b`, `mistral` — models with 8K+ context work best.

</details>

<details>
<summary><strong>Custom OpenAI-Compatible API</strong></summary>

For LM Studio, text-generation-webui, vLLM, or any OpenAI-compatible service (OpenRouter, Mammouth, etc.):

1. Start your server, or get the service's base URL and API key

2. Configure in the setup wizard or Settings (or with `CUSTOM_LLM_URL`, `CUSTOM_LLM_API_KEY` and `CUSTOM_LLM_MODEL`):
   - **API Base URL:** `http://localhost:5000/v1`
   - **API Key:** If required by your server
   - **Model Name:** The model identifier (required; the service's `/v1/models` lists them)
   - **Context Window:** Your model's context size (Settings only)

</details>

**Note:** Local models are slower and may produce less accurate results than cloud providers. MediaSage waits 10 minutes for a response by default; on slow hardware, raise **Request Timeout** in Settings or send fewer tracks to the AI. Models with larger context windows will support more tracks.

---

## How It Works

MediaSage uses a **filter-first architecture** designed for large libraries (50,000+ tracks):

```
┌─────────────────────────────────────────────────────────────────┐
│  1. ANALYZE                                                      │
│     LLM interprets your prompt → suggests genre/decade filters   │
├─────────────────────────────────────────────────────────────────┤
│  2. FILTER                                                       │
│     Library narrowed to matching tracks                          │
│     "90s Alternative" → 2,000 tracks                             │
├─────────────────────────────────────────────────────────────────┤
│  3. SAMPLE                                                       │
│     If too large for context, randomly sample                    │
│     Fits within model's token limits                             │
├─────────────────────────────────────────────────────────────────┤
│  4. GENERATE                                                     │
│     Filtered track list + prompt sent to LLM                     │
│     LLM selects best matches from available tracks               │
├─────────────────────────────────────────────────────────────────┤
│  5. MATCH                                                        │
│     Fuzzy matching links LLM selections to library               │
│     Handles minor spelling/formatting differences                │
├─────────────────────────────────────────────────────────────────┤
│  6. SAVE                                                         │
│     Playlist created in Plex or Jellyfin                         │
│     Ready in Plexamp, Jellyfin, or any client                    │
└─────────────────────────────────────────────────────────────────┘
```

This ensures every track exists in your library while keeping API costs manageable.

---

## Development

### Local Setup

```bash
git clone https://github.com/ecwilsonaz/mediasage.git
cd mediasage
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

export PLEX_URL=http://your-plex-server:32400
export PLEX_TOKEN=your-plex-token
export GEMINI_API_KEY=your-key

uvicorn backend.main:app --reload --port 5765
```

### Testing

```bash
pytest tests/ -v
ruff check backend tools tests
```

Dependencies are pinned in `requirements.txt`, compiled from `requirements.in`
(`uv pip compile requirements.in -o requirements.txt --python-version=3.14`); check them with
`uvx pip-audit -r requirements.txt`.

### Tech Stack

- **Backend:** Python 3.14, FastAPI, python-plexapi, httpx (Jellyfin REST API), rapidfuzz
- **Frontend:** Vanilla HTML/CSS/JS (no build step)
- **LLM SDKs:** anthropic, openai, google-genai; Mistral through the OpenAI-compatible API (+ Ollama via REST API)
- **Sound vectors and models:** numpy (CLAP vectors from the RoonSage Analyzer, k-means, mood models)
- **Deployment:** Docker

---

## API Reference

Interactive documentation available at `/docs` when running.

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check |
| `/api/config` | GET/POST | Get or update configuration |
| `/api/setup/status` | GET | Onboarding checklist state |
| `/api/setup/validate-plex` | POST | Validate Plex credentials |
| `/api/setup/validate-jellyfin` | POST | Validate Jellyfin credentials |
| `/api/setup/validate-ai` | POST | Validate AI provider credentials |
| `/api/setup/complete` | POST | Mark setup wizard as complete |
| `/api/library/stats` | GET | Library statistics |
| `/api/library/status` | GET | Cache state, track count, sync progress, last attempt/error, incremental watermark, interrupted flag |
| `/api/library/sync` | POST | Trigger background library sync (`?incremental=true`: only added/changed tracks, Plex; `?force=true`: accept a library less than half the size of the cache) |
| `/api/library/search` | GET | Search library tracks |
| `/api/library/artists` | GET | Search library artists (for the artist filter) |
| `/api/analyze/prompt` | POST | Analyze natural language prompt |
| `/api/analyze/track` | POST | Analyze a seed track |
| `/api/filter/preview` | POST | Preview filtered track list |
| `/api/generate/stream` | POST | Stream playlist generation (SSE) |
| `/api/playlist` | POST | Save playlist to Plex or Jellyfin |
| `/api/playlist/update` | POST | Replace or append to a playlist |
| `/api/recommend/albums/preview` | GET/POST | Preview album candidates for filters |
| `/api/genres/groups` | GET | Smart genre groups, non-genre tags, untagged count, last run and cost estimate |
| `/api/genres/groups/regenerate` | POST | Regroup every genre tag from scratch |
| `/api/recommend/analyze-prompt` | POST | Analyze prompt for genre/decade filters |
| `/api/recommend/questions` | POST | Generate clarifying questions |
| `/api/recommend/generate` | POST | Generate album recommendations |
| `/api/recommend/switch-mode` | POST | Switch library/discovery mode |
| `/api/results` | GET | List saved result history |
| `/api/results/{id}` | GET/DELETE | Get or delete a saved result |
| `/api/schedules` | GET/POST | List scheduled playlist refreshes, or schedule one (`result_id`, `playlist_id`, `frequency` daily/weekly, `hour`, `weekday`, `timezone`, `confirm_cost`) |
| `/api/schedules/{id}` | PATCH/DELETE | Pause or resume a schedule (`enabled`), change when it runs (`frequency`, `hour`, `weekday`, `timezone`), or delete it |
| `/api/schedules/{id}/run` | POST | Refresh a scheduled playlist now |
| `/api/plex/clients` | GET | List active Plex clients |
| `/api/plex/playlists` | GET | List existing Plex playlists |
| `/api/jellyfin/playlists` | GET | List existing Jellyfin playlists |
| `/api/play-queue` | POST | Send tracks to a Plex client |
| `/api/art/{rating_key}` | GET | Proxy album art from Plex or Jellyfin |
| `/api/models` | GET | Cloud AI models offered in Settings, with prices |
| `/api/ollama/status` | GET | Ollama connection status |
| `/api/ollama/models` | GET | List available Ollama models |
| `/api/ollama/model-info` | GET | Get model details (context window) |

Fork additions:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/journey/stream` | POST | Stream a musical journey from `start_key` to `end_key` (SSE) |
| `/api/discovery/playlist` | POST | Create the weekly discovery playlist and its schedule (202, runs in the background) |
| `/api/discovery` | GET | Whether the discovery playlist is being made, and its last error |
| `/api/dayparts/playlist` | POST | Create the rolling daypart playlist ("Dagdeelmix") |
| `/api/dayparts` | GET | Current and coming daypart |
| `/api/seasons/now` | GET | What today's date means (season, nearby occasions) |
| `/api/moods/sync` | POST | Re-read the Plex moods |
| `/api/audio/import` | POST | Re-read the analyzer features file |
| `/api/feedback` | POST | Thumbs up (Plex rating 10) or down (never again in that playlist) |
| `/api/listening` | GET | ListenBrainz feedback per scheduled playlist (cached 5 minutes) |
| `/api/listening/week` | GET | Summary of the past week |
| `/api/insights` | GET | Skip rates per dimension, only differences that hold up |
| `/api/logs/{kind}` | GET | Read a run log (`runs`, `refreshes`, `feedback`, `votes`, `roon`) |
| `/api/schedules/{id}/history` | GET | Past runs of a schedule with cost, moment and listening |
| `/api/schedules/{id}/tracks` | GET | Tracks of the latest run with the AI's reason |
| `/api/schedules/{id}/cover` | POST | Make the playlist's cover again from its current tracks |
| `/api/roon` | GET | Roon export folder, extension connection and zones |
| `/api/roon/play` | POST | Start a playlist on a Roon zone |
| `/api/roon/now` | GET | What the zones are playing, matched to the library |
| `/api/listening/ideas` | GET | Artists to suggest: usual at this moment, lately on repeat, long not heard |
| `/api/listening/recent` | GET | Last heard tracks and artists of the month (ListenBrainz + Roon, never Plex plays) |
| `/api/tracks/sound?keys=` | GET | Tempo, key and energy per track |
| `/api/roon/playlist?title=` | GET | The track titles Roon has for a playlist right now (read-only, no zone involved) |
| `/api/library/stats/cached` | GET | Genre/decade statistics from the local cache (no Plex round-trip) |
| `/api/external-art` | GET | Proxy external album art (Cover Art Archive) |

---

## License

MIT
