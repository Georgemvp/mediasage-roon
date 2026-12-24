# MediaSage for Plex, Jellyfin and Roon

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.14+](https://img.shields.io/badge/python-3.14+-blue.svg)](https://www.python.org/downloads/)

**AI-powered playlists and album recommendations, using only music you actually own. This fork also learns your taste from what you play, and puts the playlists in Roon.**

MediaSage is a self-hosted web app that creates playlists and recommends albums by combining LLM intelligence with your Plex or Jellyfin music library. Every suggestion is guaranteed playable because it only considers music you have.

This is a fork of [ecwilsonaz/mediasage](https://github.com/ecwilsonaz/mediasage).

![A generated playlist with tempo, key and energy per track, and an energy curve](docs/images/screenshot-playlist.png)

## What this fork adds

- **It learns your taste.** A model trained on your own ListenBrainz and Roon history weighs sound, artists, albums, genre, era and recency, retrains as you listen, and checks itself against what you really played
- **Familiar and new in balance.** Scheduled mixes combine songs you know, new songs by artists you know, and new artists. The shares shift with what you sit through and what you skip
- **Roon.** Every playlist also appears in Roon. See what is playing, control it, and start a playlist or album on any zone
- **Mixes for the moment.** One playlist that refills itself for every part of the day, with the season and the weather in mind
- **Discovery.** A weekly mix from a corner of your library you rarely visit, and a musical journey from one song to another
- **Better flow.** Tempo, key and energy per track, an order without jarring jumps, and an energy curve
- **Less repetition.** No song twice within two weeks, one version per song, one track per artist
- **Mistral** as an AI provider, next to the ones upstream supports

How each part works and what was measured: **[docs/fork.md](docs/fork.md)**.

Taste, journeys and the discovery mix need extra data: a ListenBrainz account or Roon for your listening history, and sound vectors from the RoonSage Analyzer (see [Audio analysis](docs/fork.md#audio-analysis)). Everything else works without them. The additions are labelled in Dutch in the interface; the rest is English.

## Screenshots

*Home, with the Roon bar:*
![Home screen with what is playing in Roon and recent playlists](docs/images/screenshot-home.png)

*What the taste model knows about you (example data):*
![Taste and insights window](docs/images/screenshot-insights.png)

*Scheduled mixes:*
![Scheduled playlists with their next refresh and cost](docs/images/screenshot-schedules.png)

*Album recommendation:*
![A recommended album with the story behind it](docs/images/screenshot-album.png)

<details>
<summary><strong>More: starting a playlist or an album</strong></summary>

![First step of a playlist, with ideas from your listening history](docs/images/screenshot-playlist-start.png)

![First step of an album recommendation](docs/images/screenshot-album-start.png)

</details>

---

## Quick Start

```bash
git clone https://github.com/Georgemvp/mediasage-roon.git
cd mediasage-roon
mkdir -p data && chmod 777 data
docker compose up -d --build
```

Open **http://localhost:5765**. A setup wizard walks you through connecting Plex or Jellyfin, choosing an AI provider, and syncing your library.

There is no prebuilt image of this fork. `ghcr.io/ecwilsonaz/mediasage` is the original, without the additions above.

You can also pass credentials as environment variables to skip the wizard. See [Configuration](#configuration) for details.

**Requirements:** Docker, a Plex server with music and a [Plex token](https://support.plex.tv/articles/204059436-finding-an-authentication-token-x-plex-token/) (or a Jellyfin server with music and a Jellyfin API key), and an API key from Google, Anthropic, OpenAI or Mistral (or a local model via Ollama).

---

## Contents

- [What this fork adds](#what-this-fork-adds)
- [Screenshots](#screenshots)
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
| **Mistral** | ~22,000 | $0.02 – $0.03 at the default 2,000 tracks | European provider, low cost |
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
- Each schedule also shows its past runs, the tracks with the AI's reason, and a button to play it on Roon

MediaSage has no login, so anyone who can reach it can create a schedule that spends your AI credit or start music on your Roon zones. Keep it on a trusted network.

---

## Installation

### Docker Compose (Recommended)

```bash
git clone https://github.com/Georgemvp/mediasage-roon.git && cd mediasage-roon
cp .env.example .env
mkdir -p data && chmod 777 data   # settings and the library cache live here
```

Start it and open **http://localhost:5765** to run the setup wizard:

```bash
docker compose up -d --build
```

To update later: `git pull && docker compose up -d --build`.

`.env` is optional. To manage some settings there instead of in the UI, uncomment them in `.env`, for example:

```bash
PLEX_URL=http://your-plex-server:32400
PLEX_TOKEN=your-plex-token
GEMINI_API_KEY=your-gemini-key
# Or for Jellyfin: JELLYFIN_URL, JELLYFIN_TOKEN
```

### NAS Platforms

> These guides use the prebuilt image of the original project, so **without** the additions of this fork. For the fork, build the image as described above.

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
git clone https://github.com/Georgemvp/mediasage-roon.git
cd mediasage-roon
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
| `LLM_PROVIDER` | Force provider: `gemini`, `anthropic`, `openai`, `mistral`, `ollama`, `custom` |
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
| `ROON_CORE_HOST` / `ROON_CORE_PORT` | Address of the Roon Core for playback and what is playing (default: looked up on the network, then the Docker host; port 9330). Enable the extension once in Roon: Settings → Extensions |
| `ROON_CONTROL` | `off` turns the Roon extension off (default: on) |
| `LISTENBRAINZ_USER` | ListenBrainz user name whose public listens teach MediaSage your taste |
| `PLAYLIST_LANGUAGE` | Language of titles, narratives and reasons, e.g. `Dutch` (default: the AI follows the request) |
| `WEATHER_LAT` / `WEATHER_LON` | Location for the weather in moment mixes (default: De Bilt, the Netherlands) |
| `WEATHER` | `off` leaves the weather out (default: on) |
| `TZ` | Time zone for parts of the day and seasons (default: `Europe/Amsterdam`) |
| `AUDIO_FEATURES_DB` | Path of the audio analysis file inside the container (default: `analyzer-features.db` in the data directory) |
| `LOG_DIR` | Folder for the run logs (default: `logs` in the data directory) |
| `MEDIASAGE_API_TOKEN` | Require this token on `/api/*`, as `X-API-Token` or `Authorization: Bearer`. The web interface doesn't send it, so only set it behind a proxy that adds the header, or when you use just the API |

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
| **Analysis** | Interpret prompts, suggest filters, analyze seed tracks | claude-sonnet-5-5 / gpt-6.1-sol / gemini-3.5-flash-lite / mistral-5-flash |
| **Generation** | Select tracks from filtered list | claude-haiku-5-5 / gpt-6-luna / gemini-3.5-flash-lite / mistral-5-flash |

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
│  3. RANK                                                         │
│     Best fit to the mood and to your taste first, up to 2,000    │
│     A quarter stays random, to leave room for surprises          │
├─────────────────────────────────────────────────────────────────┤
│  4. GENERATE                                                     │
│     Filtered track list + prompt sent to LLM                     │
│     LLM selects best matches from available tracks               │
├─────────────────────────────────────────────────────────────────┤
│  5. MATCH                                                        │
│     Fuzzy matching links LLM selections to library               │
│     Handles minor spelling/formatting differences                │
├─────────────────────────────────────────────────────────────────┤
│  6. ORDER                                                        │
│     Tempo, key and energy flow from track to track               │
├─────────────────────────────────────────────────────────────────┤
│  7. SAVE                                                         │
│     Playlist created in Plex or Jellyfin, and in Roon            │
│     Ready in Plexamp, Jellyfin, or any client                    │
├─────────────────────────────────────────────────────────────────┤
│  8. LEARN                                                        │
│     What you play and skip shapes the next playlist              │
└─────────────────────────────────────────────────────────────────┘
```

This ensures every track exists in your library while keeping API costs manageable.

---

## Development

### Local Setup

```bash
git clone https://github.com/Georgemvp/mediasage-roon.git
cd mediasage-roon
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
| `/api/roon/play-album` | POST | Play an album, or one track of it, on a Roon zone |
| `/api/roon/control` | POST | Play, pause, next, previous or stop on a zone |
| `/api/roon/volume` | POST | Change the volume of a zone, or mute it |
| `/api/taste/profile` | GET | What the taste model knows about you, and the share of familiar and new songs in your mixes |
| `/api/listening/ideas` | GET | Artists to suggest: usual at this moment, lately on repeat, long not heard |
| `/api/listening/recent` | GET | Last heard tracks and artists of the month (ListenBrainz + Roon, never Plex plays) |
| `/api/tracks/sound?keys=` | GET | Tempo, key and energy per track |
| `/api/tracks/taste?keys=` | GET | Per track: heard before, known or new artist, and its place in your taste |
| `/api/roon/playlist?title=` | GET | The track titles Roon has for a playlist right now (read-only, no zone involved) |
| `/api/presets` | GET/POST | Saved prompts with their filters |
| `/api/presets/{id}` | DELETE | Delete a saved prompt |
| `/api/livez` | GET | Fast liveness probe for Docker, always without a token |
| `/api/library/stats/cached` | GET | Genre/decade statistics from the local cache (no Plex round-trip) |
| `/api/external-art` | GET | Proxy external album art (Cover Art Archive) |

---

## License

MIT
