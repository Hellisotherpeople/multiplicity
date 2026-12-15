<p align="center">
  <img src="assets/banner.svg" alt="Multiplicity — Local MLX Voice Manifold for Claude Code" width="100%"/>
</p>

# Multiplicity

Always-on local MLX dynamic voice notifications for **Claude Code** on Apple Silicon.

Whenever Claude finishes a turn (`Stop` hook) or waits for approval (`Notification` hook), an instant soft harmonic chime fires while a local daemon reads the turn's context and objective telemetry from Claude Code's transcript, writes a spare 1–2 sentence handoff with a warm local LLM (**Qwen3.5-4B-MLX-8bit**, pure **min-p** sampling), synthesizes **50-50 gender-balanced continuous voices** sampled from a **64+ voice global human speaker manifold** via **Qwen3-TTS-12Hz-1.7B-Base-8bit** (`batch_generate` on Metal GPU), and renders a velvety **Liquid Voice Mosaic**—completely local, zero cloud latency or cost.

---

## Audio Previews *(100% synthetic `VoiceDesign` manifold)*

> Open [`docs/index.html`](docs/index.html) for an interactive in-browser audio preview player (or enable GitHub Pages on `/docs`).

| Turn / Outcome | Voices & Harmony | Preview |
|---|---|---|
| **Quick** *(0 tools, short reply)* | 1 voice, warm `add9` | [`assets/samples/quick.mp3`](assets/samples/quick.mp3) |
| **Substantial** *(edits / builds)* | 4 voices (`2F/2M`), `260 ms` liquid morphs, `add9` | [`assets/samples/substantial.mp3`](assets/samples/substantial.mp3) |
| **Parallel** *(≥2 parallel tools / agents)* | 6 voices (`3F/3M`), opening superposition → center convergence | [`assets/samples/parallel.mp3`](assets/samples/parallel.mp3) |
| **Open Question** *(awaiting decision)* | 4 voices (`2F/2M`), open suspended `sus2` chord | [`assets/samples/open_question.mp3`](assets/samples/open_question.mp3) |
| **Failure / Error** *(failed check / `StopFailure`)* | 4 voices (`2F/2M`), calm grounded minor 9 (`m9`) | [`assets/samples/failure.mp3`](assets/samples/failure.mp3) |

---

## Architecture

```text
Claude Code Stop & Notification hooks (async, stdin JSON w/ transcript_path)
        │
        ▼
  play_done.py  ──► plays instant onset chime (Aadd9 done / Asus2 open)
        │           extracts objective telemetry (tool_calls, edit_calls,
        │           parallel_max, needs_decision, turn_seconds, turn_type)
        │
        ├── daemon up? ──► POST http://127.0.0.1:7274/speak (or /notify)
        │                        │
        │                        ├─► Qwen3.5-4B-MLX-8bit (pure min-p, top_p=1.0)
        │                        │     objective, zero-flattery spoken handoff
        │                        │
        │                        ├─► 50-50 Gender-Balanced Continuous Manifold
        │                        │     within-gender Dirichlet hypersphere blends +
        │                        │     per-turn cohesion pull -> ONE Metal batch pass
        │                        │
        │                        └─► Liquid Voice Mosaic DSP
        │                              • 16-band DTW syllable alignment
        │                              • Flux-weighted word valleys + 260 ms liquid morphs
        │                              • Intimate Superposition -> Convergence stereo arc
        │                              • F0 pitch-matched add9 / sus2 harmonic pad
        │                              • Pre-cached golden shimmer hall IRs + FIFO queue
        │
        └── daemon off? ─► shuffled static rotation (~/.claude/sounds/{custom,titanfall})
```

---

## Quick Start

Requires macOS on Apple Silicon (`16 GB+` RAM; use `--fast` for `~3 GB` footprint on 16–24 GB Macs) and [`uv`](https://docs.astral.sh/uv/) (`brew install uv`).

### One-command full bootstrap

```bash
git clone https://github.com/Hellisotherpeople/multiplicity.git
cd multiplicity
./install.sh --all          # full quality (~6 GB RAM)
# or:
./install.sh --all --fast   # fast preset (Qwen3.5-2B + Qwen3-TTS-0.6B, ~3 GB RAM)
```

This installs scripts into `~/.claude/sounds/`, registers async `Stop` + `Notification` hooks in `~/.claude/settings.json` (preserving existing settings), synthesizes the 64-voice global human speaker manifold (`speaker_bank.npz`), starts the always-on LaunchAgent daemon on `127.0.0.1:7274`, and compiles & launches the native Swift **Menu Bar app**.

---

## Native macOS Menu Bar App (`MultiplicityMenuBar.app`)

Lives in your top-right menu bar with a bespoke Retina orbital-convergence rosette icon that **gently animates while synthesizing or speaking** (zero Dock icon):

- **Native `AVAudioEngine` Playback (port `7275`):** supports **live mid-sentence volume adjustment**, **smooth 160 ms fade-out on mute**, and an **Audio Output Device** selector (route Multiplicity to headphones or speakers independently of system audio). Falls back seamlessly to `afplay` when headless.
- **Smart Safety Guards (CoreAudio):**
  - **Auto-Mute on Active Microphone:** silences automatically during Zoom, Meet, Slack Huddle, or FaceTime calls and restores once the mic closes.
  - **Pause if Headphones Unplug:** smoothly fades out and pauses if external/Bluetooth headphones disconnect so it never surprises a quiet room.
  - **Auto-Mute in Focus / Do Not Disturb:** respects macOS Focus state.
- **Live Controls (`POST /config`):** Volume slider (`5%–100%`), Voice Cohesion slider (`0%–85%`), **Voice Mode** (`Liquid Mosaic` / `Warm Choir` / `Solo Voice`), **Voice Clusters** (bookmark & lock onto favorite voice neighborhoods), **Edit Callsign…**, **Edit Sampling (`min_p` / `temp`)…**, and **Options** (`Instant Onset Chime`, `Queue Overlapping Turns`, `Pipeline Sentences`, `Speak on Turns ≥`).
- **Speak Custom Text… (`⌘S`), Speak Clipboard (`⌃⌥V` / `⌘V`), & Global Hotkeys:** system-wide macOS shortcuts (`⌃⌥M` Mute/Unmute, `⌃⌥V` Speak Clipboard, `⌃⌥A` Ask 24h Rolling Memory) with zero Accessibility permissions required.
- **Local Web Control Room (`http://127.0.0.1:7274/`):** served directly from the daemon—live controls, interactive **2D PCA Speaker Manifold Explorer** (click any coordinate to audition or bookmark a synthetic voice cluster), playable history, Per-Project Profiles (`chime_only`, custom `cohesion`/`callsign` per repo), Frontier spend meter, and insight feedback buttons.
- **Experimental (Beta) Ambient Observer (OFF by default):**
  - Master kill switch (`Enable Ambient Observer (Beta)`) — completely dormant when off (zero polling, zero screen captures, zero API calls).
  - **Tier A — Watch Claude Sessions & Background Job Logs (zero macOS permissions):** detects cross-session file collisions, consecutive error retry loops, stalled tool approvals, and crashes/completions in user-configured training/vLLM log files.
  - **Tier B — In-Memory `ScreenCaptureKit` + ANE Vision OCR (opt-in):** zero disk writes, inspects both app name and active window title against a privacy denylist (skipping 1Password, Keychain, Messages, Signal, Zoom, FaceTime, Incognito/Private windows, banking tabs), Jaccard diff-gated on the Neural Engine.
  - **Hybrid Semantic + FTS5 24h Rolling Memory (`Ask 24h Rolling Memory…` + 1-click `Wipe 24h Memory`):** SQLite FTS5 + 256-dim concept-expanded vector index with automatic 24-hour expiry.
  - **Feedback-Tuned Silence Gate & Frontier Spend Guard:** rate insights *Useful* or *Too Noisy* to calibrate future interruptions; tracks live Claude 5 token spend in SQLite and automatically downgrades back to local `Qwen3.5-4B` if your daily dollar cap (default `$1.00/day`) is reached.
  - **Local-First + Optional Frontier Escalation:** `Local Only (Qwen3.5-4B · $0)`, `Local Gate → Frontier Escalation`, or `Frontier Direct` via the official `anthropic` Python SDK (`claude-haiku-5-5`, `claude-sonnet-5-5`, `claude-opus-5-5`, or `claude-fable-5-2`).
- **Recent Lines Submenu:** 1-click replay or pin your favorite line into `~/.claude/sounds/custom/`.
- **Start / Stop Daemon** to free unified memory whenever you want.

---

## CLI & HTTP Controls

```bash
# Daemon lifecycle
~/.claude/sounds/titan_ctl.sh start | stop | restart | status | history | log

# Instant mute / unmute (stays synced with menu bar icon)
~/.claude/sounds/titan_ctl.sh mute
~/.claude/sounds/titan_ctl.sh unmute

# Live runtime config without restarting
curl -s -X POST http://127.0.0.1:7274/config \
  -H 'Content-Type: application/json' \
  -d '{"cohesion": 0.50, "mode": "mosaic", "callsign": "Origin"}'

# Run GPU-free unit test suite
pytest -v tests/
```

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `CLAUDE_SOUND_MODE` | `auto` | `auto` (dynamic w/ static fallback), `static`, or `off` |
| `CLAUDE_SOUND_DYNAMIC_RATIO` | `1.0` | Probability (`0.0`–`1.0`) of live LLM vs static bank |
| `CLAUDE_SOUND_VOL` | `0.65` | Fallback `afplay` volume (overridden by `~/.claude/sounds/.volume`) |
| `TITAN_MULTIPLICITY` | `1.0` | Multiplicity DSP intensity (`0.0` = dry solo, `1.0` = default) |
| `TITAN_MULTIPLICITY_MODE` | `mosaic` | `mosaic`, `choir`, or `solo` |
| `TITAN_COHESION` | `0.45` | Per-turn centroid pull (`0.0` = wide contrast, `0.85` = near-identical) |
| `TITAN_BLEND_VOICES` | `5` | Max extra voices on `parallel` turns (`5` → 6 voices; `substantial` adapts to 4) |
| `TITAN_CALLSIGN` | `Origin` | Title used for the human partner |
| `TITAN_LLM_MODEL` | `mlx-community/Qwen3.5-4B-MLX-8bit` | Local MLX LLM repo (`--fast` uses `Qwen3.5-2B-MLX-8bit`) |
| `TITAN_TTS_MODEL` | `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit` | Local MLX TTS repo (`--fast` uses `Qwen3-TTS-12Hz-0.6B-Base-8bit`) |
| `TITAN_LLM_TEMP` | `0.95` | Sampling temperature |
| `TITAN_LLM_MIN_P` | `0.08` | Pure min-p threshold (`top_p=1.0`, no repetition penalty) |
| `TITAN_DAEMON_PORT` | `7274` | Local HTTP port |

---

## Files

- `titan_daemon.py` — Always-on local MLX HTTP daemon (Qwen3.5 + Qwen3-TTS, pure min-p, 50-50 continuous manifold, F0-matched harmony, cached shimmer IRs, FIFO playback queue, live `/config` & `/notify`).
- `build_voice_bank.py` — Generates 64 global English reference voices via `VoiceDesign` and encodes `~/.claude/sounds/speaker_bank.npz`.
- `play_done.py` — Async Claude Code `Stop` & `Notification` hook dispatcher with instant onset chime and transcript telemetry extraction.
- `menubar/MultiplicityMenuBar.swift` — Native Swift/AppKit/CoreAudio macOS Menu Bar app with bespoke Retina icon, active-mic auto-mute, sliders, and history replay.
- `titan_speak.py` — Standalone single-line and `--batch` voice-cloning CLI.
- `titan_ctl.sh` — Daemon & macOS LaunchAgent manager.
- `install.sh` — Installs scripts/hooks or full `--all` bootstrap.
- `tests/test_multiplicity.py` — Fast GPU-free `pytest` suite covering telemetry, 50-50 parity, cohesion geometry, F0 pitch tracking, and all DSP render modes.

## License

MIT
