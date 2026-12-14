<p align="center">
  <img src="assets/banner.svg" alt="Multiplicity — Local MLX Voice Manifold for Claude Code" width="100%"/>
</p>

# Multiplicity (`claude-titan-os`)

Dynamic local MLX voice notifications for **Claude Code** on Apple Silicon.

Whenever Claude finishes a turn (`Stop` hook), an always-on local daemon reads the turn's context from Claude Code's transcript, writes a fresh, bespoke 1–2 sentence handoff line using a warm local LLM (**Qwen3.5-4B-MLX-8bit** with pure **min-p** sampling), clones it in a rotated sci-fi OS voice via **Qwen3-TTS-12Hz-1.7B-Base-8bit** (`mlx-audio`), and plays it asynchronously via `afplay` in ~1.5–2 seconds—completely local, zero cloud latency or cost.

If the daemon isn't running, the hook falls back instantaneously to a shuffled-bag rotation of pre-baked `.wav` clips in `~/.claude/sounds/{custom,titanfall}` so no turn ever repeats back-to-back or stalls your prompt.

---

## Architecture

```text
Claude Code Stop hook (async, stdin JSON w/ transcript_path)
        │
        ▼
  play_done.py  ──► extracts objective turn telemetry:
        │           tool_calls, edit_calls, parallel_max, needs_decision, turn_type
        │
        ├── daemon up? ──► POST http://127.0.0.1:7274/speak
        │                        │
        │                        ├─► Qwen3.5-4B-MLX-8bit (pure min-p, top_p=1.0)
        │                        │     generates an objective, context-aware handoff
        │                        │
        │                        ├─► Continuous Speaker Manifold (64+ global human voices)
        │                        │     samples novel Dirichlet mixtures on the hypersphere
        │                        │     & runs ONE parallel Metal GPU batch_generate pass
        │                        │
        │                        └─► Liquid Voice Mosaic DSP
        │                              • 16-band DTW syllable alignment
        │                              • 180 ms raised-cosine liquid morphs
        │                              • Superposition -> Convergence stereo narrowing
        │                              • Telemetry-coupled acoustics (quick solo,
        │                                parallel superposition bloom, closed Aadd9
        │                                vs open suspended Asus2 for pending decisions)
        │
        └── daemon off? ─► shuffled static rotation (~/.claude/sounds/{custom,titanfall})
```

### Building the 64-Voice Global Human Manifold

```bash
uv run --no-project ~/.claude/sounds/build_voice_bank.py
```

Uses `mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit` to synthesize 64 calm English voices spanning global accents, ages, and vocal registers (in ~45s batched on M4 Pro), then encodes every voice with `Qwen3-TTS-12Hz-1.7B-Base-8bit` into `~/.claude/sounds/speaker_bank.npz`.

---

## Requirements

- macOS on Apple Silicon (tested on M4 Pro 48 GB; needs ~6 GB unified memory for both warm models, or swap to `Qwen3.5-2B-MLX-8bit` + `Qwen3-TTS-12Hz-0.6B-Base-8bit` for ~3 GB)
- [`uv`](https://docs.astral.sh/uv/) (`brew install uv`)
- Your own voice reference clips in `~/.claude/sounds/titan_refs/` — each voice is a pair of `<name>.wav` (5–10s clean 24 kHz mono speech) and `<name>.txt` (its exact transcript). *No copyrighted game audio is included in this repository.*

---

## Quick Start

```bash
git clone https://github.com/Hellisotherpeople/claude-titan-os.git
cd claude-titan-os
./install.sh
```

1. **Add voice references** to `~/.claude/sounds/titan_refs/`:
   ```text
   ~/.claude/sounds/titan_refs/
     bt.wav      bt.txt
     ronin.wav   ronin.txt
     ...
   ```
   (Any `<name>.wav` + `<name>.txt` pair placed there is automatically discovered and rotated!)

2. **Start the always-on local daemon** (port `7274`):
   ```bash
   ~/.claude/sounds/titan_ctl.sh start
   ~/.claude/sounds/titan_ctl.sh test
   ```

3. **Auto-start on macOS login** (optional LaunchAgent):
   ```bash
   ~/.claude/sounds/titan_ctl.sh install-agent
   ```

4. **Install the native macOS Menu Bar toggle** (bespoke converging-orbits Multiplicity rosette icon in your top-right menu bar):
   ```bash
   ./menubar/install_menubar.sh
   ```
   Gives you 1-click Mute/Unmute, Start/Stop Daemon (to free RAM), and Test Voice straight from your menu bar.

5. **Pre-bake the curated static library (`lines.json`)** (optional offline fallback / mix):
   ```bash
   uv run --no-project ~/.claude/sounds/titan_speak.py \
     --batch ~/.claude/sounds/custom_lines.json --save
   ```

---

## Usage & Controls

```bash
# Daemon lifecycle
~/.claude/sounds/titan_ctl.sh start | stop | restart | status | log

# Test a dynamic context-aware handoff
~/.claude/sounds/titan_ctl.sh test "Fixed the race condition and all 140 tests pass."

# Speak any custom phrase immediately via the warm TTS model
~/.claude/sounds/titan_ctl.sh say ronin "Focus. Plan. Compute."

# Inspect the last 20 dynamically generated lines + WAV paths
~/.claude/sounds/titan_ctl.sh history

# Standalone CLI (works even without the daemon running)
uv run --no-project ~/.claude/sounds/titan_speak.py \
  -t bt "Computation complete. Your move, Pilot." --play --save
```

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `CLAUDE_SOUND_MODE` | `auto` | `auto` (dynamic w/ static fallback), `static`, or `off` |
| `CLAUDE_SOUND_VOICE` | *(empty)* | Pin a single voice (e.g. `ronin`) for both daemon requests and static fallback |
| `CLAUDE_SOUND_DYNAMIC_RATIO` | `1.0` | Probability (`0.0`–`1.0`) of using the live LLM daemon vs static bank (e.g. `0.7` mixes 70% live + 30% classics) |
| `CLAUDE_SOUND_VOL` | `0.65` | `afplay` volume |
| `TITAN_VOICE` | `auto` | Daemon default voice (`ronin`, `bt`, ..., or `auto` shuffled rotation) |
| `TITAN_MULTIPLICITY` | `1.0` | Multiplicity intensity (`0.0` = solo voice, `1.0` = default) |
| `TITAN_MULTIPLICITY_MODE` | `mosaic` | `mosaic` (word-by-word latent-space voice swapping with silky crossfades & stereo arc) or `choir` (layered warm unison) |
| `TITAN_BLEND_VOICES` | `4` | Extra contrasting real voices synthesized & DTW-aligned into the latent voice pool (`4` = 5 real voices + continuous pitch/formant sampling) |
| `TITAN_CALLSIGN` | `Origin` | Title used for the human partner (e.g. `Origin`, `Anchor`, `Architect`, `Navigator`, `Pilot`) |
| `TITAN_LLM_MODEL` | `mlx-community/Qwen3.5-4B-MLX-8bit` | Local MLX LLM repo |
| `TITAN_TTS_MODEL` | `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit` | Local MLX voice-cloning TTS repo |
| `TITAN_LLM_TEMP` | `0.95` | Sampling temperature |
| `TITAN_LLM_MIN_P` | `0.08` | Pure min-p threshold (`top_p=1.0`, no repetition penalty) |
| `TITAN_DAEMON_PORT` | `7274` | Local HTTP port |

---

## Files

- `titan_daemon.py` — Always-on local MLX HTTP daemon (`Qwen3.5` + `Qwen3-TTS`, pure min-p sampling, thread-safe Metal lock, non-overlapping playback, rolling history).
- `play_done.py` — Async Claude Code `Stop` hook script with transcript context extraction and instant shuffled static fallback.
- `titan_speak.py` — Standalone single-line and `--batch` zero-shot voice-cloning CLI with loudness matching and subtle comms EQ polish.
- `titan_ctl.sh` — Daemon & macOS LaunchAgent manager.
- `lines.json` — Curated pack of original human + cloud-AI symbiosis and peer-to-peer engineering counsel lines.
- `install.sh` — Copies scripts to `~/.claude/sounds/` and merges the async `Stop` hook into `~/.claude/settings.json`.

## License

MIT
