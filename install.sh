#!/usr/bin/env bash
# Install Multiplicity scripts into ~/.claude/sounds and register Stop + Notification hooks.
#
# Usage:
#   ./install.sh          # install scripts and merge Claude Code hooks
#   ./install.sh --all    # full bootstrap: scripts + hooks + 64-voice global bank + daemon + menu bar app
#   ./install.sh --fast   # with --all, configure the ~3 GB fast model preset
set -euo pipefail

SRC="$(cd "$(dirname "$0")" && pwd)"
DEST="$HOME/.claude/sounds"
SETTINGS="$HOME/.claude/settings.json"

DO_ALL=0
FAST_MODE=0
for arg in "$@"; do
  case "$arg" in
    --all) DO_ALL=1 ;;
    --fast) FAST_MODE=1 ;;
  esac
done

mkdir -p "$DEST/custom" "$DEST/titan_refs" "$DEST/global_refs" "$DEST/chimes" "$DEST/generated"
cp "$SRC/play_done.py" "$SRC/titan_speak.py" "$SRC/titan_daemon.py" "$SRC/observer.py" "$SRC/build_voice_bank.py" "$SRC/titan_ctl.sh" "$DEST/"
cp "$SRC/dashboard.html" "$DEST/dashboard.html"
cp "$SRC/lines.json" "$DEST/custom_lines.json"
chmod +x "$DEST/play_done.py" "$DEST/titan_speak.py" "$DEST/titan_daemon.py" "$DEST/build_voice_bank.py" "$DEST/titan_ctl.sh"

python3 - <<'EOF' "$SETTINGS" "$DEST/play_done.py"
import json, sys
from pathlib import Path

settings_path = Path(sys.argv[1])
script_path = sys.argv[2]
stop_cmd = f'python3 "{script_path}" 2>/dev/null || true'
notif_cmd = f'python3 "{script_path}" --event notification 2>/dev/null || true'
fail_cmd = f'python3 "{script_path}" --event stop_failure 2>/dev/null || true'

if settings_path.exists():
    data = json.loads(settings_path.read_text())
else:
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    data = {}

hooks = data.setdefault("hooks", {})

# 1. Stop hook (clean up any legacy CLAUDE_SOUND_VOICE= prefix if present)
stop_list = hooks.setdefault("Stop", [])
updated_stop = False
for entry in stop_list:
    for h in entry.get("hooks", []):
        if h.get("type") == "command" and "play_done.py" in str(h.get("command", "")):
            h["command"] = stop_cmd
            h["async"] = True
            updated_stop = True

if not updated_stop:
    stop_list.append({
        "hooks": [{"type": "command", "command": stop_cmd, "async": True}]
    })
    print(f"Added async Stop hook to {settings_path}")
else:
    print(f"Updated async Stop hook in {settings_path}")

# 2. Notification hook (permission prompts & elicitation dialogs)
notif_list = hooks.setdefault("Notification", [])
has_notif = any(
    h.get("type") == "command" and "play_done.py" in str(h.get("command", ""))
    for entry in notif_list
    for h in entry.get("hooks", [])
)
if not has_notif:
    notif_list.append({
        "matcher": "permission_prompt|elicitation_dialog",
        "hooks": [{"type": "command", "command": notif_cmd, "async": True}],
    })
    print(f"Added async Notification hook to {settings_path}")
else:
    print(f"Notification hook already registered in {settings_path}")

# 3. StopFailure hook (turn aborted on error -> calm Am9 failure cue)
fail_list = hooks.setdefault("StopFailure", [])
has_fail = any(
    h.get("type") == "command" and "play_done.py" in str(h.get("command", ""))
    for entry in fail_list
    for h in entry.get("hooks", [])
)
if not has_fail:
    fail_list.append({
        "hooks": [{"type": "command", "command": fail_cmd, "async": True}],
    })
    print(f"Added async StopFailure hook to {settings_path}")
else:
    print(f"StopFailure hook already registered in {settings_path}")

settings_path.write_text(json.dumps(data, indent=2) + "\n")
EOF

echo "Installed scripts & hooks to $DEST."

if [[ "$DO_ALL" -eq 1 ]]; then
  echo "=== [1/3] Building 64-voice global human speaker manifold ==="
  uv run --no-project "$DEST/build_voice_bank.py" --count 64 --batch-size 8

  echo "=== [2/3] Installing & starting local MLX LaunchAgent daemon ==="
  if [[ "$FAST_MODE" -eq 1 ]]; then
    TITAN_LLM_MODEL="mlx-community/Qwen3.5-2B-MLX-8bit" \
    TITAN_TTS_MODEL="mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit" \
    "$DEST/titan_ctl.sh" install-agent
  else
    "$DEST/titan_ctl.sh" install-agent
  fi

  echo "=== [3/3] Compiling & launching native macOS Menu Bar app ==="
  "$SRC/menubar/install_menubar.sh"
  echo "Full Multiplicity bootstrap complete!"
else
  echo "Next (or re-run with './install.sh --all' for one-shot setup):"
  echo "  1. Build the 64-voice global manifold: uv run --no-project $DEST/build_voice_bank.py"
  echo "  2. Install & start daemon:             $DEST/titan_ctl.sh install-agent"
  echo "  3. Install macOS Menu Bar toggle:      $SRC/menubar/install_menubar.sh"
fi
