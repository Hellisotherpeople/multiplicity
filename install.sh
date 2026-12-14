#!/usr/bin/env bash
# Install scripts into ~/.claude/sounds and register the async Stop hook in ~/.claude/settings.json.
set -euo pipefail

SRC="$(cd "$(dirname "$0")" && pwd)"
DEST="$HOME/.claude/sounds"
SETTINGS="$HOME/.claude/settings.json"

mkdir -p "$DEST/custom" "$DEST/titan_refs" "$DEST/global_refs" "$DEST/generated"
cp "$SRC/play_done.py" "$SRC/titan_speak.py" "$SRC/titan_daemon.py" "$SRC/build_voice_bank.py" "$SRC/titan_ctl.sh" "$DEST/"
cp "$SRC/lines.json" "$DEST/custom_lines.json"
chmod +x "$DEST/play_done.py" "$DEST/titan_speak.py" "$DEST/titan_daemon.py" "$DEST/build_voice_bank.py" "$DEST/titan_ctl.sh"

python3 - <<'EOF' "$SETTINGS" "$DEST/play_done.py"
import json, os, sys
from pathlib import Path

settings_path = Path(sys.argv[1])
script_path = sys.argv[2]
cmd = f'python3 "{script_path}" 2>/dev/null || true'

if settings_path.exists():
    data = json.loads(settings_path.read_text())
else:
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    data = {}

hooks = data.setdefault("hooks", {})
stop_list = hooks.setdefault("Stop", [])

already = any(
    h.get("type") == "command" and "play_done.py" in str(h.get("command", ""))
    for entry in stop_list
    for h in entry.get("hooks", [])
)

if not already:
    stop_list.append({
        "hooks": [
            {
                "type": "command",
                "command": cmd,
                "async": True,
            }
        ]
    })
    settings_path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Added async Stop hook to {settings_path}")
else:
    print(f"Stop hook already registered in {settings_path}")
EOF

echo "Installed to $DEST."
echo "Next:"
echo "  1. Drop at least one 5-10s 24kHz mono WAV + matching .txt transcript in $DEST/titan_refs/"
echo "  2. Optionally batch-mint static clips: uv run --no-project $DEST/titan_speak.py --batch $DEST/custom_lines.json --save"
echo "  3. Start the dynamic local MLX daemon: $DEST/titan_ctl.sh start"
