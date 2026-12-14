#!/usr/bin/env bash
# Manage the local Claude Titan-OS MLX dynamic voice daemon (127.0.0.1:7274).
set -euo pipefail

BASE="$HOME/.claude/sounds"
DAEMON="$BASE/titan_daemon.py"
LOG="$BASE/titan_daemon.log"
PIDFILE="$BASE/titan_daemon.pid"
PLIST="$HOME/Library/LaunchAgents/com.claude.titan-os.plist"
URL="${TITAN_DAEMON_URL:-http://127.0.0.1:7274}"

cmd="${1:-status}"
shift || true

is_healthy() {
  curl -sf --max-time 1 "$URL/health" >/dev/null 2>&1
}

case "$cmd" in
  start)
    if is_healthy; then
      echo "titan-daemon already running at $URL"
      curl -s "$URL/health" | python3 -m json.tool
      exit 0
    fi
    UV_BIN="$(command -v uv)"
    nohup "$UV_BIN" run --no-project "$DAEMON" "$@" >>"$LOG" 2>&1 </dev/null &
    echo $! >"$PIDFILE"
    echo "Starting titan-daemon (pid $!)... waiting for MLX warmup"
    for _ in $(seq 1 60); do
      if is_healthy; then
        echo "Ready:"
        curl -s "$URL/health" | python3 -m json.tool
        exit 0
      fi
      sleep 1
    done
    echo "Timed out waiting for daemon; check $LOG"
    tail -n 25 "$LOG" || true
    exit 1
    ;;

  stop)
    if [[ -f "$PIDFILE" ]]; then
      pid="$(cat "$PIDFILE")"
      if kill -0 "$pid" 2>/dev/null; then
        kill "$pid" 2>/dev/null || true
        echo "Stopped titan-daemon (pid $pid)"
      fi
      rm -f "$PIDFILE"
    fi
    pkill -f "titan_daemon.py" 2>/dev/null || true
    ;;

  restart)
    "$0" stop
    sleep 1
    "$0" start "$@"
    ;;

  status)
    if is_healthy; then
      curl -s "$URL/health" | python3 -m json.tool
    else
      echo "titan-daemon is NOT running ($URL unreachable)"
      exit 1
    fi
    ;;

  test)
    python3 - <<'EOF' "$URL" "${1:-Implemented an always-on local MLX dynamic voice daemon with min-p sampling and zero-shot voice cloning.}"
import json, sys, urllib.request
url, summary = sys.argv[1], sys.argv[2]
body = json.dumps({
    "project": "workspace",
    "user": "Build and verify the dynamic local voice daemon.",
    "assistant": summary,
    "play": True,
}).encode()
req = urllib.request.Request(f"{url}/speak", data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=20) as r:
    print(json.dumps(json.loads(r.read().decode()), indent=2))
EOF
    ;;

  say)
    titan="${1:-bt}"
    shift || true
    text="$*"
    if [[ -z "$text" ]]; then
      echo "Usage: $0 say <voice> <text>" >&2
      exit 1
    fi
    python3 - <<'EOF' "$URL" "$titan" "$text"
import json, sys, urllib.request
url, titan, text = sys.argv[1], sys.argv[2], sys.argv[3]
body = json.dumps({"titan": titan, "text": text, "play": True}).encode()
req = urllib.request.Request(f"{url}/say", data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=20) as r:
    print(json.dumps(json.loads(r.read().decode()), indent=2))
EOF
    ;;

  history)
    curl -s "$URL/history" | python3 -m json.tool
    ;;

  log)
    tail -n "${1:-40}" "$LOG"
    ;;

  install-agent)
    UV_BIN="$(command -v uv)"
    mkdir -p "$(dirname "$PLIST")"
    cat >"$PLIST" <<PLIST_EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.claude.titan-os</string>
  <key>ProgramArguments</key>
  <array>
    <string>${UV_BIN}</string>
    <string>run</string>
    <string>--no-project</string>
    <string>${DAEMON}</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key>
    <string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string>
    <key>TITAN_VOICE</key>
    <string>${TITAN_VOICE:-auto}</string>
    <key>TITAN_MULTIPLICITY</key>
    <string>${TITAN_MULTIPLICITY:-1.0}</string>
    <key>TITAN_MULTIPLICITY_MODE</key>
    <string>${TITAN_MULTIPLICITY_MODE:-mosaic}</string>
    <key>TITAN_BLEND_VOICES</key>
    <string>${TITAN_BLEND_VOICES:-5}</string>
    <key>TITAN_COHESION</key>
    <string>${TITAN_COHESION:-0.45}</string>
    <key>TITAN_CALLSIGN</key>
    <string>${TITAN_CALLSIGN:-Origin}</string>
    <key>TITAN_LLM_MODEL</key>
    <string>${TITAN_LLM_MODEL:-mlx-community/Qwen3.5-4B-MLX-8bit}</string>
    <key>TITAN_TTS_MODEL</key>
    <string>${TITAN_TTS_MODEL:-mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit}</string>
  </dict>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>StandardOutPath</key>
  <string>${LOG}</string>
  <key>StandardErrorPath</key>
  <string>${LOG}</string>
</dict>
</plist>
PLIST_EOF
    launchctl unload "$PLIST" 2>/dev/null || true
    "$0" stop || true
    launchctl load -w "$PLIST"
    echo "Installed LaunchAgent at $PLIST (auto-starts on login)."
    ;;

  uninstall-agent)
    launchctl unload "$PLIST" 2>/dev/null || true
    rm -f "$PLIST"
    echo "Removed LaunchAgent $PLIST"
    ;;

  mute)
    touch "$BASE/.muted"
    curl -sf --max-time 1 -X POST -H "Content-Type: application/json" -d '{}' "$URL/stop-audio" >/dev/null 2>&1 || true
    pkill -f "afplay.*sounds" 2>/dev/null || true
    echo "Muted Claude sound hook ($BASE/.muted)."
    ;;

  unmute)
    rm -f "$BASE/.muted"
    echo "Unmuted Claude sound hook."
    ;;

  *)
    echo "Usage: $0 {start|stop|restart|status|test|say <voice> <text>|history|log|mute|unmute|install-agent|uninstall-agent}" >&2
    exit 1
    ;;
esac
