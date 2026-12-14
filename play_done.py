#!/usr/bin/env python3
"""Claude Code Stop hook audio dispatcher.

Reads hook JSON from stdin (extracting the latest user request + assistant reply
from transcript_path when available). If the local MLX voice daemon on port 7274
is running, asks it to synthesize a bespoke, context-aware handoff line in a
rotated voice. Otherwise (or on timeout/error), seamlessly plays the next clip
from the shuffled static bank (~/.claude/sounds/{titanfall,custom}).

Environment variables:
    CLAUDE_SOUND_MODE          auto (default) | static | off
    CLAUDE_SOUND_DYNAMIC_RATIO 0.0..1.0 (default: 1.0 when daemon is up)
    CLAUDE_SOUND_VOL           afplay volume (default: 0.65)
    TITAN_DAEMON_URL           default: http://127.0.0.1:7274
"""
from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

BASE = Path.home() / ".claude" / "sounds"
DIRS = [BASE / "custom", BASE / "titanfall"]
QUEUE_FILE = BASE / ".queue.json"
MUTE_FILE = BASE / ".muted"
DEFAULT_VOL = os.environ.get("CLAUDE_SOUND_VOL", "0.65")
DAEMON_URL = os.environ.get("TITAN_DAEMON_URL", "http://127.0.0.1:7274").rstrip("/")
MODE = os.environ.get("CLAUDE_SOUND_MODE", "auto").lower()
DYNAMIC_RATIO = float(os.environ.get("CLAUDE_SOUND_DYNAMIC_RATIO", "1.0"))
VOICE_FILTER = os.environ.get("CLAUDE_SOUND_VOICE", "").strip().lower()


def all_clips() -> list[str]:
    clips: list[str] = []
    for d in DIRS:
        if d.is_dir():
            for p in sorted(d.glob("*.wav")):
                if VOICE_FILTER and VOICE_FILTER != "auto":
                    if not p.name.lower().startswith(f"{VOICE_FILTER}_"):
                        continue
                clips.append(str(p))
    return clips


def next_static_clip() -> str | None:
    clips = all_clips()
    if not clips:
        fallback = BASE / "garand_ping.wav"
        return str(fallback) if fallback.exists() else None

    clip_set = set(clips)
    queue: list[str] = []
    last: str | None = None
    try:
        state = json.loads(QUEUE_FILE.read_text())
        queue = [c for c in state.get("queue", []) if c in clip_set]
        last = state.get("last")
    except Exception:
        pass

    if not queue:
        queue = clips[:]
        random.shuffle(queue)
        if last and len(queue) > 1 and queue[0] == last:
            queue[0], queue[-1] = queue[-1], queue[0]

    choice = queue.pop(0)
    try:
        QUEUE_FILE.write_text(json.dumps({"queue": queue, "last": choice}))
    except Exception:
        pass
    return choice


def _strip_noise(text: str) -> str:
    text = re.sub(r"```.*?```", " [code] ", text, flags=re.S)
    text = re.sub(r"`[^`]+`", "", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_text(content: object) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict) and b.get("type") == "text":
                t = str(b.get("text", "")).strip()
                if t and not t.startswith("<"):
                    parts.append(t)
        return " ".join(parts).strip()
    return ""


def extract_turn_context(hook_payload: dict) -> dict[str, str]:
    project = ""
    cwd = hook_payload.get("cwd")
    if isinstance(cwd, str) and cwd:
        project = Path(cwd).name

    tpath = hook_payload.get("transcript_path")
    last_user = ""
    last_assistant = ""

    if isinstance(tpath, str) and os.path.isfile(tpath):
        try:
            with open(tpath, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 96_000))
                tail = f.read().decode("utf-8", errors="ignore")
            for line in reversed(tail.splitlines()):
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                msg = obj.get("message") if isinstance(obj.get("message"), dict) else obj
                role = msg.get("role") or obj.get("type")
                txt = _extract_text(msg.get("content"))
                if not txt:
                    continue
                if role == "assistant" and not last_assistant:
                    last_assistant = _strip_noise(txt)[:700]
                elif role == "user" and not last_user:
                    last_user = _strip_noise(txt)[:450]
                if last_user and last_assistant:
                    break
        except Exception:
            pass

    if not last_assistant and isinstance(hook_payload.get("last_assistant_message"), str):
        last_assistant = _strip_noise(hook_payload["last_assistant_message"])[:700]

    return {"user": last_user, "assistant": last_assistant, "project": project}


def try_dynamic(hook_payload: dict, print_info: bool = False) -> bool:
    if MODE != "auto" or random.random() > DYNAMIC_RATIO:
        return False
    ctx = extract_turn_context(hook_payload)
    ctx["play"] = True
    ctx["volume"] = DEFAULT_VOL
    if VOICE_FILTER and VOICE_FILTER != "auto":
        ctx["titan"] = VOICE_FILTER
    body = json.dumps(ctx).encode("utf-8")
    req = urllib.request.Request(
        f"{DAEMON_URL}/speak",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=25.0) as resp:
            if resp.status == 200:
                if print_info:
                    print(resp.read().decode("utf-8", errors="ignore"))
                return True
    except Exception:
        return False
    return False


def read_stdin_json() -> dict:
    if sys.stdin.isatty():
        return {}
    try:
        raw = sys.stdin.read()
        return json.loads(raw) if raw.strip() else {}
    except Exception:
        return {}


def main() -> int:
    if MODE == "off" or MUTE_FILE.exists():
        return 0
    if "--list" in sys.argv:
        for c in all_clips():
            print(c)
        return 0

    print_info = "--print" in sys.argv
    force_static = "--static" in sys.argv
    payload = read_stdin_json()

    if not force_static and try_dynamic(payload, print_info=print_info):
        return 0

    clip = next_static_clip()
    if not clip:
        return 0
    if print_info:
        print(clip)
    subprocess.run(["afplay", "-v", str(DEFAULT_VOL), clip], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
