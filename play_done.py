#!/usr/bin/env python3
"""Claude Code Stop hook audio dispatcher with literal turn-telemetry extraction.

Reads hook JSON from stdin (parsing the completed turn from transcript_path when
available), extracts objective turn telemetry (tool_calls, edit_calls, parallel_max,
needs_decision, turn_type), and sends it to the local MLX Multiplicity daemon on
port 7274. If the daemon is offline or muted, falls back seamlessly to the shuffled
static bank (~/.claude/sounds/{custom,titanfall}).

Environment variables:
    CLAUDE_SOUND_MODE          auto (default) | static | off
    CLAUDE_SOUND_VOICE         optional lead voice filter (e.g. ronin, or empty/auto)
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
from typing import Any

BASE = Path.home() / ".claude" / "sounds"
DIRS = [BASE / "custom", BASE / "titanfall"]
QUEUE_FILE = BASE / ".queue.json"
MUTE_FILE = BASE / ".muted"
VOL_FILE = BASE / ".volume"
DAEMON_URL = os.environ.get("TITAN_DAEMON_URL", "http://127.0.0.1:7274").rstrip("/")
MODE = os.environ.get("CLAUDE_SOUND_MODE", "auto").lower()
DYNAMIC_RATIO = float(os.environ.get("CLAUDE_SOUND_DYNAMIC_RATIO", "1.0"))
VOICE_FILTER = os.environ.get("CLAUDE_SOUND_VOICE", "").strip().lower()


def current_volume() -> str:
    try:
        if VOL_FILE.exists():
            v = float(VOL_FILE.read_text().strip())
            if 0.0 <= v <= 1.5:
                return f"{v:.2f}"
    except Exception:
        pass
    return os.environ.get("CLAUDE_SOUND_VOL", "0.65")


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
        t = content.strip()
        return "" if t.startswith("<") else t
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict) and b.get("type") == "text":
                t = str(b.get("text", "")).strip()
                if t and not t.startswith("<"):
                    parts.append(t)
        return " ".join(parts).strip()
    return ""


def _tool_uses(content: object) -> list[str]:
    if not isinstance(content, list):
        return []
    names: list[str] = []
    for b in content:
        if isinstance(b, dict) and b.get("type") == "tool_use":
            names.append(str(b.get("name", "")))
    return names


def _ends_with_question(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    # Check last non-empty line/sentence
    tail = t[-260:].strip()
    return tail.endswith("?")


def extract_turn_context(hook_payload: dict[str, Any]) -> dict[str, Any]:
    project = ""
    cwd = hook_payload.get("cwd")
    if isinstance(cwd, str) and cwd:
        project = Path(cwd).name

    tpath = hook_payload.get("transcript_path")
    last_user = ""
    last_assistant = ""
    raw_assistant = ""
    tool_calls = 0
    edit_calls = 0
    parallel_max = 0
    asked_user = False

    if isinstance(tpath, str) and os.path.isfile(tpath):
        try:
            with open(tpath, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 192_000))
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
                content = msg.get("content")
                txt = _extract_text(content)

                if role == "assistant":
                    t_names = _tool_uses(content)
                    if t_names:
                        tool_calls += len(t_names)
                        parallel_max = max(parallel_max, len(t_names))
                        for tn in t_names:
                            if tn in ("Edit", "Write", "NotebookEdit"):
                                edit_calls += 1
                            if tn in ("Agent", "Workflow"):
                                parallel_max = max(parallel_max, 2)
                            if tn == "AskUserQuestion":
                                asked_user = True
                    if txt and not last_assistant:
                        raw_assistant = txt
                        last_assistant = _strip_noise(txt)[:700]
                elif role == "user":
                    # Stop once we hit the genuine user text prompt that started this turn
                    if txt:
                        last_user = _strip_noise(txt)[:450]
                        break
        except Exception:
            pass

    if not last_assistant and isinstance(hook_payload.get("last_assistant_message"), str):
        raw_assistant = hook_payload["last_assistant_message"]
        last_assistant = _strip_noise(raw_assistant)[:700]

    needs_decision = asked_user or _ends_with_question(raw_assistant)
    assistant_chars = len(raw_assistant)

    if parallel_max >= 2:
        turn_type = "parallel"
    elif tool_calls == 0 and assistant_chars < 450:
        turn_type = "quick"
    else:
        turn_type = "substantial"

    telemetry = {
        "turn_type": turn_type,
        "tool_calls": tool_calls,
        "edit_calls": edit_calls,
        "parallel_max": parallel_max,
        "assistant_chars": assistant_chars,
        "needs_decision": needs_decision,
    }
    return {
        "user": last_user,
        "assistant": last_assistant,
        "project": project,
        "telemetry": telemetry,
    }


def try_dynamic(hook_payload: dict[str, Any], print_info: bool = False) -> bool:
    if MODE != "auto" or random.random() > DYNAMIC_RATIO:
        return False
    ctx = extract_turn_context(hook_payload)
    ctx["play"] = True
    ctx["volume"] = current_volume()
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


def read_stdin_json() -> dict[str, Any]:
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
    subprocess.run(["afplay", "-v", current_volume(), clip], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
