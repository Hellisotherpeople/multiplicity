#!/usr/bin/env python3
"""Claude Code Stop & Notification hook audio dispatcher with turn-telemetry extraction.

Features:
  - Respects manual mute (~/.claude/sounds/.muted), mic-active auto-mute
    (~/.claude/sounds/.auto_muted), and live menu bar volume (~/.claude/sounds/.volume).
  - Plays an immediate soft onset chime (Aadd9 done vs Asus2 open/approval) the
    millisecond the hook fires while the local MLX daemon renders the spoken mosaic.
  - Extracts objective turn telemetry from transcript_path (tool_calls, edit_calls,
    parallel_max, needs_decision, turn_seconds, turn_type).
  - Supports `--event notification` for Claude Code Notification hooks (permission
    prompts and elicitation dialogs).
  - Seamless offline fallback to shuffled static clips (~/.claude/sounds/{custom,titanfall}).
"""
from __future__ import annotations

import datetime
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
CHIMES_DIR = BASE / "chimes"
QUEUE_FILE = BASE / ".queue.json"
MUTE_FILE = BASE / ".muted"
AUTO_MUTE_FILE = BASE / ".auto_muted"
VOL_FILE = BASE / ".volume"
CONFIG_FILE = BASE / "config.json"
DAEMON_URL = os.environ.get("TITAN_DAEMON_URL", "http://127.0.0.1:7274").rstrip("/")
MODE = os.environ.get("CLAUDE_SOUND_MODE", "auto").lower()
DYNAMIC_RATIO = float(os.environ.get("CLAUDE_SOUND_DYNAMIC_RATIO", "1.0"))
VOICE_FILTER = os.environ.get("CLAUDE_SOUND_VOICE", "").strip().lower()


def load_config() -> dict[str, Any]:
    try:
        if CONFIG_FILE.exists():
            return json.loads(CONFIG_FILE.read_text())
    except Exception:
        pass
    return {}


def current_volume() -> str:
    try:
        if VOL_FILE.exists():
            v = float(VOL_FILE.read_text().strip())
            if 0.0 <= v <= 1.5:
                return f"{v:.2f}"
    except Exception:
        pass
    return os.environ.get("CLAUDE_SOUND_VOL", "0.65")


def is_muted() -> bool:
    return MODE == "off" or MUTE_FILE.exists() or AUTO_MUTE_FILE.exists()


def play_instant_chime(outcome: str, volume: str) -> None:
    fname = "chime_fail.wav" if outcome == "failure" else ("chime_open.wav" if outcome == "open" else "chime_done.wav")
    chime = CHIMES_DIR / fname
    if chime.exists():
        try:
            subprocess.Popen(
                ["afplay", "-v", volume, str(chime)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass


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


def _tool_use_blocks(content: object) -> list[dict[str, Any]]:
    if not isinstance(content, list):
        return []
    return [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]


def _detect_bash_actions(cmd: str, done: set[str]) -> None:
    c = cmd.lower()
    if re.search(r"\b(pytest|unittest|cargo\s+test|npm\s+test|pnpm\s+test|yarn\s+test|go\s+test|vitest|jest|ctest|test_)\b", c):
        done.add("ran_tests")
    if re.search(r"\bgit\s+commit\b", c):
        done.add("committed")
    if re.search(r"\b(git\s+push|gh\s+pr\s+create|gh\s+release\s+create)\b", c):
        done.add("pushed")
    if re.search(r"\b(swiftc|cargo\s+build|npm\s+run\s+build|make\b|docker\s+build|install\.sh|install_menubar\.sh)\b", c):
        done.add("built_and_installed")
    if re.search(r"\b(benchmark|bench|profile|timeit)\b", c):
        done.add("benchmarked")


def _ends_with_question(text: str) -> bool:
    t = text.strip()
    return bool(t and t[-260:].strip().endswith("?"))


def _parse_iso_ts(val: object) -> float | None:
    if not isinstance(val, str) or not val:
        return None
    try:
        return datetime.datetime.fromisoformat(val.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def _has_tool_error(content: object) -> bool:
    """Detect whether a user tool_result message reported an execution error or non-zero exit."""
    if not isinstance(content, list):
        return False
    for b in content:
        if not isinstance(b, dict) or b.get("type") != "tool_result":
            continue
        if b.get("is_error") is True:
            return True
        c = str(b.get("content", ""))
        if re.search(r"\bExit code [1-9]\d*\b|FAILED\b", c):
            return True
    return False


def _text_signals_failure(text: str) -> bool:
    t = text.lower()
    return bool(
        re.search(
            r"\b(tests? failed|build failed|compilation failed|syntaxerror|traceback|could not complete|aborted with error)\b",
            t,
        )
    )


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
    last_tool_errored = False
    saw_tool_result = False
    already_done: set[str] = set()
    end_ts: float | None = None
    start_ts: float | None = None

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
                ts = _parse_iso_ts(obj.get("timestamp"))
                msg = obj.get("message") if isinstance(obj.get("message"), dict) else obj
                role = msg.get("role") or obj.get("type")
                content = msg.get("content")
                txt = _extract_text(content)

                if role == "assistant":
                    if end_ts is None and ts is not None:
                        end_ts = ts
                    blocks = _tool_use_blocks(content)
                    if blocks:
                        tool_calls += len(blocks)
                        parallel_max = max(parallel_max, len(blocks))
                        for blk in blocks:
                            tn = str(blk.get("name", ""))
                            if tn in ("Edit", "Write", "NotebookEdit"):
                                edit_calls += 1
                                already_done.add("edited_files")
                            elif tn == "Bash":
                                inp = blk.get("input")
                                if isinstance(inp, dict) and isinstance(inp.get("command"), str):
                                    _detect_bash_actions(inp["command"], already_done)
                            if tn in ("Agent", "Workflow"):
                                parallel_max = max(parallel_max, 2)
                            if tn == "AskUserQuestion":
                                asked_user = True
                    if txt and not last_assistant:
                        raw_assistant = txt
                        last_assistant = _strip_noise(txt)[:700]
                elif role == "user":
                    if not saw_tool_result and isinstance(content, list) and any(
                        isinstance(b, dict) and b.get("type") == "tool_result" for b in content
                    ):
                        saw_tool_result = True
                        last_tool_errored = _has_tool_error(content)
                    if txt:
                        last_user = _strip_noise(txt)[:450]
                        if ts is not None:
                            start_ts = ts
                        break
        except Exception:
            pass

    if not last_assistant and isinstance(hook_payload.get("last_assistant_message"), str):
        raw_assistant = hook_payload["last_assistant_message"]
        last_assistant = _strip_noise(raw_assistant)[:700]

    # Also infer completed actions from the final assistant reply text (covers fallback/direct payloads)
    low_a = raw_assistant.lower()
    if re.search(r"\b(pushed to|git push|pushed .* to github|synced with origin/main)\b", low_a):
        already_done.update({"committed", "pushed"})
    if re.search(r"\b(\d+/\d+ passed|\d+ passed|all tests? pass|pytest passed|tests? failed)\b", low_a):
        already_done.add("ran_tests")
    if re.search(r"\b(installed and launched|reloaded|compiled|live now)\b", low_a):
        already_done.add("built_and_installed")

    needs_decision = asked_user or _ends_with_question(raw_assistant)
    is_failure = last_tool_errored or _text_signals_failure(raw_assistant)
    outcome = "failure" if is_failure else ("open" if needs_decision else "success")
    assistant_chars = len(raw_assistant)
    turn_seconds = max(0.0, round(end_ts - start_ts, 2)) if (start_ts is not None and end_ts is not None) else None

    if parallel_max >= 2:
        turn_type = "parallel"
    elif tool_calls == 0 and assistant_chars < 450:
        turn_type = "quick"
    else:
        turn_type = "substantial"

    telemetry: dict[str, Any] = {
        "turn_type": turn_type,
        "outcome": outcome,
        "tool_calls": tool_calls,
        "edit_calls": edit_calls,
        "parallel_max": parallel_max,
        "assistant_chars": assistant_chars,
        "needs_decision": needs_decision,
        "already_done": sorted(already_done),
    }
    if turn_seconds is not None:
        telemetry["turn_seconds"] = turn_seconds

    return {
        "user": last_user,
        "assistant": last_assistant,
        "project": project,
        "telemetry": telemetry,
    }


def post_json(endpoint: str, payload: dict[str, Any], timeout: float = 25.0, print_info: bool = False) -> bool:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{DAEMON_URL}{endpoint}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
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
    if is_muted():
        return 0
    if "--list" in sys.argv:
        for c in all_clips():
            print(c)
        return 0

    print_info = "--print" in sys.argv
    force_static = "--static" in sys.argv
    event = "stop"
    if "--event" in sys.argv:
        idx = sys.argv.index("--event")
        if idx + 1 < len(sys.argv):
            event = sys.argv[idx + 1].strip().lower()

    payload = read_stdin_json()
    vol = current_volume()
    cfg = load_config()
    want_chime = bool(cfg.get("instant_chime", True))

    if event in ("notification", "stop_failure"):
        outcome = "failure" if event == "stop_failure" else "open"
        if want_chime:
            play_instant_chime(outcome, volume=vol)
        project = Path(payload["cwd"]).name if isinstance(payload.get("cwd"), str) and payload.get("cwd") else ""
        ntype = "failure" if event == "stop_failure" else str(payload.get("notification_type") or payload.get("matcher") or "permission_prompt")
        post_json(
            "/notify",
            {"notification_type": ntype, "project": project, "play": True, "volume": vol},
            timeout=15.0,
            print_info=print_info,
        )
        return 0

    ctx = extract_turn_context(payload)
    telem = ctx["telemetry"]
    outcome = str(telem.get("outcome", "success"))
    project = str(ctx.get("project", ""))

    # Per-project profile check (e.g., quiet chime-only mode in work repos)
    proj_profiles = cfg.get("projects") if isinstance(cfg.get("projects"), dict) else {}
    proj_cfg = proj_profiles.get(project) if isinstance(proj_profiles.get(project), dict) else {}
    if proj_cfg.get("chime_only") is True:
        play_instant_chime(outcome, volume=vol)
        return 0

    # Minimum turn duration threshold: if configured > 0 and turn was shorter, play only the soft chime
    min_secs = float(cfg.get("min_turn_seconds", 0.0) or 0.0)
    t_secs = telem.get("turn_seconds")
    if min_secs > 0.0 and isinstance(t_secs, (int, float)) and t_secs < min_secs:
        play_instant_chime(outcome, volume=vol)
        return 0

    if not force_static and MODE == "auto" and random.random() <= DYNAMIC_RATIO:
        if want_chime:
            play_instant_chime(outcome, volume=vol)
        ctx["play"] = True
        ctx["volume"] = vol
        if VOICE_FILTER and VOICE_FILTER != "auto":
            ctx["titan"] = VOICE_FILTER
        if post_json("/speak", ctx, timeout=25.0, print_info=print_info):
            return 0

    clip = next_static_clip()
    if not clip:
        return 0
    if print_info:
        print(clip)
    subprocess.run(["afplay", "-v", vol, clip], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
