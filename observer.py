"""Experimental Beta: Ambient Local-First Observer, Silence Gate & Rolling Memory.

100% OFF by default (`enabled: false`). When disabled, no polling thread runs,
no files are scanned, no SQLite rows are written, and no API calls are made.

Tiers:
  - Tier A (zero macOS permissions): Cross-session Claude Code supervisor watching
    ~/.claude/projects/*/*.jsonl for file collisions across concurrent sessions,
    consecutive tool retry loops (>=3 errors), and stalled unanswered tool calls.
  - Tier B (optional, opt-in): Receives privacy-filtered, diff-gated Vision OCR
    text deltas from MultiplicityMenuBar.app (POST /observer/ingest).
  - Rolling 24-hour SQLite FTS5 memory (~/.claude/sounds/observer_memory.db) with
    automatic expiry and 1-click wipe.
  - Local-first Silence Gate + optional Claude frontier escalation via the official
    `anthropic` SDK (`claude-haiku-5-5`, `claude-sonnet-5-5`, `claude-opus-5-5`,
    `claude-fable-5-2`).
"""
from __future__ import annotations

import collections
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable

BASE = Path.home() / ".claude" / "sounds"
MEMORY_DB_PATH = BASE / "observer_memory.db"
CLAUDE_PROJECTS_DIR = Path.home() / ".claude" / "projects"

FRONTIER_MODELS = (
    "claude-haiku-5-5",
    "claude-sonnet-5-5",
    "claude-opus-5-5",
    "claude-fable-5-2",
)
# Models that support server-side refusal fallback beta
_FALLBACK_MODELS = {"claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2"}

DEFAULT_OBSERVER_CONFIG: dict[str, Any] = {
    "enabled": False,
    "watch_sessions": True,
    "watch_screen_ocr": False,
    "memory_enabled": True,
    "memory_retention_hours": 24,
    "backend": "local",  # "local" | "local-escalate" | "frontier"
    "escalation_model": "claude-opus-5-5",
    "speak_interventions": True,
    "cooldown_seconds": 600,
    "poll_interval_seconds": 12,
}

GATE_SYSTEM_PROMPT = """You are the Silence Gate for Multiplicity — a calm, benevolent ambient co-pilot for a human software engineer (callsign: {callsign}).

Your default decision is SILENCE. Only recommend interrupting when an event has concrete, high-confidence, time-sensitive value (such as two concurrent Claude Code sessions colliding on the same file, an agent stuck in a repeated error loop, a stalled approval prompt blocking progress, or a clear factual catch).

Rules:
- Be strictly objective and grounded in the observed event.
- ZERO flattery, ZERO paternalism ("take a break", "hydrate"), ZERO contrastive negation ("not X, Y"), ZERO LLM clichés ("clean", "seamless", "robust", "delve").
- Return ONLY a compact JSON object with keys:
  {{"intervene": true|false, "urgency": "silent"|"badge"|"speak", "message": "<1-2 crisp sentences, <=24 words, ending with 'Returning to {callsign}.' if urgency is speak>"}}
- If nothing requires attention, return: {{"intervene": false, "urgency": "silent", "message": ""}}"""

MEMORY_QA_SYSTEM_PROMPT = """You answer brief questions from Origin using ONLY the recent 24-hour local activity timeline provided.
- Be objective, factual, and concise (1-3 short sentences, plain spoken English, no markdown).
- If the timeline does not contain the answer, say so plainly.
- Zero flattery, zero paternalism, zero contrastive negation, no 'clean'."""


# =============================================================================
# Rolling 24-Hour SQLite FTS5 Memory Store
# =============================================================================

class MemoryStore:
    """Local-only rolling SQLite FTS5 ring buffer with automatic time-based expiry."""

    def __init__(self, db_path: Path = MEMORY_DB_PATH):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        if not self._initialized:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    source TEXT NOT NULL,
                    app TEXT NOT NULL DEFAULT '',
                    project TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL DEFAULT '',
                    raw_text TEXT NOT NULL DEFAULT ''
                )"""
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts)")
            conn.execute(
                """CREATE VIRTUAL TABLE IF NOT EXISTS events_fts
                   USING fts5(summary, raw_text, project, app, content='events', content_rowid='id')"""
            )
            conn.execute(
                """CREATE TRIGGER IF NOT EXISTS events_ai AFTER INSERT ON events BEGIN
                    INSERT INTO events_fts(rowid, summary, raw_text, project, app)
                    VALUES (new.id, new.summary, new.raw_text, new.project, new.app);
                END"""
            )
            conn.execute(
                """CREATE TRIGGER IF NOT EXISTS events_ad AFTER DELETE ON events BEGIN
                    INSERT INTO events_fts(events_fts, rowid, summary, raw_text, project, app)
                    VALUES ('delete', old.id, old.summary, old.raw_text, old.project, old.app);
                END"""
            )
            conn.commit()
            self._initialized = True
        return conn

    def add(self, source: str, summary: str, raw_text: str = "", app: str = "", project: str = "", ts: float | None = None) -> int:
        now = float(ts if ts is not None else time.time())
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    "INSERT INTO events(ts, source, app, project, summary, raw_text) VALUES (?, ?, ?, ?, ?, ?)",
                    (now, source, app[:120], project[:120], summary[:600], raw_text[:4000]),
                )
                return int(cur.lastrowid or 0)

    def prune(self, retention_hours: float = 24.0) -> int:
        cutoff = time.time() - max(1.0, float(retention_hours)) * 3600.0
        with self._lock:
            if not self.db_path.exists():
                return 0
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM events WHERE ts < ?", (cutoff,))
                return int(cur.rowcount or 0)

    def search(self, query: str, limit: int = 12) -> list[dict[str, Any]]:
        tokens = re.findall(r"[a-zA-Z0-9_]{2,}", query)
        with self._lock:
            if not self.db_path.exists():
                return []
            with self._connect() as conn:
                rows: list[tuple[Any, ...]] = []
                if tokens:
                    fts_q = " OR ".join(f'"{t}"' for t in tokens[:8])
                    try:
                        rows = conn.execute(
                            """SELECT e.ts, e.source, e.app, e.project, e.summary, e.raw_text
                               FROM events_fts f
                               JOIN events e ON e.id = f.rowid
                               WHERE events_fts MATCH ?
                               ORDER BY e.ts DESC
                               LIMIT ?""",
                            (fts_q, limit),
                        ).fetchall()
                    except sqlite3.OperationalError:
                        rows = []
                if len(rows) < limit:
                    recent = conn.execute(
                        """SELECT ts, source, app, project, summary, raw_text
                           FROM events ORDER BY ts DESC LIMIT ?""",
                        (limit,),
                    ).fetchall()
                    seen_ts = {r[0] for r in rows}
                    for r in recent:
                        if r[0] not in seen_ts:
                            rows.append(r)
                            seen_ts.add(r[0])
                        if len(rows) >= limit:
                            break
        return [
            {
                "ts": time.strftime("%H:%M:%S", time.localtime(r[0])),
                "age_min": round(max(0.0, (time.time() - r[0]) / 60.0), 1),
                "source": r[1],
                "app": r[2],
                "project": r[3],
                "summary": r[4],
                "raw_text": r[5][:500],
            }
            for r in rows
        ]

    def count(self) -> int:
        with self._lock:
            if not self.db_path.exists():
                return 0
            with self._connect() as conn:
                row = conn.execute("SELECT COUNT(*) FROM events").fetchone()
                return int(row[0]) if row else 0

    def wipe(self) -> None:
        with self._lock:
            self._initialized = False
            for suffix in ("", "-wal", "-shm"):
                p = Path(str(self.db_path) + suffix)
                p.unlink(missing_ok=True)


# =============================================================================
# Tier A: Cross-Session Claude Code Supervisor (Zero macOS Permissions)
# =============================================================================

class SessionSupervisor:
    """Scans active ~/.claude/projects/*/*.jsonl transcripts for concrete anomalies:
      1. Cross-session file collisions (two active sessions editing the same file)
      2. Repeated error retry loops (>=3 consecutive is_error tool_results)
      3. Stalled unanswered tool calls / permission prompts (>90s pending)
    """

    def __init__(self, projects_dir: Path = CLAUDE_PROJECTS_DIR):
        self.projects_dir = projects_dir
        self._seen_keys: dict[str, float] = {}

    def _should_emit(self, dedup_key: str, window_s: float = 600.0) -> bool:
        now = time.time()
        self._seen_keys = {k: ts for k, ts in self._seen_keys.items() if now - ts < 3600.0}
        last = self._seen_keys.get(dedup_key)
        if last is not None and (now - last) < window_s:
            return False
        self._seen_keys[dedup_key] = now
        return True

    def scan(self, active_window_s: float = 900.0) -> list[dict[str, Any]]:
        if not self.projects_dir.is_dir():
            return []

        now = time.time()
        active_files: list[tuple[Path, float]] = []
        for p in self.projects_dir.glob("*/*.jsonl"):
            try:
                mt = p.stat().st_mtime
                if now - mt <= active_window_s:
                    active_files.append((p, mt))
            except OSError:
                continue

        # Track file_path -> list of (session_id, project, mtime)
        edits_by_file: dict[str, list[tuple[str, str, float]]] = collections.defaultdict(list)
        findings: list[dict[str, Any]] = []

        for path, mtime in active_files:
            sid = path.stem
            proj_slug = path.parent.name
            project = proj_slug.split("-")[-1] if "-" in proj_slug else proj_slug

            try:
                with open(path, "rb") as f:
                    f.seek(0, os.SEEK_END)
                    sz = f.tell()
                    f.seek(max(0, sz - 96_000))
                    tail = f.read().decode("utf-8", errors="ignore")
            except OSError:
                continue

            recent_errors = 0
            pending_tool: tuple[str, str] | None = None
            last_event_is_tool_use = False
            touched_files: set[str] = set()

            for line in tail.splitlines():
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
                if not isinstance(content, list):
                    continue

                if role == "assistant":
                    t_uses = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
                    if t_uses:
                        last_event_is_tool_use = True
                        for tu in t_uses:
                            name = str(tu.get("name", ""))
                            inp = tu.get("input") if isinstance(tu.get("input"), dict) else {}
                            if name in ("Edit", "Write", "NotebookEdit"):
                                fp = str(inp.get("file_path", "")).strip()
                                if fp:
                                    touched_files.add(fp)
                            pending_tool = (name, str(inp.get("command") or inp.get("file_path") or "")[:120])
                    else:
                        last_event_is_tool_use = False
                        pending_tool = None
                elif role == "user":
                    t_res = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]
                    if t_res:
                        last_event_is_tool_use = False
                        pending_tool = None
                        if any(b.get("is_error") is True for b in t_res):
                            recent_errors += 1
                        else:
                            recent_errors = 0

            for fp in touched_files:
                edits_by_file[fp].append((sid, project, mtime))

            # Anomaly 1: Stuck retry loop (>=3 consecutive tool errors in an active session)
            if recent_errors >= 3 and (now - mtime) < 240.0:
                if self._should_emit(f"loop:{sid}:{recent_errors // 3}", window_s=480.0):
                    findings.append({
                        "kind": "retry_loop",
                        "priority": "high",
                        "project": project,
                        "summary": f"Claude session in {project} hit {recent_errors} consecutive tool errors.",
                        "raw_text": f"session={sid} project={project} consecutive_errors={recent_errors}",
                    })

            # Anomaly 2: Stalled unanswered tool call / pending approval (>90s, <10m)
            age = now - mtime
            if last_event_is_tool_use and pending_tool and 90.0 <= age <= 600.0:
                if self._should_emit(f"stalled:{sid}:{pending_tool[0]}", window_s=420.0):
                    findings.append({
                        "kind": "stalled_approval",
                        "priority": "medium",
                        "project": project,
                        "summary": f"A session in {project} has been waiting {int(age)}s on tool {pending_tool[0]}.",
                        "raw_text": f"session={sid} tool={pending_tool[0]} target={pending_tool[1]}",
                    })

        # Anomaly 3: Cross-session file collision (2+ distinct sessions editing same file!)
        for fp, entries in edits_by_file.items():
            distinct_sids = {e[0] for e in entries}
            if len(distinct_sids) >= 2:
                fname = Path(fp).name
                proj = entries[0][1]
                if self._should_emit(f"collision:{fp}", window_s=300.0):
                    findings.append({
                        "kind": "file_collision",
                        "priority": "urgent",
                        "project": proj,
                        "summary": f"Two active Claude sessions both edited {fname} in {proj}.",
                        "raw_text": f"file={fp} sessions={sorted(distinct_sids)}",
                    })

        return findings


# =============================================================================
# Optional Frontier Claude Client (Official Anthropic SDK, Local-First Fallback)
# =============================================================================

def call_frontier_claude(
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int = 512,
) -> str:
    """Call Claude via the official `anthropic` Python SDK (reads ant auth login or ANTHROPIC_API_KEY).

    Follows Claude 5 API rules:
      - No temperature/top_p on Claude 5 models.
      - Uses output_config.effort for reasoning depth (no budget_tokens, no disabled thinking on Opus/Sonnet/Fable).
      - Enables server-side refusal fallbacks on supported models.
      - Checks stop_reason before reading text blocks.
    """
    import anthropic

    if model not in FRONTIER_MODELS:
        model = "claude-opus-5-5"

    effort_map = {
        "claude-haiku-5-5": "low",
        "claude-sonnet-5-5": "low",
        "claude-opus-5-5": "medium",
        "claude-fable-5-2": "high",
    }
    effort = effort_map.get(model, "medium")

    client = anthropic.Anthropic(timeout=20.0)
    try:
        if model in _FALLBACK_MODELS:
            resp = client.beta.messages.create(
                model=model,
                max_tokens=max_tokens,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                output_config={"effort": effort},
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
        else:
            resp = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                output_config={"effort": effort},
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
    except anthropic.AuthenticationError as e:
        raise RuntimeError("Anthropic credentials missing or invalid (run `ant auth login` or set ANTHROPIC_API_KEY)") from e
    except anthropic.PermissionDeniedError as e:
        raise RuntimeError(f"Anthropic permission denied for {model}") from e
    except anthropic.RateLimitError as e:
        raise RuntimeError("Anthropic rate limit reached") from e
    except anthropic.BadRequestError as e:
        raise RuntimeError(f"Anthropic bad request: {e.message}") from e
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"Anthropic API status {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise RuntimeError("Anthropic connection error") from e

    if resp.stop_reason == "refusal":
        return ""

    parts = [b.text for b in resp.content if getattr(b, "type", None) == "text" and getattr(b, "text", None)]
    return "\n".join(parts).strip()


def _parse_gate_json(raw: str) -> dict[str, Any]:
    txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    m = re.search(r"\{.*\}", txt, flags=re.S)
    if not m:
        return {"intervene": False, "urgency": "silent", "message": ""}
    try:
        obj = json.loads(m.group(0))
        intervene = bool(obj.get("intervene", False))
        urgency = str(obj.get("urgency", "silent")).lower()
        if urgency not in ("silent", "badge", "speak"):
            urgency = "badge" if intervene else "silent"
        msg = str(obj.get("message", "")).strip()
        if not msg:
            intervene = False
            urgency = "silent"
        return {"intervene": intervene, "urgency": urgency, "message": msg}
    except Exception:
        return {"intervene": False, "urgency": "silent", "message": ""}


# =============================================================================
# Ambient Observer Coordinator (Dormant When enabled=False)
# =============================================================================

class AmbientObserver:
    """Coordinates Tier A supervisor, Tier B OCR ingestion, rolling 24h memory, and Silence Gate."""

    def __init__(
        self,
        *,
        local_llm_fn: Callable[[str, str, int], str],
        speak_fn: Callable[[str, str], None],
        get_callsign_fn: Callable[[], str],
        initial_config: dict[str, Any] | None = None,
        memory_path: Path = MEMORY_DB_PATH,
    ):
        self._local_llm = local_llm_fn
        self._speak = speak_fn
        self._get_callsign = get_callsign_fn

        self.config: dict[str, Any] = dict(DEFAULT_OBSERVER_CONFIG)
        if initial_config:
            self.update_config(initial_config)

        self.memory = MemoryStore(memory_path)
        self.supervisor = SessionSupervisor()
        self.insights: collections.deque[dict[str, Any]] = collections.deque(maxlen=20)
        self.unread_badge: dict[str, Any] | None = None
        self.last_spoken_ts: float = 0.0
        self.last_error: str | None = None

        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

        if self.config["enabled"]:
            self._start_thread()

    def get_config(self) -> dict[str, Any]:
        return dict(self.config)

    def get_status(self) -> dict[str, Any]:
        return {
            "config": self.get_config(),
            "running": bool(self._thread and self._thread.is_alive() and self.config["enabled"]),
            "memory_events": self.memory.count() if self.config["memory_enabled"] else 0,
            "unread_badge": self.unread_badge,
            "insights_count": len(self.insights),
            "last_error": self.last_error,
        }

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            was_enabled = bool(self.config["enabled"])
            for k in ("enabled", "watch_sessions", "watch_screen_ocr", "memory_enabled", "speak_interventions"):
                if k in patch:
                    self.config[k] = bool(patch[k])
            if patch.get("backend") in ("local", "local-escalate", "frontier"):
                self.config["backend"] = str(patch["backend"])
            if patch.get("escalation_model") in FRONTIER_MODELS:
                self.config["escalation_model"] = str(patch["escalation_model"])
            if "cooldown_seconds" in patch:
                self.config["cooldown_seconds"] = max(30, int(patch["cooldown_seconds"]))
            if "poll_interval_seconds" in patch:
                self.config["poll_interval_seconds"] = max(5, int(patch["poll_interval_seconds"]))
            if "memory_retention_hours" in patch:
                self.config["memory_retention_hours"] = max(1, int(patch["memory_retention_hours"]))

            now_enabled = bool(self.config["enabled"])
            if now_enabled and not was_enabled:
                self._start_thread()
            elif not now_enabled and was_enabled:
                self._stop_thread()
            return dict(self.config)

    def _start_thread(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, name="multiplicity-observer", daemon=True)
        self._thread.start()
        print("[observer] Experimental ambient observer STARTED", flush=True)

    def _stop_thread(self) -> None:
        self._stop_evt.set()
        print("[observer] Experimental ambient observer STOPPED", flush=True)

    def _loop(self) -> None:
        last_prune = 0.0
        while not self._stop_evt.is_set() and self.config["enabled"]:
            try:
                now = time.time()
                if self.config["memory_enabled"] and (now - last_prune) > 900.0:
                    self.memory.prune(self.config["memory_retention_hours"])
                    last_prune = now

                if self.config["watch_sessions"]:
                    for finding in self.supervisor.scan():
                        self.process_event(
                            source="claude_session",
                            summary=finding["summary"],
                            raw_text=finding["raw_text"],
                            project=finding.get("project", ""),
                            priority=finding.get("priority", "medium"),
                        )
            except Exception as e:
                self.last_error = str(e)
                print(f"[observer] Loop error: {e}", flush=True)

            self._stop_evt.wait(timeout=float(self.config.get("poll_interval_seconds", 12)))

    def _run_llm(self, system_prompt: str, user_prompt: str, *, mode: str, max_tokens: int = 200) -> tuple[str, str]:
        """Run local-first or frontier LLM according to backend setting; falls back cleanly to local."""
        backend = self.config["backend"]
        f_model = self.config["escalation_model"]

        if mode == "frontier" or backend == "frontier":
            try:
                out = call_frontier_claude(f_model, system_prompt, user_prompt, max_tokens=max_tokens)
                self.last_error = None
                return out, f_model
            except Exception as e:
                self.last_error = str(e)
                print(f"[observer] Frontier fallback to local ({e})", flush=True)
                return self._local_llm(system_prompt, user_prompt, max_tokens), "local"

        return self._local_llm(system_prompt, user_prompt, max_tokens), "local"

    def process_event(
        self,
        *,
        source: str,
        summary: str,
        raw_text: str = "",
        app: str = "",
        project: str = "",
        priority: str = "low",
    ) -> dict[str, Any]:
        """Store event in rolling memory (if enabled) and run the Silence Gate."""
        if not self.config["enabled"]:
            return {"ignored": "observer disabled"}

        if self.config["memory_enabled"]:
            self.memory.add(source=source, summary=summary, raw_text=raw_text, app=app, project=project)

        # Routine screen OCR diffs only wake the Silence Gate if they contain actionable signals
        if source == "screen_ocr" and priority == "low":
            if not re.search(r"\b(error|exception|traceback|failed|fatal|panic|oom|cuda|conflict|merge)\b", raw_text, re.I):
                return {"stored": True, "urgency": "silent"}

        callsign = self._get_callsign()
        sys_p = GATE_SYSTEM_PROMPT.format(callsign=callsign)
        recent_ctx = self.memory.search(summary, limit=4) if self.config["memory_enabled"] else []
        ctx_blob = "\n".join(f"- [{r['ts']}] ({r['source']}) {r['summary']}" for r in recent_ctx)
        user_p = (
            f"New event (source={source}, priority={priority}, app={app}, project={project}):\n"
            f"Summary: {summary}\n"
            f"Details: {raw_text[:800]}\n\n"
            f"Recent rolling context:\n{ctx_blob}\n\n"
            f"Decide whether to stay silent, show a quiet menu bar badge, or speak an intervention:"
        )

        # Step 1: Local-first gate (or direct frontier)
        backend = self.config["backend"]
        raw_gate, used_model = self._run_llm(
            sys_p, user_p, mode=("frontier" if backend == "frontier" else "local"), max_tokens=140
        )
        verdict = _parse_gate_json(raw_gate)

        # Step 2: Optional local-then-frontier escalation ONLY when local gate thinks it matters!
        if verdict["intervene"] and backend == "local-escalate":
            esc_raw, used_model = self._run_llm(sys_p, user_p, mode="frontier", max_tokens=180)
            esc_verdict = _parse_gate_json(esc_raw)
            verdict = esc_verdict

        if not verdict["intervene"] or verdict["urgency"] == "silent":
            return {"stored": True, "urgency": "silent", "model": used_model}

        # Enforce cooldown so unsolicited speech can never become spammy
        now = time.time()
        min_cd = 120.0 if priority == "urgent" else float(self.config["cooldown_seconds"])
        effective_urgency = verdict["urgency"]
        if effective_urgency == "speak":
            muted = (BASE / ".muted").exists() or (BASE / ".auto_muted").exists()
            if muted or not self.config["speak_interventions"] or (now - self.last_spoken_ts) < min_cd:
                effective_urgency = "badge"

        insight = {
            "ts": time.strftime("%H:%M:%S"),
            "source": source,
            "project": project,
            "urgency": effective_urgency,
            "model": used_model,
            "message": verdict["message"],
        }
        self.insights.append(insight)
        self.unread_badge = insight

        if effective_urgency == "speak":
            self.last_spoken_ts = now
            outcome = "failure" if priority in ("high", "urgent") else "open"
            try:
                self._speak(verdict["message"], outcome)
            except Exception as e:
                self.last_error = str(e)

        return insight

    def ask_memory(self, question: str, *, speak: bool = False) -> dict[str, Any]:
        """Answer a natural-language question from the rolling 24h local memory."""
        q = question.strip()
        if not q:
            raise ValueError("Missing question")
        hits = self.memory.search(q, limit=14)
        if not hits:
            ans = "No recent activity has been recorded in the rolling memory yet."
            used = "none"
        else:
            timeline = "\n".join(
                f"[{h['ts']} | {h['age_min']}m ago | {h['source']} | {h['app'] or h['project']}] {h['summary']} :: {h['raw_text'][:220]}"
                for h in hits
            )
            prompt = f"Rolling 24-hour local timeline:\n{timeline}\n\nQuestion from Origin: {q}\nAnswer concisely:"
            backend = self.config["backend"]
            mode = "frontier" if backend in ("frontier", "local-escalate") else "local"
            ans, used = self._run_llm(MEMORY_QA_SYSTEM_PROMPT, prompt, mode=mode, max_tokens=220)
            ans = re.sub(r"<think>.*?</think>", "", ans, flags=re.S).strip()

        if speak and ans:
            try:
                self._speak(ans, "success")
            except Exception:
                pass
        return {"question": q, "answer": ans, "model": used, "matches": len(hits)}

    def clear_badge(self) -> None:
        self.unread_badge = None

    def wipe_memory(self) -> dict[str, Any]:
        self.memory.wipe()
        self.insights.clear()
        self.unread_badge = None
        return {"wiped": True}
