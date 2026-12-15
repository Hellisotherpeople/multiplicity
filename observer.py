"""Experimental Beta: Ambient Local-First Observer, Hybrid Memory, Spend Guard & Log Watcher.

100% OFF by default (`enabled: false`). When disabled, no polling thread runs,
no files are scanned, no SQLite rows are written, and no API calls are made.

v5.0 Upgrades:
  - Hybrid Semantic + FTS5 Memory: combines SQLite FTS5 keyword matching with a
    256-dim concept-expanded hashed semantic vector index (pure NumPy, ~0.2 ms,
    0 GB extra GPU RAM) so queries like "GPU memory crash" match "CUDA OOM".
  - Feedback-Tuned Silence Gate: stores user "useful" / "noisy" votes in SQLite
    and injects recent rated examples into GATE_SYSTEM_PROMPT for personal calibration.
  - Frontier Spend Meter & Hard Daily Cap: tracks real Claude 5 input/output token
    costs in SQLite and auto-downgrades to local Qwen3.5-4B when `daily_budget_usd`
    is reached.
  - Tier A+ Background Job / Log Watcher (`LogWatcher`): tails any user-configured
    log paths (e.g. local or mounted/synced GPU training/vLLM logs) for crashes,
    OOMs, or completions without needing Screen OCR on.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

BASE = Path.home() / ".claude" / "sounds"
MEMORY_DB_PATH = BASE / "observer_memory.db"
CLAUDE_PROJECTS_DIR = Path.home() / ".claude" / "projects"

FRONTIER_MODELS = (
    "claude-haiku-5-5",
    "claude-sonnet-5-5",
    "claude-opus-5-5",
    "claude-fable-5-2",
)
# Exact Claude 5 first-party API rates ($ per 1M tokens: input, output)
FRONTIER_PRICING_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-fable-5-2": (8.00, 40.00),
}
_FALLBACK_MODELS = {"claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2"}

DEFAULT_OBSERVER_CONFIG: dict[str, Any] = {
    "enabled": False,
    "watch_sessions": True,
    "watch_screen_ocr": False,
    "watch_logs": [],  # list of file paths to tail for completion / crash / OOM
    "memory_enabled": True,
    "memory_retention_hours": 24,
    "backend": "local",  # "local" | "local-escalate" | "frontier"
    "escalation_model": "claude-opus-5-5",
    "daily_budget_usd": 1.00,
    "speak_interventions": True,
    "cooldown_seconds": 600,
    "poll_interval_seconds": 12,
}

GATE_SYSTEM_PROMPT = """You are the Silence Gate for Multiplicity — a calm, benevolent ambient co-pilot for a human software engineer (callsign: {callsign}).

Your default decision is SILENCE. Only recommend interrupting when an event has concrete, high-confidence, time-sensitive value (such as two concurrent Claude Code sessions colliding on the same file, an agent stuck in a repeated error loop, a stalled approval prompt blocking progress, a background GPU/training job crashing or finishing, or a clear factual catch).
{calibration}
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
# Lightweight Concept-Expanded Semantic Hashing (Pure NumPy, 0 GB GPU RAM)
# =============================================================================

_SEMANTIC_CONCEPTS: list[tuple[str, set[str]]] = [
    ("c_oom",      {"oom", "memory", "vram", "cuda", "out", "allocation", "ram", "gpu", "malloc", "killed"}),
    ("c_crash",    {"crash", "crashed", "error", "exception", "traceback", "fatal", "panic", "segfault", "failed", "failure", "broken", "bug"}),
    ("c_test",     {"test", "tests", "pytest", "unittest", "assert", "assertion", "spec", "passed", "passing", "failing", "suite"}),
    ("c_git",      {"git", "commit", "push", "pushed", "pull", "branch", "merge", "conflict", "diff", "rebase", "pr", "repo"}),
    ("c_audio",    {"audio", "sound", "voice", "tts", "reverb", "shimmer", "chime", "mic", "microphone", "speaker", "volume", "mute"}),
    ("c_ml",       {"model", "llm", "vllm", "mlx", "train", "training", "eval", "epoch", "loss", "sampling", "minp", "logits", "weights", "inference"}),
    ("c_build",    {"build", "compile", "swiftc", "cargo", "make", "install", "package", "wheel", "deploy", "launchagent"}),
    ("c_perf",     {"slow", "fast", "latency", "speed", "benchmark", "profile", "timeout", "hang", "stalled", "stuck", "loop"}),
    ("c_net",      {"http", "port", "server", "daemon", "api", "request", "socket", "connection", "429", "500", "auth"}),
]
_TOKEN_TO_CONCEPTS: dict[str, list[str]] = collections.defaultdict(list)
for _cname, _words in _SEMANTIC_CONCEPTS:
    for _w in _words:
        _TOKEN_TO_CONCEPTS[_w].append(_cname)


def embed_text_fast(text: str, dim: int = 256) -> np.ndarray:
    """256-dim L2-normalized hashed word + char-trigram + dev-concept semantic vector."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9_]{2,}", text.lower())
    if not tokens:
        return vec

    def add_feature(feat: str, weight: float) -> None:
        h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[idx] += sign * weight

    for tok in tokens[:240]:
        add_feature(f"w:{tok}", 1.0)
        for c in _TOKEN_TO_CONCEPTS.get(tok, ()):
            add_feature(f"c:{c}", 1.6)
        if len(tok) >= 4:
            for i in range(min(len(tok) - 2, 10)):
                add_feature(f"g:{tok[i:i+3]}", 0.35)

    nrm = float(np.linalg.norm(vec))
    if nrm > 1e-6:
        vec /= nrm
    return vec


# =============================================================================
# Rolling 24-Hour Hybrid Semantic + FTS5 Memory, Feedback & Spend Store
# =============================================================================

class MemoryStore:
    """Local SQLite store holding 24h hybrid FTS5+vector memory, Silence Gate feedback, and Frontier spend."""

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
                    raw_text TEXT NOT NULL DEFAULT '',
                    vec BLOB
                )"""
            )
            # Migrate older v4 DBs that lack the `vec` column
            cols = {r[1] for r in conn.execute("PRAGMA table_info(events)").fetchall()}
            if "vec" not in cols:
                conn.execute("ALTER TABLE events ADD COLUMN vec BLOB")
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
            conn.execute(
                """CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    insight_id TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT '',
                    message TEXT NOT NULL,
                    rating TEXT NOT NULL
                )"""
            )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS spend (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    day TEXT NOT NULL,
                    model TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL
                )"""
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_spend_day ON spend(day)")
            conn.commit()
            self._initialized = True
        return conn

    def add(self, source: str, summary: str, raw_text: str = "", app: str = "", project: str = "", ts: float | None = None) -> int:
        now = float(ts if ts is not None else time.time())
        vec = embed_text_fast(f"{app} {project} {summary} {raw_text[:1200]}")
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    "INSERT INTO events(ts, source, app, project, summary, raw_text, vec) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (now, source, app[:120], project[:120], summary[:600], raw_text[:4000], vec.tobytes()),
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
        """Hybrid retrieval: combines FTS5 keyword hits + 256-dim semantic cosine similarity + recency."""
        tokens = re.findall(r"[a-zA-Z0-9_]{2,}", query)
        q_vec = embed_text_fast(query)
        with self._lock:
            if not self.db_path.exists():
                return []
            with self._connect() as conn:
                fts_ids: set[int] = set()
                if tokens:
                    fts_q = " OR ".join(f'"{t}"' for t in tokens[:8])
                    try:
                        for row in conn.execute(
                            "SELECT rowid FROM events_fts WHERE events_fts MATCH ? LIMIT 40",
                            (fts_q,),
                        ).fetchall():
                            fts_ids.add(int(row[0]))
                    except sqlite3.OperationalError:
                        pass

                # Scan last 400 rolling events (~24h) and rank by hybrid FTS + semantic cosine + recency
                candidates = conn.execute(
                    "SELECT id, ts, source, app, project, summary, raw_text, vec FROM events ORDER BY ts DESC LIMIT 400"
                ).fetchall()

        now = time.time()
        scored: list[tuple[float, tuple[Any, ...]]] = []
        q_norm = float(np.linalg.norm(q_vec))
        for row in candidates:
            eid, ts, _src, _app, _proj, _sum, _raw, vbytes = row
            sem = 0.0
            if q_norm > 1e-6 and vbytes:
                ev = np.frombuffer(vbytes, dtype=np.float32)
                if ev.shape == q_vec.shape:
                    sem = max(0.0, float(np.dot(q_vec, ev)))
            fts_bonus = 0.55 if int(eid) in fts_ids else 0.0
            recency = 0.12 * float(np.exp(-max(0.0, now - ts) / 7200.0))
            score = sem + fts_bonus + recency
            scored.append((score, row))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = [r for _, r in scored[:limit]]
        return [
            {
                "id": int(r[0]),
                "ts": time.strftime("%H:%M:%S", time.localtime(r[1])),
                "age_min": round(max(0.0, (now - r[1]) / 60.0), 1),
                "source": r[2],
                "app": r[3],
                "project": r[4],
                "summary": r[5],
                "raw_text": r[6][:500],
            }
            for r in top
        ]

    def recent(self, limit: int = 40) -> list[dict[str, Any]]:
        with self._lock:
            if not self.db_path.exists():
                return []
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT id, ts, source, app, project, summary, raw_text FROM events ORDER BY ts DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        now = time.time()
        return [
            {
                "id": int(r[0]),
                "ts": time.strftime("%H:%M:%S", time.localtime(r[1])),
                "age_min": round(max(0.0, (now - r[1]) / 60.0), 1),
                "source": r[2],
                "app": r[3],
                "project": r[4],
                "summary": r[5],
                "raw_text": r[6][:320],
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

    def add_feedback(self, insight_id: str, message: str, rating: str, source: str = "") -> None:
        if rating not in ("useful", "noisy"):
            raise ValueError("rating must be 'useful' or 'noisy'")
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO feedback(ts, insight_id, source, message, rating) VALUES (?, ?, ?, ?, ?)",
                    (time.time(), insight_id[:64], source[:64], message[:400], rating),
                )

    def recent_feedback(self, limit: int = 8) -> list[dict[str, str]]:
        with self._lock:
            if not self.db_path.exists():
                return []
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT rating, source, message FROM feedback ORDER BY ts DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [{"rating": r[0], "source": r[1], "message": r[2]} for r in rows]

    def record_spend(self, model: str, input_tokens: int, output_tokens: int) -> float:
        in_rate, out_rate = FRONTIER_PRICING_PER_MTOK.get(model, (4.0, 20.0))
        cost = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0
        day = time.strftime("%Y-%m-%d")
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO spend(ts, day, model, input_tokens, output_tokens, cost_usd) VALUES (?, ?, ?, ?, ?, ?)",
                    (time.time(), day, model, int(input_tokens), int(output_tokens), float(cost)),
                )
        return cost

    def spend_today(self) -> dict[str, Any]:
        day = time.strftime("%Y-%m-%d")
        with self._lock:
            if not self.db_path.exists():
                return {"day": day, "cost_usd": 0.0, "calls": 0, "input_tokens": 0, "output_tokens": 0}
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT COALESCE(SUM(cost_usd),0), COUNT(*), COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0) FROM spend WHERE day = ?",
                    (day,),
                ).fetchone()
        return {
            "day": day,
            "cost_usd": round(float(row[0]), 5),
            "calls": int(row[1]),
            "input_tokens": int(row[2]),
            "output_tokens": int(row[3]),
        }

    def wipe(self) -> None:
        with self._lock:
            self._initialized = False
            for suffix in ("", "-wal", "-shm"):
                Path(str(self.db_path) + suffix).unlink(missing_ok=True)


# =============================================================================
# Tier A: Cross-Session Claude Code Supervisor
# =============================================================================

class SessionSupervisor:
    """Scans active ~/.claude/projects/*/*.jsonl transcripts for collisions, retry loops, and stalls."""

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

            if recent_errors >= 3 and (now - mtime) < 240.0:
                if self._should_emit(f"loop:{sid}:{recent_errors // 3}", window_s=480.0):
                    findings.append({
                        "kind": "retry_loop",
                        "priority": "high",
                        "project": project,
                        "summary": f"Claude session in {project} hit {recent_errors} consecutive tool errors.",
                        "raw_text": f"session={sid} project={project} consecutive_errors={recent_errors}",
                    })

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
# Tier A+: Background Job / GPU Log Watcher
# =============================================================================

_LOG_CRASH_RE = re.compile(
    r"(CUDA out of memory|OutOfMemoryError|Traceback \(most recent call last\)|RuntimeError:|Segmentation fault|FATAL|Exit code [1-9]\d*|Killed)",
    re.I,
)
_LOG_DONE_RE = re.compile(
    r"(Training complete|Evaluation complete|Benchmark complete|All done|Finished in |100%\|.*\|.*\d+/\d+|Exit code 0\b|=== DONE ===)",
    re.I,
)


class LogWatcher:
    """Tails user-configured local/synced job log files for crashes, OOMs, or completions."""

    def __init__(self) -> None:
        self._offsets: dict[str, int] = {}

    def scan(self, paths: list[str]) -> list[dict[str, Any]]:
        findings: list[dict[str, Any]] = []
        for raw_p in paths:
            p_str = str(raw_p).strip()
            if not p_str:
                continue
            p = Path(p_str).expanduser()
            if not p.is_file():
                continue
            key = str(p.resolve())
            try:
                sz = p.stat().st_size
            except OSError:
                continue

            if key not in self._offsets:
                # Start tailing from current EOF (never replay old historical crashes on startup)
                self._offsets[key] = sz
                continue

            prev = self._offsets[key]
            if sz < prev:
                prev = 0  # log rotated/truncated
            if sz == prev:
                continue

            try:
                with open(p, "rb") as f:
                    f.seek(max(prev, sz - 32_768))
                    chunk = f.read(sz - f.tell()).decode("utf-8", errors="ignore")
                self._offsets[key] = sz
            except OSError:
                continue

            if not chunk.strip():
                continue

            m_crash = _LOG_CRASH_RE.search(chunk)
            if m_crash:
                line = next((l.strip() for l in chunk.splitlines() if m_crash.group(0) in l), m_crash.group(0))
                findings.append({
                    "kind": "log_crash",
                    "priority": "urgent",
                    "project": p.stem,
                    "summary": f"Background job log {p.name} reported a crash: {line[:140]}",
                    "raw_text": chunk[-800:],
                })
                continue

            m_done = _LOG_DONE_RE.search(chunk)
            if m_done:
                line = next((l.strip() for l in chunk.splitlines() if m_done.group(0) in l), m_done.group(0))
                findings.append({
                    "kind": "log_done",
                    "priority": "high",
                    "project": p.stem,
                    "summary": f"Background job log {p.name} finished: {line[:140]}",
                    "raw_text": chunk[-600:],
                })

        return findings


# =============================================================================
# Optional Frontier Claude Client (Official Anthropic SDK + Usage Metering)
# =============================================================================

def call_frontier_claude(
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int = 512,
) -> tuple[str, int, int]:
    """Call Claude via the official `anthropic` Python SDK. Returns (text, input_tokens, output_tokens)."""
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

    in_toks = int(getattr(resp.usage, "input_tokens", 0) or 0)
    out_toks = int(getattr(resp.usage, "output_tokens", 0) or 0)

    if resp.stop_reason == "refusal":
        return "", in_toks, out_toks

    parts = [b.text for b in resp.content if getattr(b, "type", None) == "text" and getattr(b, "text", None)]
    return "\n".join(parts).strip(), in_toks, out_toks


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
    """Coordinates Tier A/A+ supervisors, Tier B OCR ingestion, hybrid memory, spend cap & feedback gate."""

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

        self.memory = MemoryStore(memory_path)
        self.supervisor = SessionSupervisor()
        self.log_watcher = LogWatcher()
        self.insights: collections.deque[dict[str, Any]] = collections.deque(maxlen=25)
        self.unread_badge: dict[str, Any] | None = None
        self.last_spoken_ts: float = 0.0
        self.last_error: str | None = None

        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

        self.config: dict[str, Any] = dict(DEFAULT_OBSERVER_CONFIG)
        if initial_config:
            self.update_config(initial_config)

        if self.config["enabled"]:
            self._start_thread()

    def get_config(self) -> dict[str, Any]:
        return dict(self.config)

    def get_status(self) -> dict[str, Any]:
        spend = self.memory.spend_today()
        cap = float(self.config.get("daily_budget_usd", 1.0))
        return {
            "config": self.get_config(),
            "running": bool(self._thread and self._thread.is_alive() and self.config["enabled"]),
            "memory_events": self.memory.count() if self.config["memory_enabled"] else 0,
            "unread_badge": self.unread_badge,
            "insights_count": len(self.insights),
            "spend_today_usd": spend["cost_usd"],
            "spend_calls_today": spend["calls"],
            "daily_budget_usd": cap,
            "budget_exceeded": spend["cost_usd"] >= cap if cap > 0 else False,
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
            if "daily_budget_usd" in patch:
                self.config["daily_budget_usd"] = max(0.0, round(float(patch["daily_budget_usd"]), 2))
            if "watch_logs" in patch and isinstance(patch["watch_logs"], list):
                self.config["watch_logs"] = [str(p).strip() for p in patch["watch_logs"] if str(p).strip()]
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

                watch_logs = self.config.get("watch_logs") or []
                if watch_logs:
                    for finding in self.log_watcher.scan(watch_logs):
                        self.process_event(
                            source="job_log",
                            summary=finding["summary"],
                            raw_text=finding["raw_text"],
                            project=finding.get("project", ""),
                            priority=finding.get("priority", "high"),
                        )
            except Exception as e:
                self.last_error = str(e)
                print(f"[observer] Loop error: {e}", flush=True)

            self._stop_evt.wait(timeout=float(self.config.get("poll_interval_seconds", 12)))

    def _run_llm(self, system_prompt: str, user_prompt: str, *, mode: str, max_tokens: int = 200) -> tuple[str, str]:
        backend = self.config["backend"]
        f_model = self.config["escalation_model"]

        if mode == "frontier" or backend == "frontier":
            cap = float(self.config.get("daily_budget_usd", 1.0))
            spent = self.memory.spend_today()["cost_usd"]
            if cap > 0 and spent >= cap:
                self.last_error = f"Daily frontier cap (${cap:.2f}) reached; using local model"
                return self._local_llm(system_prompt, user_prompt, max_tokens), "local (budget cap)"
            try:
                out, in_tok, out_tok = call_frontier_claude(f_model, system_prompt, user_prompt, max_tokens=max_tokens)
                self.memory.record_spend(f_model, in_tok, out_tok)
                self.last_error = None
                return out, f_model
            except Exception as e:
                self.last_error = str(e)
                print(f"[observer] Frontier fallback to local ({e})", flush=True)
                return self._local_llm(system_prompt, user_prompt, max_tokens), "local"

        return self._local_llm(system_prompt, user_prompt, max_tokens), "local"

    def _build_calibration_block(self) -> str:
        fb = self.memory.recent_feedback(limit=6)
        if not fb:
            return ""
        lines = ["\nUser calibration from past interventions:"]
        for row in fb:
            tag = "USEFUL" if row["rating"] == "useful" else "TOO NOISY (should have stayed silent)"
            lines.append(f"- [{tag}] ({row['source']}) {row['message']}")
        return "\n".join(lines) + "\n"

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
        if not self.config["enabled"]:
            return {"ignored": "observer disabled"}

        if self.config["memory_enabled"]:
            self.memory.add(source=source, summary=summary, raw_text=raw_text, app=app, project=project)

        if source == "screen_ocr" and priority == "low":
            if not re.search(r"\b(error|exception|traceback|failed|fatal|panic|oom|cuda|conflict|merge)\b", raw_text, re.I):
                return {"stored": True, "urgency": "silent"}

        callsign = self._get_callsign()
        sys_p = GATE_SYSTEM_PROMPT.format(callsign=callsign, calibration=self._build_calibration_block())
        recent_ctx = self.memory.search(summary, limit=4) if self.config["memory_enabled"] else []
        ctx_blob = "\n".join(f"- [{r['ts']}] ({r['source']}) {r['summary']}" for r in recent_ctx)
        user_p = (
            f"New event (source={source}, priority={priority}, app={app}, project={project}):\n"
            f"Summary: {summary}\n"
            f"Details: {raw_text[:800]}\n\n"
            f"Recent rolling context:\n{ctx_blob}\n\n"
            f"Decide whether to stay silent, show a quiet menu bar badge, or speak an intervention:"
        )

        backend = self.config["backend"]
        raw_gate, used_model = self._run_llm(
            sys_p, user_p, mode=("frontier" if backend == "frontier" else "local"), max_tokens=140
        )
        verdict = _parse_gate_json(raw_gate)

        if verdict["intervene"] and backend == "local-escalate":
            esc_raw, used_model = self._run_llm(sys_p, user_p, mode="frontier", max_tokens=180)
            verdict = _parse_gate_json(esc_raw)

        if not verdict["intervene"] or verdict["urgency"] == "silent":
            return {"stored": True, "urgency": "silent", "model": used_model}

        now = time.time()
        min_cd = 120.0 if priority == "urgent" else float(self.config["cooldown_seconds"])
        effective_urgency = verdict["urgency"]
        if effective_urgency == "speak":
            muted = (BASE / ".muted").exists() or (BASE / ".auto_muted").exists()
            if muted or not self.config["speak_interventions"] or (now - self.last_spoken_ts) < min_cd:
                effective_urgency = "badge"

        ins_id = f"ins_{int(now * 1000)}"
        insight = {
            "id": ins_id,
            "ts": time.strftime("%H:%M:%S"),
            "source": source,
            "project": project,
            "urgency": effective_urgency,
            "model": used_model,
            "message": verdict["message"],
            "rating": None,
        }
        self.insights.append(insight)
        self.unread_badge = insight

        if effective_urgency == "speak":
            self.last_spoken_ts = now
            outcome = "failure" if priority in ("high", "urgent") else "open"
            msg = verdict["message"].strip()
            if callsign.lower() not in msg.lower():
                if msg and msg[-1] not in ".!?":
                    msg += "."
                msg = f"{msg} Returning to {callsign}."
                insight["message"] = msg
            try:
                self._speak(msg, outcome)
            except Exception as e:
                self.last_error = str(e)

        return insight

    def record_feedback(self, insight_id: str | None, rating: str) -> dict[str, Any]:
        target: dict[str, Any] | None = None
        if insight_id:
            for ins in reversed(self.insights):
                if ins.get("id") == insight_id:
                    target = ins
                    break
        if target is None and self.unread_badge is not None:
            target = self.unread_badge
        if target is None and self.insights:
            target = self.insights[-1]
        if target is None:
            raise ValueError("No insight available to rate")

        target["rating"] = rating
        self.memory.add_feedback(str(target.get("id", "")), str(target.get("message", "")), rating, str(target.get("source", "")))
        if self.unread_badge and self.unread_badge.get("id") == target.get("id"):
            self.unread_badge = None
        return {"rated": target.get("id"), "rating": rating}

    def ask_memory(self, question: str, *, speak: bool = False) -> dict[str, Any]:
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
