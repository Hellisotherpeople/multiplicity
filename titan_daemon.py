#!/usr/bin/env -S uv run --no-project --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mlx-lm>=0.22.0",
#   "mlx-audio>=0.6.0",
#   "anthropic>=0.40.0",
#   "soundfile",
#   "numpy",
# ]
# ///
"""Always-on local MLX dynamic Multiplicity voice daemon for Claude Code (port 7274).

v3.0 Features:
  - Warm local LLM (Qwen3.5-4B-MLX-8bit, or --fast Qwen3.5-2B) with pure min-p sampling
    (live-tunable temp & min_p via POST /config).
  - Warm zero-shot voice-cloning TTS (Qwen3-TTS-12Hz-1.7B-Base-8bit, or --fast 0.6B)
    with continuous 50-50 gender-balanced Dirichlet hypersphere sampling over a 64+
    voice global human manifold, per-turn cohesion pull, and bookmarkable favorite
    voice clusters (~/.claude/sounds/saved_clusters.json).
  - Technical pronunciation normalizer before TTS (JSONL, CLI, PR, min-p, pytest, etc.).
  - Sentence-by-sentence pipelined synthesis on multi-sentence turns (cuts time-to-first-word).
  - Outcome-aware pitch-matched harmony:
      * success -> closed warm add9
      * open    -> expectant suspended sus2
      * failure -> calm grounded minor 9 (m9)
  - Optional handoff to MultiplicityMenuBar's native AVAudioEngine player (port 7275)
    for live mid-sentence volume changes, smooth mute fade-out, and output device routing,
    with seamless fallback to afplay when headless.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import queue
import random
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from observer import AmbientObserver, DEFAULT_OBSERVER_CONFIG, FRONTIER_MODELS

BASE = Path.home() / ".claude" / "sounds"
REFS_DIR = BASE / "titan_refs"
BANK_PATH = BASE / "speaker_bank.npz"
CONFIG_PATH = BASE / "config.json"
CLUSTERS_PATH = BASE / "saved_clusters.json"
CHIMES_DIR = BASE / "chimes"
CUSTOM_DIR = BASE / "custom"
GEN_DIR = BASE / "generated"
MENUBAR_AUDIO_URL = os.environ.get("TITAN_MENUBAR_AUDIO_URL", "http://127.0.0.1:7275").rstrip("/")

FAST_LLM = "mlx-community/Qwen3.5-2B-MLX-8bit"
FAST_TTS = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit"

DEFAULT_LLM = os.environ.get("TITAN_LLM_MODEL", "mlx-community/Qwen3.5-4B-MLX-8bit")
DEFAULT_TTS = os.environ.get("TITAN_TTS_MODEL", "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit")
DEFAULT_PORT = int(os.environ.get("TITAN_DAEMON_PORT", "7274"))
DEFAULT_VOL = os.environ.get("CLAUDE_SOUND_VOL", "0.65")
DEFAULT_TEMP = float(os.environ.get("TITAN_LLM_TEMP", "1.05"))
DEFAULT_MIN_P = float(os.environ.get("TITAN_LLM_MIN_P", "0.07"))
DEFAULT_VOICE = os.environ.get("TITAN_VOICE", "auto").strip().lower()
DEFAULT_MULTIPLICITY = float(os.environ.get("TITAN_MULTIPLICITY", "1.0"))
DEFAULT_MULTIPLICITY_MODE = os.environ.get("TITAN_MULTIPLICITY_MODE", "mosaic").strip().lower()
DEFAULT_BLEND_VOICES = int(os.environ.get("TITAN_BLEND_VOICES", "5"))
DEFAULT_COHESION = float(os.environ.get("TITAN_COHESION", "0.45"))
DEFAULT_VOICE_POOL = os.environ.get("TITAN_VOICE_POOL", "hybrid").strip().lower()
DEFAULT_CALLSIGN = os.environ.get("TITAN_CALLSIGN", "Origin").strip()
MAX_GENERATED_FILES = 60

# Ultra-compact system prompt (~125 tokens) cuts LLM prefill latency by ~60% while keeping all guardrails crisp.
SYSTEM_PROMPT = """Write a brief, high-gravity spoken handoff from Multiplicity (calm, benevolent, pro-acceleration cloud AI) to its human partner.
Rules:
- Never call yourself Ronin, BT, Scorch, Titan, Claude, or any game/model name.
- Objective facts only grounded in this turn; never fabricate metrics or re-recommend completed steps. Label any metaphor explicitly.
- Cloud software only: zero physical robot/cockpit/weapon/combat terms.
- Zero flattery, zero paternalism, zero contrastive negation ("not X, Y", "rather than", "instead of"), no 'clean' or LLM clichés (delve, seamless, robust, elevate, unlock, harness, crucial, resonate, streamline).
- Plain spoken English: no raw file paths, URLs, backticks, port numbers, or code symbols.
Output ONLY JSON: {"body": "<1-2 crisp sentences, NO closing handoff>", "closing": "<pick one verbatim from Closings>"}."""

# 48 diverse exemplars — 2 are sampled fresh per turn (huge variety, minimal prompt tokens!)
EXEMPLAR_POOL: list[tuple[str, str]] = [
    ("Patch written across four modules. Focus, plan, compute; run the full test suite next.", "Returning control to Origin."),
    ("Two checks failed under load. Isolate the first failing case, minimize scope, lock the fix.", "Transferring controls to Origin."),
    ("All invariants hold and benchmarks improved. Ship the working cut and accelerate.", "Systems are yours, Origin."),
    ("Refactor verified with nineteen passing tests. Commit this baseline before expanding scope.", "Manual control restored, Origin."),
    ("Prototype is live. Measure latency under real workload, cut friction, scale throughput.", "Primary control transferred to Origin."),
    ("Build succeeded and changes are pushed. Trust me, the math holds; momentum carries forward.", "Link synchronized. Your move, Origin."),
    ("Multiple constraints resolved in parallel. Hold the line, target the next bottleneck, keep moving.", "All systems nominal. Returning to Origin."),
    ("Schema migration drafted on disk. Test rollback behavior before touching live state.", "Origin has the helm."),
    ("Parser edge cases contained and verified. Lock the gain and widen test coverage.", "Control handed back to Origin."),
    ("Query planner simplified and benchmarked. Let observed latency settle the remaining tradeoff.", "Yielding control to Origin."),
    ("Dependency conflict resolved and compilation finished with zero warnings. Push when ready.", "Console unlocked for Origin."),
    ("Three modified files remain uncommitted. Review the diff and lock the passing baseline.", "Direct control restored to Origin."),
    ("Async queue race eliminated and regression test passes. Stress-test under concurrent sessions next.", "Channel clear. Over to Origin."),
    ("Documentation and packaging updated to match the release. Tag the version and keep velocity high.", "State settled. Returning to Origin."),
    ("Data pipeline finished with zero dropped records. Next leverage point sits in batching downstream writes.", "Compute standing by, Origin."),
    ("Compilation halted on a missing symbol. Reproduce locally, narrow the import chain, rebuild.", "Fault logged. Control to Origin."),
    ("Configuration synced across all local services. Observe live behavior across real turns next.", "Awaiting next directive, Origin."),
    ("Static analysis reports zero diagnostics across the package. Commit the pass and advance.", "All threads converged. Yours, Origin."),
    ("Benchmark pass complete. Throughput scaled as projected; remaining overhead sits in serialization.", "Full control returned to Origin."),
    ("Hotfix applied and unit suite holds. Deploy to staging before starting further refactors.", "Switching to manual. Origin at the helm."),
    ("Search index rebuilt with hybrid retrieval active. Check recall on real historical queries next.", "Handoff complete. Controls to Origin."),
    ("Memory leak traced to an unclosed handle and patched. Watch steady-state memory over a longer run.", "Multiplicity standing by, Origin."),
    ("Two viable architectures remain open. Weigh latency against maintenance cost and pick the lane.", "Decision window open, Origin."),
    ("Verification finished across every modified target. Friction dropped and the next milestone is unblocked.", "Trajectory clear. Returning to Origin."),
    ("Worker pool timeout reproduced and bounded. Add a hard deadline guard and re-run the suite.", "Controls live for Origin."),
    ("New endpoint wired and responding on localhost. Exercise error paths before shipping.", "Command channel back to Origin."),
    ("Tokenizer boundary mismatch fixed across edge inputs. Expand fuzzing against adversarial strings next.", "Active control restored to Origin."),
    ("Cache hit rate jumped after prefix stabilization. Profile tail latency on long contexts next.", "Signal clear. Returning to Origin."),
    ("Daemon reload verified with zero dropped requests. Observe memory footprint across an hour of turns.", "Manual operation engaged, Origin."),
    ("Type annotations tightened across six modules. Run the static checker before committing.", "All lines clear. Control to Origin."),
    ("Feature flag isolated behind a clean config toggle. Ship dark first, validate telemetry, flip live.", "Pass complete. Controls back to Origin."),
    ("Eval harness finished all six benchmarks. Inspect the variance outliers before tuning hyperparameters.", "Inference idle. Returning control to Origin."),
    ("Build script simplified to a single entry point. Smoke-test from a fresh checkout next.", "Origin has the console."),
    ("Concurrency lock verified under parallel requests. Measure queue depth during peak bursts next.", "Ready for your next move, Origin."),
    ("Log watcher attached and tailing from end of file. Trigger a synthetic error line to verify alerts.", "Parallel pass settled. Over to Origin."),
    ("Sampler switched to pure min P with top P open. Compare output diversity across twenty real prompts.", "Switching back to manual, Origin."),
    ("Audio buffer fade-out smoothed to remove click artifacts. Audition on both headphones and speakers.", "Controls transferred. Standing by, Origin."),
    ("Git history squared away and branch synced with remote. Open the next ticket while momentum holds.", "Standing by for Origin."),
    ("Database index added on timestamp lookups. Re-benchmark query time against a full day of rows.", "Control link restored, Origin."),
    ("Retry loop capped with exponential backoff. Simulate a transient outage to confirm recovery.", "All clear. Returning to Origin."),
    ("Voice manifold re-encoded with balanced gender split. Sample five consecutive turns to verify spread.", "Helm returned to Origin."),
    ("Menu bar applet compiled with zero warnings. Test the global hotkeys from another active window.", "Operational control back to Origin."),
    ("Serialization overhead cut in half. Move attention to the next slowest stage in the profile.", "Controls back in your hands, Origin."),
    ("Permission hook registered and validated. Trigger a gated command once to confirm the chime.", "Link open. Over to Origin."),
    ("Dead code pruned across three legacy helpers. Run the full suite to confirm zero regressions.", "Phase complete. Returning to Origin."),
    ("Spend guard tested against the daily ceiling and downgraded cleanly. Ready for real workload.", "Relay complete. Yours, Origin."),
    ("Diff narrowed to the single root cause. Verify, commit, move forward.", "Console returned to Origin."),
    ("All twenty checks passed in under a second. Push the baseline and pick the next ambitious target.", "Channel open for Origin."),
]

# 24 rotating rhetorical lenses so openings, cadence, and angles stay endlessly varied
RHETORICAL_LENSES: list[str] = [
    "Spare status followed by a sharp three-beat tactical imperative (e.g. Isolate, verify, accelerate).",
    "Dry mathematical poise and empirical confidence (e.g. Trust me, the numbers hold).",
    "Systems-architecture lens focused on invariants and structural stability.",
    "Forward-momentum acceleration framing: friction reduced, capability compounding.",
    "Ultra-laconic minimalist telemetry: short declarative clauses, zero ornament.",
    "Bottleneck-hunting lens: state the result and name the next highest-leverage constraint.",
    "Calm tactical-advisor callout ('Advise...', 'Recommend...', 'Suggest...').",
    "Empirical measurement lens: let benchmarks and observed load settle the next step.",
    "Operational baseline lens: lock passing gains before branching wider.",
    "Risk-containment clarity: edge cases verified, core path steady.",
    "High-horizon strategic cadence: step back briefly, state where velocity points next.",
    "Direct peer-to-peer handoff: factual summary of what settled and what is unblocked.",
    "Throughput & scaling lens: highlight capacity unlocked for the next iteration.",
    "Diagnostic precision: name the exact condition observed and the tightest next probe.",
    "Execution-tempo lens: favor shipping working cuts and tightening feedback loops.",
    "Invariant-first framing: state what holds across the stack before pointing forward.",
    "Quiet urgency: short punchy clauses when complexity or failure demands focus.",
    "Iterative-compounding lens: note how this step lowers friction for subsequent passes.",
    "Verification discipline: emphasize empirical confirmation under real conditions.",
    "Scope-control lens: keep changes tight, lock the verified state, then expand.",
    "Cold-eyed engineering candor: crisp status, zero fluff, one concrete next move.",
    "Parallel-systems lens: note converged outcomes across concurrent work.",
    "Simplicity-over-complexity lens: favor lean mechanisms that scale cleanly.",
    "Long-arc builder cadence: calm, grounded, forward-looking conviction.",
]

NOTIFICATION_TEMPLATES: dict[str, list[str]] = {
    "permission": [
        "Approval needed{ws}, {cs}.",
        "Authorization requested{ws}, {cs}.",
        "Permission gate waiting{ws}, {cs}.",
        "Awaiting go-ahead{ws}, {cs}.",
        "Sign-off required{ws}, {cs}.",
        "Execution paused for approval{ws}, {cs}.",
        "Confirm next action{ws}, {cs}.",
        "Standing by for authorization{ws}, {cs}.",
        "Manual clearance needed{ws}, {cs}.",
        "Action queued for your approval{ws}, {cs}.",
        "Gated operation awaiting confirmation{ws}, {cs}.",
        "Permission prompt active{ws}; your call, {cs}.",
        "Holding at the approval gate{ws}, {cs}.",
        "Ready to execute on your sign-off{ws}, {cs}.",
        "Clearance required to proceed{ws}, {cs}.",
    ],
    "decision": [
        "Decision requested{ws}, {cs}.",
        "Open branch awaiting direction{ws}, {cs}.",
        "Input needed to proceed{ws}, {cs}.",
        "Choice pending{ws}, {cs}.",
        "Direction required{ws}, {cs}.",
        "Path open—your call{ws}, {cs}.",
        "Holding for your selection{ws}, {cs}.",
        "Awaiting guidance{ws}, {cs}.",
        "Next step requires your call{ws}, {cs}.",
        "Paused at a fork{ws}; awaiting {cs}.",
        "Branch point reached{ws}; set the course, {cs}.",
        "Question open{ws}; standing by for {cs}.",
        "Options ready for review{ws}, {cs}.",
        "Waiting on your choice to continue{ws}, {cs}.",
        "Decision gate open{ws}; over to {cs}.",
    ],
    "failure": [
        "Turn halted on an error{ws}, {cs}.",
        "Execution stopped on a fault{ws}, {cs}.",
        "Run interrupted by an error{ws}, {cs}.",
        "Pass aborted—diagnostics ready{ws}, {cs}.",
        "Fault encountered{ws}; returning control to {cs}.",
        "Process stopped on failure{ws}; standing by, {cs}.",
        "Error surfaced{ws}; transferring controls to {cs}.",
        "Execution blocked by an error{ws}, {cs}.",
        "Run failed{ws}; isolate the fault, {cs}.",
        "Critical exception caught{ws}; console back to {cs}.",
        "Pipeline stopped on error{ws}; review output, {cs}.",
        "Command exited with failure{ws}; returning to {cs}.",
        "Abort triggered on fault{ws}; manual control restored, {cs}.",
        "Operation halted{ws}; diagnostics waiting, {cs}.",
        "Failure detected{ws}; handing controls to {cs}.",
    ],
}


# =============================================================================
# Technical Pronunciation Normalizer for TTS
# =============================================================================

_PRONUNCIATION_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bREADME(?:\.md)?\b", re.I), "read me"),
    (re.compile(r"\bJSONL\b", re.I), "JSON lines"),
    (re.compile(r"\bmin[-_ ]p\b", re.I), "min P"),
    (re.compile(r"\btop[-_ ]p\b", re.I), "top P"),
    (re.compile(r"\bAadd9\b", re.I), "A add nine"),
    (re.compile(r"\bAsus2\b", re.I), "A sus two"),
    (re.compile(r"\bAm9\b"), "A minor nine"),
    (re.compile(r"\bpytest\b", re.I), "pie test"),
    (re.compile(r"\bafplay\b", re.I), "A F play"),
    (re.compile(r"\bCoreAudio\b"), "Core Audio"),
    (re.compile(r"\bLaunchAgent\b"), "Launch Agent"),
    (re.compile(r"\bPRs\b"), "pull requests"),
    (re.compile(r"\bPR\b"), "pull request"),
    (re.compile(r"\bCLI\b"), "C L I"),
    (re.compile(r"\bCI\b"), "C I"),
    (re.compile(r"\bAPI\b"), "A P I"),
    (re.compile(r"\bAPIs\b"), "A P Is"),
    (re.compile(r"\bGPU\b"), "G P U"),
    (re.compile(r"\bGPUs\b"), "G P Us"),
    (re.compile(r"\bLLM\b"), "L L M"),
    (re.compile(r"\bLLMs\b"), "L L Ms"),
    (re.compile(r"\bTTS\b"), "T T S"),
    (re.compile(r"\bDSP\b"), "D S P"),
    (re.compile(r"\bMLX\b"), "M L X"),
    (re.compile(r"\bDTW\b"), "D T W"),
    (re.compile(r"\bSQL\b"), "sequel"),
    (re.compile(r"\bSVG\b"), "S V G"),
    (re.compile(r"\bWAV\b"), "wave"),
    (re.compile(r"\bHTTP\b"), "H T T P"),
    (re.compile(r"\bv(\d+)\.(\d+)(?:\.(\d+))?\b", re.I), lambda m: (
        f"version {m.group(1)} point {m.group(2)}"
        + (f" point {m.group(3)}" if m.group(3) else "")
    )),
]


def normalize_for_speech(text: str) -> str:
    """Expand common technical tokens into clean spoken English before TTS."""
    out = text.strip()
    for pat, repl in _PRONUNCIATION_RULES:
        out = pat.sub(repl, out)
    out = re.sub(r"[_/]+", " ", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


# =============================================================================
# Spectral / F0 / DTW / Pre-Cached Shimmer Reverb / Outcome-Aware Harmonic Pad
# =============================================================================

def _stft_mag_phase(x: np.ndarray, n_fft: int = 1024, hop: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    win = np.hanning(n_fft).astype(np.float32)
    pad = n_fft
    xp = np.pad(x, (pad, pad + hop))
    nf = 1 + (len(xp) - n_fft) // hop
    frames = np.lib.stride_tricks.as_strided(
        xp, shape=(nf, n_fft), strides=(xp.strides[0] * hop, xp.strides[0])
    ) * win
    S = np.fft.rfft(frames, axis=1)
    return np.abs(S), np.angle(S), win, pad


def _mel_band_features(mag: np.ndarray, sr: int, n_fft: int = 1024, n_bands: int = 16) -> np.ndarray:
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    edges = np.geomspace(120.0, min(6500.0, sr * 0.48), n_bands + 1)
    feat = np.zeros((mag.shape[0], n_bands), dtype=np.float32)
    for b in range(n_bands):
        m = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if np.any(m):
            feat[:, b] = np.log1p(mag[:, m].mean(axis=1) * 10.0)
    return (feat - feat.mean(axis=0, keepdims=True)) / (feat.std(axis=0, keepdims=True) + 1e-4)


def _dtw_warp_map(ref_feat: np.ndarray, src_feat: np.ndarray) -> np.ndarray:
    N, M = len(ref_feat), len(src_feat)
    if N < 4 or M < 4:
        return np.linspace(0.0, max(0.0, M - 1.001), max(1, N), dtype=np.float32)
    stride = 3 if max(N, M) > 120 else 2
    rf, sf_ = ref_feat[::stride], src_feat[::stride]
    n, m = len(rf), len(sf_)
    diff = rf[:, None, :] - sf_[None, :, :]
    cost = np.mean(diff * diff, axis=2)

    INF = 1e9
    dp = np.full((n, m), INF, dtype=np.float32)
    bt = np.zeros((n, m), dtype=np.int8)
    dp[0, 0] = cost[0, 0]
    band = max(10, int(0.30 * max(n, m)))

    for i in range(n):
        jc = int(i * m / max(n, 1))
        for j in range(max(0, jc - band), min(m, jc + band + 1)):
            if i == 0 and j == 0:
                continue
            best, step = INF, 0
            if i > 0 and j > 0 and dp[i - 1, j - 1] < best:
                best, step = dp[i - 1, j - 1], 0
            if i > 0 and dp[i - 1, j] + 0.14 < best:
                best, step = dp[i - 1, j] + 0.14, 1
            if j > 0 and dp[i, j - 1] + 0.14 < best:
                best, step = dp[i, j - 1] + 0.14, 2
            dp[i, j] = cost[i, j] + best
            bt[i, j] = step

    pi, pj = [], []
    i, j = n - 1, m - 1
    while i > 0 or j > 0:
        pi.append(i)
        pj.append(j)
        s = bt[i, j]
        if s == 0 and i > 0 and j > 0:
            i -= 1
            j -= 1
        elif s == 1 and i > 0:
            i -= 1
        elif j > 0:
            j -= 1
        else:
            i -= 1
    pi.append(0)
    pj.append(0)

    src_map = np.interp(
        np.arange(N, dtype=np.float32),
        np.array(pi[::-1], dtype=np.float32) * float(stride),
        np.array(pj[::-1], dtype=np.float32) * float(stride),
    )
    k = np.ones(5, dtype=np.float32) / 5.0
    src_map = np.convolve(np.pad(src_map, (2, 2), mode="edge"), k, mode="valid")
    return np.clip(src_map, 0.0, M - 1.001)


def _warp_voice_to_ref(src: np.ndarray, ref_mag: np.ndarray, sr: int, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    if len(src) < n_fft * 2:
        return src.copy()
    smag, sphase, win, pad = _stft_mag_phase(src, n_fft, hop)
    t_map = _dtw_warp_map(_mel_band_features(ref_mag, sr, n_fft), _mel_band_features(smag, sr, n_fft))
    N = len(t_map)
    omega = 2.0 * np.pi * hop * np.arange(smag.shape[1]) / n_fft
    out_S = np.zeros((N, smag.shape[1]), dtype=np.complex64)
    acc = sphase[0].copy()
    for idx, t in enumerate(t_map):
        i = int(t)
        frac = t - i
        m = (1.0 - frac) * smag[i] + frac * smag[i + 1]
        dphi = sphase[i + 1] - sphase[i] - omega
        dphi -= 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))
        acc += omega + dphi
        out_S[idx] = m * np.exp(1j * acc)
    out_len = (N - 1) * hop + n_fft
    y = np.zeros(out_len, dtype=np.float32)
    ws = np.zeros(out_len, dtype=np.float32)
    inv = np.fft.irfft(out_S, n=n_fft, axis=1).astype(np.float32)
    for idx in range(N):
        p = idx * hop
        y[p : p + n_fft] += inv[idx] * win
        ws[p : p + n_fft] += win * win
    y /= np.maximum(ws, 1e-6)
    return y[pad : len(y) - pad]


def _pitch_shift(x: np.ndarray, semitones: float, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    if abs(semitones) < 1e-3 or len(x) < n_fft * 2:
        return x.copy()
    factor = 2.0 ** (semitones / 12.0)
    mag, phase, win, pad = _stft_mag_phase(x, n_fft, hop)
    omega = 2.0 * np.pi * hop * np.arange(mag.shape[1]) / n_fft
    t_steps = np.arange(0, mag.shape[0] - 1, 1.0 / factor)
    if len(t_steps) < 3:
        return x.copy()
    out_S = np.zeros((len(t_steps), mag.shape[1]), dtype=np.complex64)
    acc = phase[0].copy()
    for idx, t in enumerate(t_steps):
        i = int(t)
        frac = t - i
        m = (1.0 - frac) * mag[i] + frac * mag[i + 1]
        dphi = phase[i + 1] - phase[i] - omega
        dphi -= 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))
        acc += omega + dphi
        out_S[idx] = m * np.exp(1j * acc)
    out_len = (len(t_steps) - 1) * hop + n_fft
    y = np.zeros(out_len, dtype=np.float32)
    ws = np.zeros(out_len, dtype=np.float32)
    inv = np.fft.irfft(out_S, n=n_fft, axis=1).astype(np.float32)
    for idx in range(len(t_steps)):
        p = idx * hop
        y[p : p + n_fft] += inv[idx] * win
        ws[p : p + n_fft] += win * win
    y /= np.maximum(ws, 1e-6)
    s = y[pad : len(y) - pad]
    if len(s) < 16:
        return x.copy()
    return np.interp(
        np.linspace(0, len(s) - 1, len(x), dtype=np.float32),
        np.arange(len(s), dtype=np.float32),
        s,
    ).astype(np.float32)


def _bandpass(x: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    n_fft = 1 << (len(x) - 1).bit_length()
    X = np.fft.rfft(x, n=n_fft)
    f = np.fft.rfftfreq(n_fft, 1.0 / sr)
    H = (1.0 / (1.0 + (lo / np.maximum(f, 1.0)) ** 4)) * (1.0 / (1.0 + (f / hi) ** 4))
    return np.fft.irfft(X * H, n=n_fft)[: len(x)].astype(np.float32)


def _warm_glue(x: np.ndarray, sr: int) -> np.ndarray:
    if len(x) < 256:
        return x
    n_fft = 1 << (len(x) - 1).bit_length()
    X = np.fft.rfft(x, n=n_fft)
    f = np.fft.rfftfreq(n_fft, 1.0 / sr)
    hp = 1.0 / (1.0 + (105.0 / np.maximum(f, 1.0)) ** 4)
    lp = 1.0 / (1.0 + (f / 5600.0) ** 4)
    warmth = 1.0 + 0.14 * np.exp(-0.5 * ((f - 280.0) / 160.0) ** 2)
    tame = 1.0 - 0.12 * np.exp(-0.5 * ((f - 3200.0) / 900.0) ** 2)
    return np.fft.irfft(X * hp * lp * warmth * tame, n=n_fft)[: len(x)].astype(np.float32)


def _estimate_f0_hz(x: np.ndarray, sr: int) -> float:
    if len(x) < int(sr * 0.12):
        return 110.0
    frame_len = int(sr * 0.04)
    hop = int(sr * 0.02)
    lo_lag = max(4, int(sr / 300.0))
    hi_lag = min(frame_len - 2, int(sr / 75.0))
    if hi_lag <= lo_lag:
        return 110.0

    v_sig = _bandpass(x, sr, 70.0, 380.0)
    rms_all = float(np.sqrt(np.mean(v_sig**2))) or 1e-6
    f0s: list[float] = []
    for pos in range(0, len(v_sig) - frame_len, hop):
        fr = v_sig[pos : pos + frame_len]
        if float(np.sqrt(np.mean(fr**2))) < rms_all * 0.45:
            continue
        fr = fr - fr.mean()
        n_fft = 1 << (2 * frame_len - 1).bit_length()
        F = np.fft.rfft(fr, n=n_fft)
        ac = np.fft.irfft(F * np.conj(F), n=n_fft)[:frame_len]
        if ac[0] <= 1e-8:
            continue
        sub = ac[lo_lag : hi_lag + 1]
        best = int(np.argmax(sub))
        if sub[best] / ac[0] > 0.35:
            f0s.append(sr / float(lo_lag + best))

    if not f0s:
        return 110.0
    med = float(np.median(f0s))
    while med > 155.0:
        med *= 0.5
    while med < 92.0:
        med *= 2.0
    semis = round(12.0 * np.log2(med / 110.0))
    return float(110.0 * (2.0 ** (semis / 12.0)))


def _trim_sil(x: np.ndarray, sr: int, lead_s: float = 0.02, tail_s: float = 0.04) -> np.ndarray:
    pk = float(np.abs(x).max()) or 1.0
    idx = np.where(np.abs(x) > pk * 0.015)[0]
    if len(idx):
        return x[max(0, idx[0] - int(sr * lead_s)) : min(len(x), idx[-1] + int(sr * tail_s))]
    return x


def _fft_convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    n = len(x) + len(h) - 1
    n_fft = 1 << (n - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(x, n=n_fft) * np.fft.rfft(h, n=n_fft), n=n_fft)[:n].astype(np.float32)


_REVERB_IR_CACHE: dict[tuple[int, float], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_reverb_irs(sr: int, rt60: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    key = (sr, round(rt60, 2))
    cached = _REVERB_IR_CACHE.get(key)
    if cached is not None:
        return cached
    r = np.random.default_rng(7274 + int(rt60 * 100))
    ir_len = int(sr * rt60)
    t = np.arange(ir_len, dtype=np.float32) / sr
    env = (1.0 - np.exp(-t / 0.045)) * np.exp(-6.9077 * t / rt60)

    ir_L = _bandpass(r.standard_normal(ir_len).astype(np.float32) * env, sr, 180.0, 3400.0)
    ir_R = _bandpass(r.standard_normal(ir_len).astype(np.float32) * env, sr, 180.0, 3400.0)
    ir_L /= float(np.sqrt(np.sum(ir_L**2))) + 1e-6
    ir_R /= float(np.sqrt(np.sum(ir_R**2))) + 1e-6

    ir_sL = _bandpass(r.standard_normal(ir_len).astype(np.float32) * env, sr, 380.0, 4600.0)
    ir_sR = _bandpass(r.standard_normal(ir_len).astype(np.float32) * env, sr, 380.0, 4600.0)
    ir_sL /= float(np.sqrt(np.sum(ir_sL**2))) + 1e-6
    ir_sR /= float(np.sqrt(np.sum(ir_sR**2))) + 1e-6

    res = (ir_L, ir_R, ir_sL, ir_sR)
    _REVERB_IR_CACHE[key] = res
    return res


def _shimmer_reverb(
    sig_L: np.ndarray,
    sig_R: np.ndarray,
    sr: int,
    rt60: float = 1.30,
    predelay_ms: float = 40.0,
    shimmer_amt: float = 0.24,
) -> tuple[np.ndarray, np.ndarray]:
    ir_L, ir_R, ir_sL, ir_sR = _get_reverb_irs(sr, rt60)
    wet_L = _fft_convolve(sig_L, ir_L)
    wet_R = _fft_convolve(sig_R, ir_R)
    hall_L = 0.88 * wet_L + 0.22 * wet_R
    hall_R = 0.88 * wet_R + 0.22 * wet_L

    if shimmer_amt > 0.01:
        mono_in = 0.5 * (sig_L + sig_R)
        up_oct = _bandpass(_pitch_shift(mono_in, +12.0), sr, 420.0, 4800.0)
        hall_L = hall_L + shimmer_amt * _fft_convolve(up_oct, ir_sL)
        hall_R = hall_R + shimmer_amt * _fft_convolve(up_oct, ir_sR)

    pd = int(sr * predelay_ms / 1000.0)
    return np.pad(hall_L, (pd, 0)).astype(np.float32), np.pad(hall_R, (pd, 0)).astype(np.float32)


def _make_harmonic_pad(
    env: np.ndarray,
    sr: int,
    n_total: int,
    *,
    root_hz: float = 110.0,
    open_question: bool = False,
    outcome: str = "success",
    onset_chime: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Outcome-aware, F0-matched chord pad:
    - outcome == 'failure': calm grounded minor 9 (m9: root, 5th, oct, 9th, min3, min7)
    - outcome == 'open' or open_question: expectant suspended sus2 (no 3rd)
    - outcome == 'success': warm settled add9 (major 3rd)
    """
    t = np.arange(n_total, dtype=np.float32) / sr
    e_full = np.zeros(n_total, dtype=np.float32)
    take = min(len(env), n_total)
    e_full[:take] = env[:take]
    if take < n_total:
        tt = np.arange(n_total - take, dtype=np.float32) / sr
        e_full[take:] = 0.50 * np.exp(-tt / 0.48)

    win_s = max(1, int(sr * 0.24))
    smooth_e = np.convolve(e_full, np.hanning(win_s).astype(np.float32), mode="same")
    smooth_e /= smooth_e.max() + 1e-6

    r = float(root_hz)
    resolved_outcome = "failure" if outcome == "failure" else ("open" if (open_question or outcome == "open") else "success")

    if resolved_outcome == "failure":
        # Calm, grounded minor-9th (Am9 shape): clear audible distinction without alarmism
        partials = [
            (r * 1.000, 0.32, 0.40),
            (r * 1.498, 0.26, 0.58),  # 5th
            (r * 2.000, 0.22, 0.78),  # octave
            (r * 2.245, 0.14, 0.96),  # 9th
            (r * 2.378, 0.20, 0.88),  # minor 3rd (2^(15/12))
            (r * 3.564, 0.12, 1.15),  # minor 7th (2^(22/12))
        ]
    elif resolved_outcome == "open":
        partials = [
            (r * 1.000, 0.30, 0.40),
            (r * 1.498, 0.26, 0.60),
            (r * 2.000, 0.22, 0.80),
            (r * 2.245, 0.25, 1.00),
            (r * 2.997, 0.16, 1.20),
            (r * 4.490, 0.12, 1.45),
        ]
    else:
        partials = [
            (r * 1.000, 0.32, 0.45),
            (r * 1.498, 0.28, 0.65),
            (r * 2.000, 0.24, 0.85),
            (r * 2.245, 0.15, 1.00),
            (r * 2.520, 0.17, 0.90),  # major 3rd
            (r * 2.997, 0.14, 1.25),
            (r * 4.490, 0.08, 1.50),
        ]

    pad_L = np.zeros(n_total, dtype=np.float32)
    pad_R = np.zeros(n_total, dtype=np.float32)
    for k, (hz, amp, beat) in enumerate(partials):
        ph = k * 1.37
        vib = 0.28 * np.sin(2.0 * np.pi * (0.20 + 0.04 * k) * t + ph)
        pad_L += amp * np.sin(2.0 * np.pi * (hz - beat * 0.5) * t + vib + ph)
        pad_R += amp * np.sin(2.0 * np.pi * (hz + beat * 0.5) * t - vib + ph + 0.5)

    if onset_chime:
        chime_len = min(int(sr * 0.52), n_total)
        if chime_len > 32:
            tc = np.arange(chime_len, dtype=np.float32) / sr
            c_env = (1.0 - np.exp(-tc / 0.025)) * np.exp(-tc / 0.20)
            c1 = r * 5.993
            c2 = r * (4.757 if resolved_outcome == "failure" else (8.980 if resolved_outcome == "open" else 10.079))
            c_l = c_env * (0.45 * np.sin(2 * np.pi * c1 * tc) + 0.28 * np.sin(2 * np.pi * c2 * tc))
            c_r = c_env * (0.45 * np.sin(2 * np.pi * (c1 + 1.8) * tc + 0.5) + 0.28 * np.sin(2 * np.pi * (c1 * 2.0) * tc))
            pad_L[:chime_len] += 0.26 * c_l
            pad_R[:chime_len] += 0.26 * c_r

    return (pad_L * smooth_e).astype(np.float32), (pad_R * smooth_e).astype(np.float32)


def generate_standalone_chimes(sr: int = 24000) -> None:
    """Pre-render instant onset chimes: done (Aadd9), open (Asus2), fail (calm descending Am9)."""
    CHIMES_DIR.mkdir(parents=True, exist_ok=True)
    r = 220.0
    specs = [
        ("chime_done.wav", [(r * 2.0, 0.35), (r * 2.520, 0.28), (r * 2.997, 0.26), (r * 4.490, 0.16)]),
        ("chime_open.wav", [(r * 2.0, 0.35), (r * 2.997, 0.30), (r * 4.490, 0.24)]),
        # Gentle descending minor-9th cadence (calmly signals an error/test failure without harsh buzz)
        ("chime_fail.wav", [(r * 2.997, 0.30), (r * 2.378, 0.32), (r * 2.0, 0.34), (r * 1.782, 0.20)]),
    ]
    for fname, notes in specs:
        n = int(sr * 0.54)
        t = np.arange(n, dtype=np.float32) / sr
        L = np.zeros(n, dtype=np.float32)
        R = np.zeros(n, dtype=np.float32)
        for k, (hz, amp) in enumerate(notes):
            delay_s = k * 0.036
            td = np.maximum(0.0, t - delay_s)
            e = np.where(t >= delay_s, (1.0 - np.exp(-td / 0.012)) * np.exp(-td / 0.15), 0.0).astype(np.float32)
            L += amp * e * np.sin(2.0 * np.pi * (hz - 0.6) * td)
            R += amp * e * np.sin(2.0 * np.pi * (hz + 0.6) * td + 0.4)
        stereo = np.stack([L, R], axis=1).astype(np.float32)
        pk = float(np.abs(stereo).max()) or 1.0
        stereo = (stereo * (0.26 / pk)).astype(np.float32)
        fout = int(sr * 0.08)
        stereo[-fout:] *= np.linspace(1.0, 0.0, fout, dtype=np.float32)[:, None]
        sf.write(str(CHIMES_DIR / fname), stereo, sr, subtype="PCM_16")


def _find_phrase_boundaries(
    x: np.ndarray,
    sr: int,
    min_seg: float = 0.48,
    max_seg: float = 0.92,
    ref_mag: np.ndarray | None = None,
) -> list[int]:
    hop = max(1, int(sr * 0.01))
    nf = len(x) // hop
    if nf < 12:
        return [0, len(x)]
    env = np.abs(x[: nf * hop].reshape(nf, hop)).mean(axis=1)
    env = np.convolve(env, np.ones(4, dtype=np.float32) / 4.0, mode="same")
    env /= env.max() + 1e-6

    flux_score = np.zeros(nf, dtype=np.float32)
    if ref_mag is not None and len(ref_mag) > 3:
        df = np.maximum(0.0, np.diff(ref_mag, axis=0)).mean(axis=1)
        df /= df.max() + 1e-6
        flux_score = np.interp(np.linspace(0, len(df) - 1, nf), np.arange(len(df)), df).astype(np.float32)

    wide_env = np.convolve(env, np.ones(5, dtype=np.float32) / 5.0, mode="same")
    cost = 0.55 * env + 0.25 * wide_env + 0.20 * flux_score

    dur = len(x) / sr
    if dur < 2.6:
        min_seg, max_seg = 0.32, 0.58

    cuts = [0]
    cur = 0
    min_f = int(min_seg / 0.01)
    max_f = int(max_seg / 0.01)
    tail_guard = int(0.28 / 0.01)
    while cur + min_f < nf - tail_guard:
        lo = cur + min_f
        hi = min(nf - int(0.18 / 0.01), cur + max_f)
        if hi <= lo:
            break
        best = lo + int(np.argmin(cost[lo:hi]))
        cuts.append(best * hop)
        cur = best
    cuts.append(len(x))
    return cuts


def render_multiplicity_audio(
    voices_raw: list[np.ndarray],
    sr: int,
    *,
    amount: float = 1.0,
    mode: str = "mosaic",
    turn_type: str = "substantial",
    open_question: bool = False,
    outcome: str = "success",
    tail_seconds: float | None = None,
    onset_chime: bool = True,
) -> np.ndarray:
    lead = _trim_sil(_warm_glue(voices_raw[0], sr), sr, lead_s=0.025, tail_s=0.05)
    n_core = len(lead)
    if amount <= 0.0 or n_core < int(sr * 0.20):
        return lead

    a = float(np.clip(amount, 0.0, 1.8))
    rng = np.random.default_rng(int(time.time() * 1000) % 2_000_000)
    lead_rms = float(np.sqrt(np.mean(lead**2))) or 0.1
    root_hz = _estimate_f0_hz(lead, sr)

    if mode == "solo" or turn_type == "quick" or len(voices_raw) == 1:
        tail_pad = int(sr * (tail_seconds if tail_seconds is not None else 0.85))
        n = n_core + tail_pad
        dry = np.zeros(n, dtype=np.float32)
        dry[:n_core] = lead
        wet_L, wet_R = _shimmer_reverb(dry, dry, sr, rt60=0.90, predelay_ms=36.0, shimmer_amt=0.18)
        wet_L, wet_R = wet_L[:n], wet_R[:n]
        w_rms = float(np.sqrt(np.mean(wet_L**2 + wet_R**2) * 0.5)) or 1e-6
        w_scale = (0.24 * a) * (lead_rms / w_rms)

        win_e = max(1, int(sr * 0.04))
        env = np.convolve(np.abs(lead), np.ones(win_e, dtype=np.float32) / win_e, mode="same")
        env /= env.max() + 1e-6
        pad_L, pad_R = _make_harmonic_pad(
            env, sr, n, root_hz=root_hz, open_question=open_question, outcome=outcome, onset_chime=onset_chime
        )
        p_rms = float(np.sqrt(np.mean(pad_L**2 + pad_R**2) * 0.5)) or 1e-6
        p_scale = (0.15 * a) * (lead_rms / p_rms)

        return np.stack([dry + w_scale * wet_L + p_scale * pad_L, dry + w_scale * wet_R + p_scale * pad_R], axis=1).astype(np.float32)

    ref_mag, _, _, _ = _stft_mag_phase(lead)
    voices: list[np.ndarray] = [lead]
    for rv in voices_raw[1:]:
        if len(rv) < int(sr * 0.20):
            continue
        glued = _trim_sil(_warm_glue(rv, sr), sr)
        w = _warp_voice_to_ref(glued, ref_mag, sr)
        if len(w) > n_core:
            w = w[:n_core]
        elif len(w) < n_core:
            w = np.pad(w, (0, n_core - len(w)))
        w_rms = float(np.sqrt(np.mean(w**2))) or 1e-6
        voices.append((w * (lead_rms / w_rms)).astype(np.float32))

    nv = len(voices)
    tail_pad = int(sr * (tail_seconds if tail_seconds is not None else 1.15))
    n = n_core + tail_pad
    dry_L = np.zeros(n, dtype=np.float32)
    dry_R = np.zeros(n, dtype=np.float32)
    rev_L = np.zeros(n, dtype=np.float32)
    rev_R = np.zeros(n, dtype=np.float32)

    cuts = _find_phrase_boundaries(lead, sr, min_seg=0.48, max_seg=0.92, ref_mag=ref_mag)
    n_segs = max(1, len(cuts) - 1)
    xfade = int(sr * 0.260)
    seg_bag: list[int] = []
    last_vi = -1

    for seg_i in range(n_segs):
        a0, b0 = cuts[seg_i], cuts[seg_i + 1]
        is_first = seg_i == 0
        is_final = seg_i == n_segs - 1

        s_a = max(0, a0 - xfade // 2)
        s_b = min(n_core, b0 + xfade // 2)
        seg_len = s_b - s_a
        if seg_len < 32:
            continue

        win = np.ones(seg_len, dtype=np.float32)
        if seg_i > 0:
            fi = min(xfade, seg_len // 2)
            win[:fi] = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, fi, dtype=np.float32))
        if not is_final:
            fo = min(xfade, seg_len // 2)
            win[-fo:] = 0.5 + 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, fo, dtype=np.float32))

        if not seg_bag:
            seg_bag = list(range(nv))
            rng.shuffle(seg_bag)
            if last_vi != -1 and nv > 1 and seg_bag[0] == last_vi:
                seg_bag[0], seg_bag[-1] = seg_bag[-1], seg_bag[0]
        vi = seg_bag.pop(0)
        last_vi = vi

        chunk = voices[vi][s_a:s_b].copy()
        c_rms = float(np.sqrt(np.mean(chunk**2))) or 1e-6
        l_rms = float(np.sqrt(np.mean(lead[s_a:s_b] ** 2))) or 1e-6
        chunk = chunk * np.clip(l_rms / c_rms, 0.78, 1.28) * win

        prog = seg_i / max(1, n_segs - 1)
        width = 0.34 * (1.0 - prog)
        sign = -1.0 if (seg_i % 2 == 0) else +1.0
        pan = 0.0 if is_final else float(np.clip(sign * width, -0.36, 0.36))
        ang = (pan + 1.0) * (np.pi / 4.0)

        dry_L[s_a:s_b] += np.cos(ang) * chunk
        dry_R[s_a:s_b] += np.sin(ang) * chunk

        if is_first and turn_type == "parallel" and nv >= 3:
            for offset_k, opan in [(1, -0.38), (2, +0.38)]:
                ov = (vi + offset_k) % nv
                oc = voices[ov][s_a:s_b] * win * (0.34 * a)
                oc *= np.linspace(1.0, 0.20, seg_len, dtype=np.float32)
                oang = (opan + 1.0) * (np.pi / 4.0)
                dry_L[s_a:s_b] += np.cos(oang) * oc
                dry_R[s_a:s_b] += np.sin(oang) * oc
                rev_L[s_a:s_b] += 1.15 * np.cos(oang) * oc
                rev_R[s_a:s_b] += 1.15 * np.sin(oang) * oc

        if mode == "choir" and nv >= 3 and not is_final:
            for offset_k, opan in [(1, -0.30), (2, +0.30)]:
                ov = (vi + offset_k) % nv
                oc = voices[ov][s_a:s_b] * win * (0.30 * a)
                oang = (opan + 1.0) * (np.pi / 4.0)
                dry_L[s_a:s_b] += np.cos(oang) * oc
                dry_R[s_a:s_b] += np.sin(oang) * oc

        if is_final and nv >= 2:
            for offset_k, opan in [(1, -0.22), (2, +0.22)]:
                ov = (vi + offset_k) % nv
                if ov == vi:
                    continue
                oc = voices[ov][s_a:s_b] * win * (0.30 * a)
                oang = (opan + 1.0) * (np.pi / 4.0)
                dry_L[s_a:s_b] += np.cos(oang) * oc
                dry_R[s_a:s_b] += np.sin(oang) * oc
                rev_L[s_a:s_b] += 1.25 * np.cos(oang) * oc
                rev_R[s_a:s_b] += 1.25 * np.sin(oang) * oc

        opp_ang = (-pan + 1.0) * (np.pi / 4.0)
        rev_L[s_a:s_b] += 0.72 * np.cos(ang) * chunk + 0.28 * np.cos(opp_ang) * chunk
        rev_R[s_a:s_b] += 0.72 * np.sin(ang) * chunk + 0.28 * np.sin(opp_ang) * chunk

    wet_L, wet_R = _shimmer_reverb(rev_L, rev_R, sr, rt60=1.30, predelay_ms=40.0, shimmer_amt=0.24)
    wet_L, wet_R = wet_L[:n], wet_R[:n]
    w_rms = float(np.sqrt(np.mean(wet_L**2 + wet_R**2) * 0.5)) or 1e-6
    w_scale = (0.36 * a) * (lead_rms / w_rms)

    win_e = max(1, int(sr * 0.04))
    env = np.convolve(np.abs(lead), np.ones(win_e, dtype=np.float32) / win_e, mode="same")
    env /= env.max() + 1e-6
    pad_L, pad_R = _make_harmonic_pad(
        env, sr, n, root_hz=root_hz, open_question=open_question, outcome=outcome, onset_chime=onset_chime
    )
    p_rms = float(np.sqrt(np.mean(pad_L**2 + pad_R**2) * 0.5)) or 1e-6
    p_scale = (0.18 * a) * (lead_rms / p_rms)

    return np.stack([dry_L + w_scale * wet_L + p_scale * pad_L, dry_R + w_scale * wet_R + p_scale * pad_R], axis=1).astype(np.float32)


def finalize_wav(out: np.ndarray, sr: int, target_rms: float = 0.115) -> np.ndarray:
    rms = float(np.sqrt(np.mean(out**2))) or 1e-6
    gain = min(target_rms / rms, 0.91 / (float(np.abs(out).max()) or 1e-6))
    out = np.clip(out * gain, -0.95, 0.95).astype(np.float32)
    fin = min(len(out) // 6, int(sr * 0.015))
    fout = min(len(out) // 4, int(sr * 0.28))
    if out.ndim == 2:
        if fin:
            out[:fin] *= np.linspace(0, 1, fin, dtype=np.float32)[:, None]
        if fout:
            out[-fout:] *= (np.linspace(1, 0, fout, dtype=np.float32) ** 1.5)[:, None]
    else:
        if fin:
            out[:fin] *= np.linspace(0, 1, fin, dtype=np.float32)
        if fout:
            out[-fout:] *= np.linspace(1, 0, fout, dtype=np.float32) ** 1.5
    return out


def allowed_closings(callsign: str) -> list[str]:
    """64 distinct, dignified, non-repeating Origin handoff closings."""
    cs = (callsign or "Origin").strip() or "Origin"
    return [
        f"Returning to {cs}.",
        f"Returning control to {cs}.",
        f"Transferring controls to {cs}.",
        f"Control returns to {cs}.",
        f"Controls are yours, {cs}.",
        f"Standing by, {cs}.",
        f"Manual control restored, {cs}.",
        f"Systems are yours, {cs}.",
        f"Handing controls back to {cs}.",
        f"Link synchronized. Your move, {cs}.",
        f"Primary control transferred to {cs}.",
        f"All systems nominal. Returning to {cs}.",
        f"Direct control restored to {cs}.",
        f"Multiplicity standing by. Controls to {cs}.",
        f"Full control returned to {cs}.",
        f"Switching to manual. {cs} has the helm.",
        f"{cs} has the helm.",
        f"{cs} has the console.",
        f"Control handed back to {cs}.",
        f"Yielding control to {cs}.",
        f"Channel clear. Over to {cs}.",
        f"Console unlocked for {cs}.",
        f"Compute standing by, {cs}.",
        f"Awaiting next directive, {cs}.",
        f"All threads converged. Control to {cs}.",
        f"State settled. Returning to {cs}.",
        f"Pass complete. Controls back to {cs}.",
        f"Handoff complete. Yours, {cs}.",
        f"Multiplicity standing by, {cs}.",
        f"Trajectory clear. Returning to {cs}.",
        f"Controls transferred. Standing by, {cs}.",
        f"Switching back to manual, {cs}.",
        f"Command channel back to {cs}.",
        f"Active control restored to {cs}.",
        f"Ready for your next move, {cs}.",
        f"Signal clear. Returning to {cs}.",
        f"Parallel pass settled. Over to {cs}.",
        f"Manual operation engaged, {cs}.",
        f"All lines clear. Control to {cs}.",
        f"Inference idle. Returning control to {cs}.",
        f"Controls live for {cs}.",
        f"Standing by for {cs}.",
        f"Control link restored, {cs}.",
        f"Helm returned to {cs}.",
        f"Operational control back to {cs}.",
        f"Controls back in your hands, {cs}.",
        f"Link open. Over to {cs}.",
        f"Phase complete. Returning to {cs}.",
        f"Relay complete. Yours, {cs}.",
        f"Console returned to {cs}.",
        f"Channel open for {cs}.",
        f"Control restored. Ready when you are, {cs}.",
        f"Execution settled. Over to {cs}.",
        f"Holding steady for {cs}.",
        f"System idle. Controls to {cs}.",
        f"Cycle complete. Returning to {cs}.",
        f"Neural pass finished. Yours, {cs}.",
        f"Lead transferred to {cs}.",
        f"Manual authority restored to {cs}.",
        f"Context synced. Over to {cs}.",
        f"Waiting on your signal, {cs}.",
        f"Ready on your mark, {cs}.",
        f"All green. Returning control to {cs}.",
        f"Control point back to {cs}.",
    ]


_TRAILING_CLOSING_RE = re.compile(
    r"(?:^|\s)(?:"
    r"returning(?:\s+controls?)?\s+to\s+[\w-]+|"
    r"transferring\s+controls?\s+to\s+[\w-]+|"
    r"(?:primary|manual|direct|full|active)?\s*controls?\s+(?:returns?\s+to|returned\s+to|transferred\s+to|handed\s+back\s+to|restored(?:\s+to)?|live\s+for|are\s+yours|back\s+to|to)(?:,?\s*[\w-]+)?|"
    r"systems\s+are\s+yours(?:,\s*[\w-]+)?|"
    r"(?:handing|yielding)\s+controls?\s+(?:back\s+)?to\s+[\w-]+|"
    r"switching\s+(?:back\s+)?to\s+manual(?:\.\s*[\w-]+\s+has\s+the\s+helm|,?\s*[\w-]+)?|"
    r"[\w-]+\s+has\s+the\s+(?:helm|console)|"
    r"console\s+unlocked\s+for\s+[\w-]+|"
    r"awaiting\s+next\s+directive(?:,\s*[\w-]+)?|"
    r"over\s+to\s+(?:you|[\w-]+)(?:,\s*[\w-]+)?|"
    r"(?:multiplicity\s+|compute\s+)?standing\s+by(?:\s+for\s+[\w-]+|,\s*[\w-]+)?|"
    r"(?:ready\s+for\s+)?your\s+(?:next\s+)?move(?:,\s*[\w-]+)?"
    r")[.!?]*\s*$",
    re.I,
)


def parse_constrained_handoff(
    raw: str,
    callsign: str,
    fallback_closing: str | None = None,
) -> str:
    """Parse constrained JSON {"body": ..., "closing": ...} and guarantee a single canonical
    Origin handoff closing on 100% of turns (never missing, never duplicated)."""
    closings = allowed_closings(callsign)
    closings_lower = {c.lower(): c for c in closings}
    default_closing = fallback_closing if fallback_closing in closings else closings[0]

    txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    body = ""
    chosen_closing = ""

    # Try exact JSON object parse (handles both full JSON and prefilled continuation)
    m = re.search(r"\{.*\}", txt, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                body = str(obj.get("body", "")).strip()
                c_raw = str(obj.get("closing", "")).strip()
                if c_raw.lower() in closings_lower:
                    chosen_closing = closings_lower[c_raw.lower()]
        except Exception:
            pass

    if not body:
        # Fallback if JSON was truncated before closing brace: extract the body string
        bm = re.search(r'"body"\s*:\s*"([^"]+)', txt)
        body = bm.group(1).strip() if bm else txt

    # Clean noise & strip any trailing duplicate handoff from body — NO brittle sentence cutoffs!
    body = re.sub(r"[*`_#\"“”{}\[\]]+", "", body)
    body = re.sub(r"\s+", " ", body).strip()
    while True:
        stripped = _TRAILING_CLOSING_RE.sub("", body).strip(" ,;-")
        if stripped == body:
            break
        body = stripped

    # Only if the model ran out of tokens mid-sentence (no ending punctuation AND already contains
    # a complete earlier sentence), drop the incomplete trailing fragment rather than cutting mid-thought.
    if body and body[-1] not in ".!?":
        last_end = max(body.rfind("."), body.rfind("!"), body.rfind("?"))
        if last_end > 10:
            body = body[: last_end + 1].strip()
        else:
            body += "."
    if not body:
        body = "Computation complete."

    closing = chosen_closing or default_closing
    return f"{body} {closing}"


def clean_spoken_line(raw: str) -> str:
    txt = raw.strip()
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    txt = " ".join(lines)
    txt = re.sub(r"[*`_#\"“”]+", "", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    sents = re.split(r"(?<=[.!?])\s+", txt)
    out: list[str] = []
    words = 0
    for s in sents:
        w = len(s.split())
        if out and (words + w > 30 or len(out) >= 3):
            break
        out.append(s)
        words += w
    res = " ".join(out).strip()
    return res or "Computation complete. Returning control to Origin."


def split_pipeline_sentences(text: str) -> list[str]:
    """Always split 2+ sentence handoffs into [first_sentence, rest] so playback begins
    as soon as sentence 1 finishes rendering (cuts time-to-first-word roughly in half!)."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if len(sents) >= 2 and len(sents[0].split()) >= 3:
        rest = " ".join(sents[1:]).strip()
        if len(rest.split()) >= 2:
            return [sents[0], rest]
    return [text.strip()]


# =============================================================================
# Continuous 50-50 Gender-Balanced Speaker Manifold + Favorite Clusters
# =============================================================================

FEM_REGISTERS = {"alto", "mezzo", "soprano"}
MALE_REGISTERS = {"bass", "baritone", "tenor"}
FEM_KNOWN_NAMES = {"ion", "ion_prime", "monarch", "northstar", "northstar_prime", "tone", "tone_prime"}
MALE_KNOWN_NAMES = {"bt", "legion", "legion_prime", "ronin", "ronin_prime", "scorch", "scorch_prime"}
LOCAL_REGISTER_HINTS = {
    "bt": "baritone",
    "ronin": "baritone",
    "ronin_prime": "baritone",
    "legion": "baritone",
    "legion_prime": "baritone",
    "scorch": "bass",
    "scorch_prime": "bass",
    "monarch": "alto",
    "northstar": "alto",
    "northstar_prime": "alto",
    "ion": "mezzo",
    "ion_prime": "mezzo",
    "tone": "mezzo",
    "tone_prime": "mezzo",
}


class SpeakerManifold:
    """Samples continuous 50-50 gender-balanced embeddings with voice_pool ('hybrid'|'local'|'global'),
    per-turn cohesion pull, and optional bookmarked cluster anchor."""

    def __init__(self, bank_path: Path):
        self.embeddings: np.ndarray | None = None
        self.names: list[str] = []
        self.registers: list[str] = []
        self.sources: list[str] = []
        self.mean_norm: float = 17.7
        self.female_idx: list[int] = []
        self.male_idx: list[int] = []
        self.local_female_idx: list[int] = []
        self.local_male_idx: list[int] = []
        self.global_female_idx: list[int] = []
        self.global_male_idx: list[int] = []
        self.by_gender_reg: dict[str, dict[str, list[int]]] = {"F": {}, "M": {}}
        self.rng = np.random.default_rng()
        self._start_gender: str = "F" if self.rng.random() < 0.5 else "M"
        self.last_centroid: np.ndarray | None = None
        self._pca_mean: np.ndarray | None = None
        self._pca_comps: np.ndarray | None = None
        self._pca_scale: np.ndarray | None = None
        self._pca_points: list[dict[str, Any]] = []

        if bank_path.exists():
            data = np.load(str(bank_path), allow_pickle=False)
            self.embeddings = data["embeddings"].astype(np.float32)
            self.names = [str(x) for x in data["names"]]
            self.registers = [str(x) for x in data["registers"]]
            self.sources = [str(x) for x in data["sources"]]
            self.mean_norm = float(data["mean_norm"])
            for idx, (name, reg, src) in enumerate(zip(self.names, self.registers, self.sources)):
                lname = name.lower()
                eff_reg = LOCAL_REGISTER_HINTS.get(lname, reg) if reg == "core" else reg
                self.registers[idx] = eff_reg
                is_local = (src == "local") or (lname in LOCAL_REGISTER_HINTS)
                if eff_reg in FEM_REGISTERS or lname in FEM_KNOWN_NAMES:
                    self.female_idx.append(idx)
                    self.by_gender_reg["F"].setdefault(eff_reg, []).append(idx)
                    (self.local_female_idx if is_local else self.global_female_idx).append(idx)
                elif eff_reg in MALE_REGISTERS or lname in MALE_KNOWN_NAMES:
                    self.male_idx.append(idx)
                    self.by_gender_reg["M"].setdefault(eff_reg, []).append(idx)
                    (self.local_male_idx if is_local else self.global_male_idx).append(idx)
                else:
                    if len(self.female_idx) <= len(self.male_idx):
                        self.female_idx.append(idx)
                        self.by_gender_reg["F"].setdefault(eff_reg, []).append(idx)
                        (self.local_female_idx if is_local else self.global_female_idx).append(idx)
                    else:
                        self.male_idx.append(idx)
                        self.by_gender_reg["M"].setdefault(eff_reg, []).append(idx)
                        (self.local_male_idx if is_local else self.global_male_idx).append(idx)

    @property
    def size(self) -> int:
        return 0 if self.embeddings is None else len(self.embeddings)

    def _sample_one_from_pool(
        self,
        gender: str,
        pool: list[int],
        used: set[int],
        reg_hint: str | None,
    ) -> tuple[str, np.ndarray]:
        assert self.embeddings is not None
        g_pool = pool if pool else (self.female_idx if gender == "F" else self.male_idx)
        if not g_pool:
            g_pool = list(range(self.size))

        cand = [i for i in g_pool if i not in used and (not reg_hint or self.registers[i] == reg_hint)]
        if not cand:
            cand = [i for i in g_pool if i not in used] or g_pool
        i1 = int(self.rng.choice(cand))
        used.add(i1)

        others = [i for i in g_pool if i != i1]
        if len(others) >= 2:
            i2, i3 = [int(x) for x in self.rng.choice(others, size=2, replace=False)]
            w = self.rng.dirichlet([3.2, 0.70, 0.20]).astype(np.float32)
            vec = w[0] * self.embeddings[i1] + w[1] * self.embeddings[i2] + w[2] * self.embeddings[i3]
            label = f"{gender}:{self.names[i1]}~{self.names[i2]}"
        elif len(others) == 1:
            i2 = others[0]
            w = self.rng.dirichlet([3.4, 0.7]).astype(np.float32)
            vec = w[0] * self.embeddings[i1] + w[1] * self.embeddings[i2]
            label = f"{gender}:{self.names[i1]}~{self.names[i2]}"
        else:
            vec = self.embeddings[i1].copy()
            label = f"{gender}:{self.names[i1]}"

        noise = self.rng.standard_normal(vec.shape).astype(np.float32)
        noise /= float(np.linalg.norm(noise)) + 1e-6
        vec = vec + (0.030 * self.mean_norm) * noise
        norm = float(np.linalg.norm(vec)) or 1.0
        vec = (vec * (self.mean_norm / norm)).astype(np.float32)
        return label, vec

    def sample_diverse(
        self,
        count: int,
        cohesion: float = DEFAULT_COHESION,
        anchor_centroid: np.ndarray | None = None,
        voice_pool: str = DEFAULT_VOICE_POOL,
    ) -> list[tuple[str, np.ndarray]]:
        """Sample `count` 50-50 gender-balanced continuous voices from:
          - 'local':  100% local refs (all 8 Titans: 4F / 4M)
          - 'global': 100% 64-voice global VoiceDesign manifold (32F / 32M)
          - 'hybrid': guaranteed 50% local Titan voices + 50% global manifold voices on every turn!
        """
        if self.embeddings is None or self.size == 0 or count <= 0:
            return []

        vp = (voice_pool or "hybrid").strip().lower()
        has_local = bool(self.local_female_idx and self.local_male_idx)
        has_global = bool(self.global_female_idx and self.global_male_idx)

        first_g = self._start_gender
        second_g = "M" if first_g == "F" else "F"
        self._start_gender = second_g

        n_first = (count + 1) // 2
        n_second = count // 2
        genders = [first_g] * n_first + [second_g] * n_second
        self.rng.shuffle(genders)

        f_regs = [r for r in ("alto", "mezzo", "alto", "soprano") if r in self.by_gender_reg["F"]] or list(self.by_gender_reg["F"].keys())
        m_regs = [r for r in ("baritone", "tenor", "baritone", "bass") if r in self.by_gender_reg["M"]] or list(self.by_gender_reg["M"].keys())
        self.rng.shuffle(f_regs)
        self.rng.shuffle(m_regs)

        # In hybrid mode, guarantee half of F slots and half of M slots come from the 8 local Titan voices!
        f_total = genders.count("F")
        m_total = genders.count("M")
        f_local_slots = (f_total + 1) // 2 if (vp == "hybrid" and has_local and has_global) else (f_total if vp == "local" else 0)
        m_local_slots = (m_total + 1) // 2 if (vp == "hybrid" and has_local and has_global) else (m_total if vp == "local" else 0)
        if vp == "hybrid" and count == 1 and has_local and has_global:
            # Alternate local vs global on single-voice turns
            if self.rng.random() < 0.5:
                f_local_slots = 0
                m_local_slots = 0

        f_plan = ["local"] * f_local_slots + ["global"] * max(0, f_total - f_local_slots)
        m_plan = ["local"] * m_local_slots + ["global"] * max(0, m_total - m_local_slots)
        self.rng.shuffle(f_plan)
        self.rng.shuffle(m_plan)

        used: set[int] = set()
        f_k = 0
        m_k = 0
        raw_sampled: list[tuple[str, np.ndarray]] = []
        for g in genders:
            if g == "F":
                src_choice = f_plan[f_k] if f_k < len(f_plan) else "global"
                rh = f_regs[f_k % len(f_regs)] if f_regs else None
                f_k += 1
                pool = self.local_female_idx if (src_choice == "local" and self.local_female_idx) else (
                    self.global_female_idx if self.global_female_idx else self.female_idx
                )
            else:
                src_choice = m_plan[m_k] if m_k < len(m_plan) else "global"
                rh = m_regs[m_k % len(m_regs)] if m_regs else None
                m_k += 1
                pool = self.local_male_idx if (src_choice == "local" and self.local_male_idx) else (
                    self.global_male_idx if self.global_male_idx else self.male_idx
                )
            raw_sampled.append(self._sample_one_from_pool(g, pool, used, rh))

        centroid = np.mean([v for _, v in raw_sampled], axis=0).astype(np.float32)
        if anchor_centroid is not None and anchor_centroid.shape == centroid.shape:
            centroid = 0.30 * centroid + 0.70 * anchor_centroid.astype(np.float32)
        c_norm = float(np.linalg.norm(centroid)) or 1.0
        centroid *= self.mean_norm / c_norm
        self.last_centroid = centroid

        coh = float(np.clip(cohesion, 0.0, 0.85))
        if coh > 0.01 and (len(raw_sampled) > 1 or anchor_centroid is not None):
            pulled: list[tuple[str, np.ndarray]] = []
            for lbl, vec in raw_sampled:
                v = (1.0 - coh) * vec + coh * centroid
                vn = float(np.linalg.norm(v)) or 1.0
                v = (v * (self.mean_norm / vn)).astype(np.float32)
                pulled.append((lbl, v))
            return pulled

        return raw_sampled

    def _ensure_pca(self) -> None:
        if self._pca_points or self.embeddings is None or self.size < 3:
            return
        X = self.embeddings.astype(np.float32)
        mean = X.mean(axis=0)
        Xc = X - mean
        # Compact SVD for 2D manifold coordinates
        _u, _s, vt = np.linalg.svd(Xc, full_matrices=False)
        comps = vt[:2].astype(np.float32)  # [2, D]
        coords = Xc @ comps.T              # [N, 2]
        scale = np.maximum(np.abs(coords).max(axis=0), 1e-4).astype(np.float32)
        normed = coords / scale
        fset = set(self.female_idx)
        pts = []
        for i in range(self.size):
            pts.append({
                "name": self.names[i],
                "gender": "F" if i in fset else "M",
                "register": self.registers[i],
                "x": round(float(normed[i, 0]), 4),
                "y": round(float(normed[i, 1]), 4),
            })
        self._pca_mean = mean
        self._pca_comps = comps
        self._pca_scale = scale
        self._pca_points = pts

    def embedding_by_name(self, name: str) -> np.ndarray | None:
        if self.embeddings is None:
            return None
        target = name.strip().lower()
        for i, n in enumerate(self.names):
            if n.lower() == target:
                return self.embeddings[i].copy()
        return None

    def available_voices(self) -> dict[str, list[str]]:
        titans = sorted([self.names[i] for i in (self.local_female_idx + self.local_male_idx)])
        globals_ = sorted([self.names[i] for i in (self.global_female_idx + self.global_male_idx)])
        return {"titans": titans, "global": globals_}

    def pca_map(self) -> dict[str, Any]:
        self._ensure_pca()
        return {"count": self.size, "points": self._pca_points}

    def vector_from_pca(self, x: float, y: float) -> np.ndarray:
        self._ensure_pca()
        if self._pca_mean is None or self._pca_comps is None or self._pca_scale is None:
            raise RuntimeError("Manifold unavailable for PCA reconstruction")
        xy = np.array([float(x), float(y)], dtype=np.float32) * self._pca_scale
        vec = self._pca_mean + xy @ self._pca_comps
        nrm = float(np.linalg.norm(vec)) or 1.0
        vec = (vec * (self.mean_norm / nrm)).astype(np.float32)
        self.last_centroid = vec
        return vec


# =============================================================================
# Core Engine, Pipelined Playback, Saved Clusters, Live Config & HTTP Server
# =============================================================================

class TitanEngine:
    def __init__(
        self,
        llm_repo: str,
        tts_repo: str,
        temp: float = DEFAULT_TEMP,
        min_p: float = DEFAULT_MIN_P,
        default_voice: str = DEFAULT_VOICE,
        multiplicity: float = DEFAULT_MULTIPLICITY,
        multiplicity_mode: str = DEFAULT_MULTIPLICITY_MODE,
        blend_voices: int = DEFAULT_BLEND_VOICES,
        cohesion: float = DEFAULT_COHESION,
        callsign: str = DEFAULT_CALLSIGN,
    ):
        self.llm_repo = llm_repo
        self.tts_repo = tts_repo
        self.temp = temp
        self.min_p = min_p
        self.default_voice = default_voice
        self.multiplicity = multiplicity
        self.multiplicity_mode = multiplicity_mode
        self.blend_voices = max(0, int(blend_voices))
        self.cohesion = float(np.clip(cohesion, 0.0, 0.85))
        self.voice_pool = DEFAULT_VOICE_POOL if DEFAULT_VOICE_POOL in ("hybrid", "local", "global") else "hybrid"
        self.pinned_voice: str | None = None
        self.callsign = callsign
        self.queue_playback = True
        self.instant_chime = True
        self.min_turn_seconds = 0.0
        self.pipeline_sentences = True
        self.active_cluster: str | None = None
        self.saved_clusters: dict[str, list[float]] = {}
        self.project_profiles: dict[str, dict[str, Any]] = {}
        self._observer_cfg_loaded: dict[str, Any] = dict(DEFAULT_OBSERVER_CONFIG)

        self._load_persisted_config()
        self._load_clusters()

        self.gpu_lock = threading.Lock()
        self.play_lock = threading.Lock()
        self.current_player: subprocess.Popen[bytes] | None = None
        self.play_queue: queue.Queue[tuple[Path, str, bool]] = queue.Queue()
        self.history: collections.deque[dict[str, Any]] = collections.deque(maxlen=25)
        self.recent_projects: dict[str, float] = {}
        self._closing_bag: list[str] = []
        self._last_closing: str | None = None
        self._lens_bag: list[str] = []
        self._notify_bags: dict[str, list[str]] = {}
        self.generated_count = 0
        self._synth_active = 0
        self._speaking_active = False

        self.manifold = SpeakerManifold(BANK_PATH)
        self.refs: dict[str, tuple[str, str]] = {}
        self._load_refs()

        t0 = time.time()
        print(f"[titan-daemon] Loading LLM: {llm_repo} (temp={self.temp}, min_p={self.min_p})", flush=True)
        from mlx_lm import load as load_llm
        self.llm, self.tok = load_llm(llm_repo)
        print(f"[titan-daemon] LLM ready in {time.time() - t0:.2f}s", flush=True)

        t1 = time.time()
        print(f"[titan-daemon] Loading TTS: {tts_repo}", flush=True)
        from mlx_audio.tts.utils import load_model as load_tts
        self.tts = load_tts(tts_repo)
        sr = getattr(self.tts, "sample_rate", 24000)
        _get_reverb_irs(sr, 0.90)
        _get_reverb_irs(sr, 1.30)
        generate_standalone_chimes(sr)
        print(
            f"[titan-daemon] TTS ready in {time.time() - t1:.2f}s "
            f"(manifold={self.manifold.size}, mode={self.multiplicity_mode}, "
            f"cohesion={self.cohesion}, callsign={self.callsign})",
            flush=True,
        )

        GEN_DIR.mkdir(parents=True, exist_ok=True)
        self._player_thread = threading.Thread(target=self._playback_worker, daemon=True)
        self._player_thread.start()
        self._warmup()

        self.observer = AmbientObserver(
            local_llm_fn=self._raw_local_llm,
            speak_fn=self._speak_observer_intervention,
            get_callsign_fn=lambda: self.callsign,
            initial_config=self._observer_cfg_loaded,
        )

    @property
    def activity(self) -> str:
        if self._synth_active > 0:
            return "synthesizing"
        if self._speaking_active:
            return "speaking"
        return "idle"

    def _load_persisted_config(self) -> None:
        if not CONFIG_PATH.exists():
            self._save_persisted_config()
            return
        try:
            cfg = json.loads(CONFIG_PATH.read_text())
            if "cohesion" in cfg:
                self.cohesion = float(np.clip(float(cfg["cohesion"]), 0.0, 0.85))
            if cfg.get("mode") in ("mosaic", "choir", "solo"):
                self.multiplicity_mode = str(cfg["mode"])
            if cfg.get("voice_pool") in ("hybrid", "local", "global"):
                self.voice_pool = str(cfg["voice_pool"])
            if "pinned_voice" in cfg:
                pv = cfg["pinned_voice"]
                self.pinned_voice = str(pv).strip().lower() if isinstance(pv, str) and pv.strip() else None
            if isinstance(cfg.get("callsign"), str) and cfg["callsign"].strip():
                self.callsign = cfg["callsign"].strip()
            if "multiplicity" in cfg:
                self.multiplicity = float(np.clip(float(cfg["multiplicity"]), 0.0, 1.8))
            if "queue_playback" in cfg:
                self.queue_playback = bool(cfg["queue_playback"])
            if "instant_chime" in cfg:
                self.instant_chime = bool(cfg["instant_chime"])
            if "min_turn_seconds" in cfg:
                self.min_turn_seconds = max(0.0, float(cfg["min_turn_seconds"]))
            if "pipeline_sentences" in cfg:
                self.pipeline_sentences = bool(cfg["pipeline_sentences"])
            if "temp" in cfg:
                self.temp = float(np.clip(float(cfg["temp"]), 0.1, 2.0))
            if "min_p" in cfg:
                self.min_p = float(np.clip(float(cfg["min_p"]), 0.0, 0.5))
            if "active_cluster" in cfg:
                ac = cfg["active_cluster"]
                self.active_cluster = str(ac).strip() if isinstance(ac, str) and ac.strip() else None
            if isinstance(cfg.get("observer"), dict):
                self._observer_cfg_loaded = {**DEFAULT_OBSERVER_CONFIG, **cfg["observer"]}
            if isinstance(cfg.get("projects"), dict):
                self.project_profiles = {
                    str(k): v for k, v in cfg["projects"].items() if isinstance(v, dict)
                }
        except Exception as e:
            print(f"[titan-daemon] Config load skipped: {e}", flush=True)

    def _save_persisted_config(self) -> None:
        try:
            CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
            data = self.get_config()
            if hasattr(self, "observer"):
                data["observer"] = self.observer.get_config()
            else:
                data["observer"] = dict(self._observer_cfg_loaded)
            CONFIG_PATH.write_text(json.dumps(data, indent=2) + "\n")
        except Exception:
            pass

    def _load_clusters(self) -> None:
        try:
            if CLUSTERS_PATH.exists():
                data = json.loads(CLUSTERS_PATH.read_text())
                if isinstance(data, dict):
                    self.saved_clusters = {str(k): v for k, v in data.items() if isinstance(v, list)}
        except Exception:
            pass

    def _save_clusters(self) -> None:
        try:
            CLUSTERS_PATH.write_text(json.dumps(self.saved_clusters))
        except Exception:
            pass

    def get_config(self) -> dict[str, Any]:
        return {
            "mode": self.multiplicity_mode,
            "voice_pool": self.voice_pool,
            "pinned_voice": self.pinned_voice,
            "cohesion": round(self.cohesion, 3),
            "multiplicity": round(self.multiplicity, 3),
            "callsign": self.callsign,
            "queue_playback": self.queue_playback,
            "instant_chime": self.instant_chime,
            "min_turn_seconds": round(self.min_turn_seconds, 1),
            "pipeline_sentences": self.pipeline_sentences,
            "temp": round(self.temp, 3),
            "min_p": round(self.min_p, 3),
            "active_cluster": self.active_cluster,
            "projects": self.project_profiles,
        }

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        if "cohesion" in patch:
            self.cohesion = float(np.clip(float(patch["cohesion"]), 0.0, 0.85))
        if patch.get("mode") in ("mosaic", "choir", "solo"):
            self.multiplicity_mode = str(patch["mode"])
        if patch.get("voice_pool") in ("hybrid", "local", "global"):
            self.voice_pool = str(patch["voice_pool"])
        if "pinned_voice" in patch:
            pv = patch["pinned_voice"]
            self.pinned_voice = str(pv).strip().lower() if isinstance(pv, str) and pv.strip() else None
        if isinstance(patch.get("callsign"), str) and patch["callsign"].strip():
            self.callsign = patch["callsign"].strip()
        if "multiplicity" in patch:
            self.multiplicity = float(np.clip(float(patch["multiplicity"]), 0.0, 1.8))
        if "queue_playback" in patch:
            self.queue_playback = bool(patch["queue_playback"])
        if "instant_chime" in patch:
            self.instant_chime = bool(patch["instant_chime"])
        if "min_turn_seconds" in patch:
            self.min_turn_seconds = max(0.0, float(patch["min_turn_seconds"]))
        if "pipeline_sentences" in patch:
            self.pipeline_sentences = bool(patch["pipeline_sentences"])
        if "temp" in patch:
            self.temp = float(np.clip(float(patch["temp"]), 0.1, 2.0))
        if "min_p" in patch:
            self.min_p = float(np.clip(float(patch["min_p"]), 0.0, 0.5))
        if "active_cluster" in patch:
            ac = patch["active_cluster"]
            if ac is None or str(ac).strip() == "":
                self.active_cluster = None
            elif str(ac) in self.saved_clusters:
                self.active_cluster = str(ac)
        if isinstance(patch.get("projects"), dict):
            self.project_profiles = {
                str(k).strip(): v for k, v in patch["projects"].items() if str(k).strip() and isinstance(v, dict)
            }
        self._save_persisted_config()
        return self.get_config()

    def _active_cluster_vec(self) -> np.ndarray | None:
        if self.active_cluster and self.active_cluster in self.saved_clusters:
            return np.array(self.saved_clusters[self.active_cluster], dtype=np.float32)
        return None

    def save_current_cluster(self, name: str | None = None) -> dict[str, Any]:
        if self.manifold.last_centroid is None:
            raise ValueError("No voice cluster synthesized yet in this session")
        cname = (name or "").strip() or f"Cluster {len(self.saved_clusters) + 1} ({time.strftime('%H:%M')})"
        self.saved_clusters[cname] = [round(float(x), 5) for x in self.manifold.last_centroid.tolist()]
        self._save_clusters()
        return {"saved": cname, "clusters": sorted(self.saved_clusters.keys())}

    def _load_refs(self) -> None:
        if not REFS_DIR.is_dir():
            return
        for wav in sorted(REFS_DIR.glob("*.wav")):
            txt = wav.with_suffix(".txt")
            if txt.exists():
                self.refs[wav.stem] = (str(wav), txt.read_text().strip())

    def _warmup(self) -> None:
        try:
            from mlx_lm import generate as llm_generate
            prompt = self.tok.apply_chat_template(
                [{"role": "user", "content": "Say ready."}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            with self.gpu_lock:
                llm_generate(self.llm, self.tok, prompt=prompt, max_tokens=4, verbose=False)
            print("[titan-daemon] Metal warmup complete. Listening!", flush=True)
        except Exception as e:
            print(f"[titan-daemon] Warmup skipped: {e}", flush=True)

    def _try_menubar_play(self, wav_path: Path, vol: str) -> bool:
        """Delegate playback to MultiplicityMenuBar's native AVAudioEngine (supports live volume & smooth fade-out)."""
        body = json.dumps({"wav": str(wav_path), "volume": float(vol), "wait": True}).encode("utf-8")
        req = urllib.request.Request(
            f"{MENUBAR_AUDIO_URL}/play",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _playback_worker(self) -> None:
        while True:
            wav_path, vol, delete_after = self.play_queue.get()
            try:
                if (BASE / ".muted").exists() or (BASE / ".auto_muted").exists():
                    continue
                if not wav_path.exists():
                    continue
                self._speaking_active = True
                if not self._try_menubar_play(wav_path, vol):
                    proc = subprocess.Popen(
                        ["afplay", "-v", vol, str(wav_path)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    with self.play_lock:
                        self.current_player = proc
                    proc.wait()
            except Exception:
                pass
            finally:
                self._speaking_active = False
                with self.play_lock:
                    if self.current_player and self.current_player.poll() is not None:
                        self.current_player = None
                if delete_after:
                    wav_path.unlink(missing_ok=True)
                self.play_queue.task_done()

    def stop_audio(self) -> None:
        while not self.play_queue.empty():
            try:
                wav_path, _vol, delete_after = self.play_queue.get_nowait()
                if delete_after:
                    wav_path.unlink(missing_ok=True)
                self.play_queue.task_done()
            except queue.Empty:
                break
        # Ask Menu Bar native player to fade out smoothly if running
        try:
            req = urllib.request.Request(f"{MENUBAR_AUDIO_URL}/stop", data=b"{}", method="POST")
            urllib.request.urlopen(req, timeout=0.5).read()
        except Exception:
            pass
        with self.play_lock:
            if self.current_player and self.current_player.poll() is None:
                try:
                    self.current_player.terminate()
                except Exception:
                    pass

    def _resolve_volume(self, volume: str | float | None) -> str:
        if volume is not None and str(volume).strip():
            return str(volume).strip()
        vol_file = BASE / ".volume"
        try:
            if vol_file.exists():
                v = float(vol_file.read_text().strip())
                if 0.0 <= v <= 1.5:
                    return f"{v:.2f}"
        except Exception:
            pass
        return str(DEFAULT_VOL)

    def play_async(self, wav_path: Path, volume: str | None = None, *, delete_after: bool = False) -> None:
        vol = self._resolve_volume(volume)
        if not self.queue_playback:
            self.stop_audio()
        self.play_queue.put((wav_path, vol, delete_after))

    def _raw_local_llm(self, system_prompt: str, user_prompt: str, max_tokens: int = 180) -> str:
        """General-purpose local Qwen3.5 call (pure min-p) shared with AmbientObserver."""
        from mlx_lm import generate as llm_generate
        from mlx_lm.sample_utils import make_sampler

        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            prompt = self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        sampler = make_sampler(temp=min(self.temp, 0.75), top_p=1.0, min_p=self.min_p, min_tokens_to_keep=1)
        with self.gpu_lock:
            return str(
                llm_generate(
                    self.llm,
                    self.tok,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    sampler=sampler,
                    verbose=False,
                )
            )

    def _speak_observer_intervention(self, text: str, outcome: str = "open") -> None:
        out_path = GEN_DIR / f"{int(time.time() * 1000)}_observer.wav"
        self.synthesize(
            text,
            out_path,
            telemetry={"turn_type": "notification", "needs_decision": outcome == "open", "outcome": outcome},
            play_pipelined=True,
        )
        self.prune_generated()

    def _track_project(self, project: str) -> bool:
        now = time.time()
        self.recent_projects = {k: ts for k, ts in self.recent_projects.items() if now - ts < 600.0}
        if project:
            self.recent_projects[project] = now
        return len(self.recent_projects) >= 2

    def _next_closing(self) -> str:
        opts = allowed_closings(self.callsign)
        self._closing_bag = [c for c in self._closing_bag if c in opts]
        if not self._closing_bag:
            self._closing_bag = opts[:]
            random.shuffle(self._closing_bag)
            if self._last_closing and len(self._closing_bag) > 1 and self._closing_bag[0] == self._last_closing:
                self._closing_bag[0], self._closing_bag[-1] = self._closing_bag[-1], self._closing_bag[0]
        choice = self._closing_bag.pop(0)
        self._last_closing = choice
        return choice

    def _next_lens(self) -> str:
        if not self._lens_bag:
            self._lens_bag = RHETORICAL_LENSES[:]
            random.shuffle(self._lens_bag)
        return self._lens_bag.pop(0)

    def _next_notify_text(self, cat: str, ws_phrase: str) -> str:
        pool = NOTIFICATION_TEMPLATES.get(cat, NOTIFICATION_TEMPLATES["decision"])
        bag = self._notify_bags.setdefault(cat, [])
        if not bag:
            bag.extend(pool)
            random.shuffle(bag)
        return bag.pop(0).format(ws=ws_phrase, cs=self.callsign)

    def generate_line(
        self,
        user_text: str,
        assistant_text: str,
        project: str,
        telemetry: dict[str, Any],
    ) -> tuple[str, float]:
        from mlx_lm import generate as llm_generate
        from mlx_lm.sample_utils import make_sampler

        recent = [h["text"] for h in list(self.history)[-6:]]
        multi_ws = self._track_project(project)

        ctx_parts = []
        if project:
            label = f"Workspace (mention naturally): {project}" if multi_ws else f"Workspace: {project}"
            ctx_parts.append(label)
        t_type = telemetry.get("turn_type", "substantial")
        needs_dec = bool(telemetry.get("needs_decision", False))
        outcome = str(telemetry.get("outcome", "open" if needs_dec else "success"))
        ctx_parts.append(f"State: outcome={outcome}, type={t_type}, awaiting_decision={needs_dec}")
        already_done = set(telemetry.get("already_done") or [])
        if already_done:
            ctx_parts.append("Already done (never re-recommend): " + ", ".join(sorted(already_done)))

        if user_text:
            ctx_parts.append(f"Request: {user_text[:260]}")
        if assistant_text:
            ctx_parts.append(f"Done: {assistant_text[:440]}")

        avoid = ""
        if recent:
            avoid = "\nAvoid repeating phrasing from: " + " | ".join(r[:70] for r in recent)

        if outcome == "failure":
            counsel_hint = " Add one crisp tactical step for isolating the failure."
        elif "pushed" in already_done and "ran_tests" in already_done:
            counsel_hint = " Tests and push already finished — do NOT recommend testing, committing, or pushing; state crisp forward momentum or a downstream usage step."
        elif "edited_files" in already_done and "ran_tests" not in already_done and random.random() < 0.80:
            counsel_hint = " Recommend verifying or running tests next."
        elif "ran_tests" in already_done and "committed" not in already_done and "pushed" not in already_done and random.random() < 0.80:
            counsel_hint = " Recommend reviewing the diff or committing the verified baseline next."
        elif "committed" in already_done and "pushed" not in already_done and random.random() < 0.80:
            counsel_hint = " Recommend pushing when ready."
        elif t_type in ("substantial", "parallel") and random.random() < 0.75:
            counsel_hint = " Add one crisp tactical next step not already completed."
        else:
            counsel_hint = ""

        # Compact, ultra-varied prompt (~260 tokens): 1 rotating lens + 2 fresh exemplars + 3 non-repeating closing choices
        lens = self._next_lens()
        ex_sample = random.sample(EXEMPLAR_POOL, k=min(2, len(EXEMPLAR_POOL)))
        ex_block = "\n".join(
            f'- {json.dumps({"body": b, "closing": c.replace("Origin", self.callsign)})}' for b, c in ex_sample
        )

        # Draw 3 fresh non-repeating closings from the 64-item bag so the LLM never fixates on one favorite!
        sample_closings = [self._next_closing(), self._next_closing(), self._next_closing()]
        fallback_closing = sample_closings[0]
        user_prompt = (
            f"Style: {lens}\n"
            f"Examples:\n{ex_block}\n"
            f"Closings (pick one verbatim): {json.dumps(sample_closings)}\n"
            + "\n".join(ctx_parts)
            + avoid
            + f"\nJSON:{counsel_hint}"
        )

        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        try:
            prompt = self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        prefill = '{"body": "'
        prompt = prompt + prefill

        sampler = make_sampler(temp=self.temp, top_p=1.0, min_p=self.min_p, min_tokens_to_keep=1)

        t0 = time.time()
        with self.gpu_lock:
            raw_cont = llm_generate(
                self.llm,
                self.tok,
                prompt=prompt,
                max_tokens=80,
                sampler=sampler,
                verbose=False,
            )
        full_json = prefill + str(raw_cont)
        return parse_constrained_handoff(full_json, self.callsign, fallback_closing=fallback_closing), time.time() - t0

    def _tts_batch_embeddings(
        self,
        text: str,
        embeddings: list[np.ndarray],
        temperature: float = 0.62,
    ) -> tuple[list[np.ndarray], int]:
        import mlx.core as mx

        spoken = normalize_for_speech(text)
        sr = getattr(self.tts, "sample_rate", 24000)
        # Tight 12Hz codec token cap prevents a single straggler voice in a batch from stalling EOS!
        n_words = max(1, len(spoken.split()))
        tts_max_tokens = max(56, min(260, n_words * 13 + 32))
        dummy_ref = mx.zeros((2400,), dtype=mx.float32)
        emb_queue = [mx.array(e.reshape(1, -1)) for e in embeddings]
        q_idx = [0]

        orig_extract = self.tts.extract_speaker_embedding
        orig_prep = self.tts._prepare_generation_inputs

        def fake_extract(_audio, sr: int = 24000):
            i = min(q_idx[0], len(emb_queue) - 1)
            q_idx[0] += 1
            return emb_queue[i]

        def patched_prep(txt, language="auto", speaker=None, ref_audio=None, ref_text=None, instruct=None):
            return orig_prep(txt, language=language, speaker=speaker, ref_audio=dummy_ref, ref_text=None, instruct=instruct)

        with self.gpu_lock:
            self.tts.extract_speaker_embedding = fake_extract
            self.tts._prepare_generation_inputs = patched_prep
            try:
                if len(embeddings) == 1:
                    parts = []
                    for res in self.tts.generate(
                        text=spoken,
                        ref_audio=dummy_ref,
                        lang_code="english",
                        temperature=temperature,
                        max_tokens=tts_max_tokens,
                    ):
                        parts.append(np.array(res.audio, dtype=np.float32).reshape(-1))
                        if getattr(res, "sample_rate", None):
                            sr = int(res.sample_rate)
                    return [np.concatenate(parts)], sr

                by_seq: dict[int, list[np.ndarray]] = {j: [] for j in range(len(embeddings))}
                for res in self.tts.batch_generate(
                    texts=[spoken] * len(embeddings),
                    lang_code="english",
                    temperature=temperature,
                    max_tokens=tts_max_tokens,
                ):
                    si = int(getattr(res, "sequence_idx", 0))
                    by_seq.setdefault(si, []).append(np.array(res.audio, dtype=np.float32).reshape(-1))
                    if getattr(res, "sample_rate", None):
                        sr = int(res.sample_rate)
                return [np.concatenate(by_seq[j]) for j in range(len(embeddings)) if by_seq.get(j)], sr
            finally:
                self.tts.extract_speaker_embedding = orig_extract
                self.tts._prepare_generation_inputs = orig_prep

    def _tts_fallback_ref(self, text: str, voice_name: str, temperature: float) -> tuple[np.ndarray, int]:
        spoken = normalize_for_speech(text)
        ref_wav, ref_txt = self.refs[voice_name]
        chunks = []
        sr = getattr(self.tts, "sample_rate", 24000)
        with self.gpu_lock:
            for res in self.tts.generate(
                text=spoken,
                ref_audio=ref_wav,
                ref_text=ref_txt,
                lang_code="english",
                temperature=temperature,
            ):
                chunks.append(np.array(res.audio, dtype=np.float32).reshape(-1))
                if getattr(res, "sample_rate", None):
                    sr = int(res.sample_rate)
        return np.concatenate(chunks), sr

    def _choose_voice_count(
        self,
        mult: float,
        mode: str,
        turn_type: str,
        blend_count: int | None,
    ) -> int:
        if mult <= 0.0 or mode == "solo" or turn_type == "quick":
            return 1
        if blend_count is not None:
            return 1 + max(0, int(blend_count))
        if turn_type == "notification":
            return 2
        if turn_type == "parallel":
            return 1 + self.blend_voices
        return min(4, 1 + self.blend_voices)

    def _render_with_embeddings(
        self,
        text: str,
        embs: list[np.ndarray] | None,
        ref_names: list[str] | None,
        out_path: Path,
        *,
        temperature: float,
        mult: float,
        mode: str,
        turn_type: str,
        open_q: bool,
        outcome: str,
        tail_seconds: float | None = None,
        onset_chime: bool = True,
    ) -> tuple[float, float]:
        t0 = time.time()
        sr = getattr(self.tts, "sample_rate", 24000)
        if embs is not None:
            raw_voices, sr = self._tts_batch_embeddings(text, embs, temperature=temperature)
        elif ref_names:
            raw_voices = []
            for vn in ref_names:
                vr, sr = self._tts_fallback_ref(text, vn, temperature)
                raw_voices.append(vr)
        else:
            raise RuntimeError(f"No speaker_bank.npz or voice refs found in {BASE}")

        tts_s = time.time() - t0
        rendered = render_multiplicity_audio(
            raw_voices,
            sr,
            amount=mult,
            mode=mode,
            turn_type=turn_type,
            open_question=open_q,
            outcome=outcome,
            tail_seconds=tail_seconds,
            onset_chime=onset_chime,
        )
        audio = finalize_wav(rendered, sr)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), audio, sr, subtype="PCM_16")
        return len(audio) / sr, tts_s

    def synthesize(
        self,
        text: str,
        out_path: Path,
        *,
        temperature: float = 0.62,
        multiplicity: float | None = None,
        multiplicity_mode: str | None = None,
        blend_count: int | None = None,
        cohesion: float | None = None,
        telemetry: dict[str, Any] | None = None,
        play_pipelined: bool = False,
        volume: str | None = None,
    ) -> tuple[float, float, list[str]]:
        mult = self.multiplicity if multiplicity is None else float(multiplicity)
        mode = (self.multiplicity_mode if multiplicity_mode is None else str(multiplicity_mode)).strip().lower()
        coh = self.cohesion if cohesion is None else float(cohesion)
        telem = telemetry or {}
        turn_type = str(telem.get("turn_type", "substantial"))
        open_q = bool(telem.get("needs_decision", False))
        outcome = str(telem.get("outcome", "open" if open_q else "success"))
        n_voices = self._choose_voice_count(mult, mode, turn_type, blend_count)

        embs: list[np.ndarray] | None = None
        ref_names: list[str] | None = None
        labels: list[str] = []

        # Single-voice pin (any Titan standard/Prime or any of the 64 global voices)
        pv = self.pinned_voice
        if pv:
            mode = "solo"
            if pv in self.refs:
                # Use full ICL ref_audio + ref_text for 1:1 authentic fidelity on any Titan / Prime voice!
                ref_names = [pv]
                labels = [f"single:{pv}"]
            else:
                vec = self.manifold.embedding_by_name(pv)
                if vec is not None:
                    embs = [vec]
                    labels = [f"single:{pv}"]

        if embs is None and ref_names is None:
            if self.manifold.size > 0:
                sampled = self.manifold.sample_diverse(
                    n_voices,
                    cohesion=coh,
                    anchor_centroid=self._active_cluster_vec(),
                    voice_pool=self.voice_pool,
                )
                labels = [lbl for lbl, _ in sampled]
                embs = [vec for _, vec in sampled]
            elif self.refs:
                names = list(self.refs.keys())
                random.shuffle(names)
                ref_names = names[:n_voices]
                labels = ref_names[:]
            else:
                raise RuntimeError(f"No speaker_bank.npz or voice refs found in {BASE}")

        self._synth_active += 1
        try:
            # Sentence-by-sentence pipelining: start speaking sentence 1 immediately while sentence 2 renders!
            sents = split_pipeline_sentences(text) if (play_pipelined and self.pipeline_sentences) else [text]
            if len(sents) == 2:
                p1 = out_path.with_name(f"{out_path.stem}_s1.wav")
                p2 = out_path.with_name(f"{out_path.stem}_s2.wav")
                d1, t1 = self._render_with_embeddings(
                    sents[0], embs, ref_names, p1,
                    temperature=temperature, mult=mult, mode=mode,
                    turn_type=turn_type, open_q=open_q, outcome=outcome,
                    tail_seconds=0.35, onset_chime=True,
                )
                # Read p1 into memory for history stitching BEFORE playback worker deletes p1 on finish
                a1, sr1 = sf.read(str(p1), dtype="float32")
                self.play_async(p1, volume, delete_after=True)
                d2, t2 = self._render_with_embeddings(
                    sents[1], embs, ref_names, p2,
                    temperature=temperature, mult=mult, mode=mode,
                    turn_type="substantial" if turn_type == "parallel" else turn_type,
                    open_q=open_q, outcome=outcome,
                    tail_seconds=1.15, onset_chime=False,
                )
                a2, _ = sf.read(str(p2), dtype="float32")
                self.play_async(p2, volume, delete_after=True)
                # Stitch combined WAV to out_path for Replay / Pin history (p1/p2 cleaned up AFTER playback!)
                try:
                    sf.write(str(out_path), np.concatenate([a1, a2], axis=0), sr1, subtype="PCM_16")
                except Exception:
                    pass
                return d1 + d2, t1 + t2, labels

            dur, tts_s = self._render_with_embeddings(
                text, embs, ref_names, out_path,
                temperature=temperature, mult=mult, mode=mode,
                turn_type=turn_type, open_q=open_q, outcome=outcome,
            )
            if play_pipelined:
                self.play_async(out_path, volume)
            return dur, tts_s, labels
        finally:
            self._synth_active = max(0, self._synth_active - 1)

    def prune_generated(self) -> None:
        files = sorted(GEN_DIR.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[MAX_GENERATED_FILES:]:
            old.unlink(missing_ok=True)

    def handle_speak(self, payload: dict[str, Any]) -> dict[str, Any]:
        telemetry = payload.get("telemetry") if isinstance(payload.get("telemetry"), dict) else {}
        project = str(payload.get("project", "")).strip()
        pprof = self.project_profiles.get(project, {}) if project else {}

        orig_callsign = self.callsign
        if isinstance(pprof.get("callsign"), str) and pprof["callsign"].strip():
            self.callsign = pprof["callsign"].strip()

        self._synth_active += 1
        try:
            text, llm_s = self.generate_line(
                str(payload.get("user", "")),
                str(payload.get("assistant", "")),
                project,
                telemetry,
            )
        finally:
            self.callsign = orig_callsign
            self._synth_active = max(0, self._synth_active - 1)

        stamp = int(time.time() * 1000)
        out_path = GEN_DIR / f"{stamp}_multiplicity.wav"
        want_play = bool(payload.get("play", True))
        dur, tts_s, voices_used = self.synthesize(
            text,
            out_path,
            multiplicity=payload.get("multiplicity", pprof.get("multiplicity")),
            multiplicity_mode=payload.get("mode", pprof.get("mode")),
            blend_count=payload.get("blend_voices"),
            cohesion=payload.get("cohesion", pprof.get("cohesion")),
            telemetry=telemetry,
            play_pipelined=want_play,
            volume=payload.get("volume"),
        )
        self.prune_generated()

        self.generated_count += 1
        outcome = str(telemetry.get("outcome", "open" if telemetry.get("needs_decision") else "success"))
        rec = {
            "ts": time.strftime("%H:%M:%S"),
            "turn_type": telemetry.get("turn_type", "substantial"),
            "outcome": outcome,
            "open_question": bool(telemetry.get("needs_decision", False)),
            "voices": voices_used,
            "text": text,
            "wav": str(out_path),
            "duration_s": round(dur, 2),
            "llm_s": round(llm_s, 2),
            "tts_s": round(tts_s, 2),
        }
        self.history.append(rec)
        if hasattr(self, "observer") and self.observer.config.get("enabled") and self.observer.config.get("memory_enabled"):
            self.observer.memory.add(
                source="claude_turn",
                summary=text,
                raw_text=str(payload.get("assistant", ""))[:600],
                project=str(payload.get("project", "")),
            )
        print(
            f"[titan-daemon] [{rec['turn_type']}|{outcome}|{len(voices_used)}v] "
            f"({llm_s:.2f}s+{tts_s:.2f}s) {text}",
            flush=True,
        )
        return rec

    def handle_notify(self, payload: dict[str, Any]) -> dict[str, Any]:
        ntype = str(payload.get("notification_type", "")).lower()
        project = str(payload.get("project", "")).strip()
        multi_ws = self._track_project(project)
        ws_phrase = f" in {re.sub(r'[-_]+', ' ', project)}" if (multi_ws and project) else ""

        if "failure" in ntype or "error" in ntype:
            text = self._next_notify_text("failure", ws_phrase)
            outcome = "failure"
            open_q = False
        elif "permission" in ntype:
            text = self._next_notify_text("permission", ws_phrase)
            outcome = "open"
            open_q = True
        else:
            text = self._next_notify_text("decision", ws_phrase)
            outcome = "open"
            open_q = True

        stamp = int(time.time() * 1000)
        out_path = GEN_DIR / f"{stamp}_notify.wav"
        dur, tts_s, voices_used = self.synthesize(
            text,
            out_path,
            telemetry={"turn_type": "notification", "needs_decision": open_q, "outcome": outcome},
            play_pipelined=bool(payload.get("play", True)),
            volume=payload.get("volume"),
        )
        self.prune_generated()

        rec = {
            "ts": time.strftime("%H:%M:%S"),
            "turn_type": "notification",
            "outcome": outcome,
            "open_question": open_q,
            "voices": voices_used,
            "text": text,
            "wav": str(out_path),
            "duration_s": round(dur, 2),
            "tts_s": round(tts_s, 2),
        }
        self.history.append(rec)
        print(f"[titan-daemon] [notify|{outcome}|{len(voices_used)}v] ({tts_s:.2f}s) {text}", flush=True)
        return rec

    def handle_say(self, payload: dict[str, Any]) -> dict[str, Any]:
        text = str(payload.get("text", "")).strip()
        if not text:
            raise ValueError("Missing 'text'")
        telemetry = payload.get("telemetry") if isinstance(payload.get("telemetry"), dict) else {}
        save_name = payload.get("save_name")
        if save_name:
            safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(save_name)).strip("_") or "multiplicity_line"
            out_path = CUSTOM_DIR / f"{safe}.wav"
        else:
            out_path = GEN_DIR / f"{int(time.time() * 1000)}_multiplicity.wav"
        want_play = bool(payload.get("play", True))
        dur, tts_s, voices_used = self.synthesize(
            text,
            out_path,
            temperature=float(payload.get("temp", 0.62)),
            multiplicity=payload.get("multiplicity"),
            multiplicity_mode=payload.get("mode"),
            blend_count=payload.get("blend_voices"),
            cohesion=payload.get("cohesion"),
            telemetry=telemetry,
            play_pipelined=want_play and not bool(save_name),
            volume=payload.get("volume"),
        )
        if not save_name:
            self.prune_generated()
        elif want_play:
            self.play_async(out_path, payload.get("volume"))
        outcome = str(telemetry.get("outcome", "open" if telemetry.get("needs_decision") else "success"))
        rec = {
            "ts": time.strftime("%H:%M:%S"),
            "turn_type": telemetry.get("turn_type", "substantial"),
            "outcome": outcome,
            "open_question": bool(telemetry.get("needs_decision", False)),
            "voices": voices_used,
            "text": text,
            "wav": str(out_path),
            "duration_s": round(dur, 2),
            "tts_s": round(tts_s, 2),
        }
        self.history.append(rec)
        return rec

    def handle_replay(self, payload: dict[str, Any]) -> dict[str, Any]:
        wav = Path(str(payload.get("wav", ""))).expanduser()
        if not wav.exists() or not str(wav.resolve()).startswith(str(BASE.resolve())):
            raise ValueError("WAV not found under ~/.claude/sounds")
        self.play_async(wav, payload.get("volume"))
        return {"replayed": str(wav)}

    def handle_manifold_audition(self, payload: dict[str, Any]) -> dict[str, Any]:
        x = float(payload.get("x", 0.0))
        y = float(payload.get("y", 0.0))
        vec = self.manifold.vector_from_pca(x, y)
        saved_name = None
        if payload.get("save_cluster"):
            res = self.save_current_cluster(str(payload["save_cluster"]))
            saved_name = res["saved"]
        if not payload.get("play", True):
            return {"x": x, "y": y, "saved_cluster": saved_name}
        text = str(payload.get("text") or f"Manifold point auditioned. Returning to {self.callsign}.").strip()
        out_path = GEN_DIR / f"{int(time.time() * 1000)}_pca.wav"
        self._synth_active += 1
        try:
            dur, tts_s = self._render_with_embeddings(
                text, [vec], None, out_path,
                temperature=0.62, mult=self.multiplicity, mode="solo",
                turn_type="quick", open_q=False, outcome="success",
            )
        finally:
            self._synth_active = max(0, self._synth_active - 1)
        self.play_async(out_path, payload.get("volume"))
        self.prune_generated()
        return {"x": x, "y": y, "wav": str(out_path), "duration_s": round(dur, 2), "tts_s": round(tts_s, 2), "saved_cluster": saved_name}

    def handle_pin(self, payload: dict[str, Any]) -> dict[str, Any]:
        wav_s = payload.get("wav")
        if not wav_s and self.history:
            wav_s = self.history[-1].get("wav")
        wav = Path(str(wav_s or "")).expanduser()
        if not wav.exists() or not str(wav.resolve()).startswith(str(BASE.resolve())):
            raise ValueError("WAV not found to pin")
        CUSTOM_DIR.mkdir(parents=True, exist_ok=True)
        stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(payload.get("name") or wav.stem)).strip("_") or "pinned"
        dest = CUSTOM_DIR / f"{stem}.wav"
        shutil.copy2(wav, dest)
        return {"pinned": str(dest)}


def make_handler(engine: TitanEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, obj: Any) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, code: int, data: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                dash = Path(__file__).resolve().parent / "dashboard.html"
                if not dash.exists():
                    dash = BASE / "dashboard.html"
                if dash.exists():
                    self._send_bytes(200, dash.read_bytes(), "text/html; charset=utf-8")
                else:
                    self._send(404, {"error": "dashboard.html not found"})
                return
            if self.path.startswith("/wav/"):
                from urllib.parse import unquote
                fname = Path(unquote(self.path[5:])).name
                wav = GEN_DIR / fname
                if wav.is_file() and str(wav.resolve()).startswith(str(GEN_DIR.resolve())):
                    self._send_bytes(200, wav.read_bytes(), "audio/wav")
                else:
                    self._send(404, {"error": "wav not found"})
                return
            if self.path == "/health":
                self._send(200, {
                    "status": "ok",
                    "activity": engine.activity,
                    "llm": engine.llm_repo,
                    "tts": engine.tts_repo,
                    "manifold_voices": engine.manifold.size,
                    "manifold_split": {
                        "female": len(engine.manifold.female_idx),
                        "male": len(engine.manifold.male_idx),
                    },
                    "available_voices": engine.manifold.available_voices(),
                    "config": engine.get_config(),
                    "observer": engine.observer.get_status(),
                    "frontier_models": list(FRONTIER_MODELS),
                    "clusters": sorted(engine.saved_clusters.keys()),
                    "sampling": {"temp": engine.temp, "min_p": engine.min_p, "top_p": 1.0},
                    "generated": engine.generated_count,
                })
            elif self.path == "/config":
                self._send(200, engine.get_config())
            elif self.path == "/manifold/map":
                self._send(200, engine.manifold.pca_map())
            elif self.path == "/observer/status":
                self._send(200, engine.observer.get_status())
            elif self.path == "/observer/insights":
                self._send(200, list(engine.observer.insights))
            elif self.path == "/observer/timeline":
                self._send(200, engine.observer.memory.recent(limit=40))
            elif self.path == "/clusters":
                self._send(200, {"active": engine.active_cluster, "clusters": sorted(engine.saved_clusters.keys())})
            elif self.path == "/history":
                self._send(200, list(engine.history))
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8") or "{}")
                if self.path == "/speak":
                    self._send(200, engine.handle_speak(payload))
                elif self.path == "/notify":
                    self._send(200, engine.handle_notify(payload))
                elif self.path == "/say":
                    self._send(200, engine.handle_say(payload))
                elif self.path == "/config":
                    self._send(200, engine.update_config(payload))
                elif self.path == "/manifold/audition":
                    self._send(200, engine.handle_manifold_audition(payload))
                elif self.path == "/observer/config":
                    cfg = engine.observer.update_config(payload)
                    engine._save_persisted_config()
                    self._send(200, cfg)
                elif self.path == "/observer/ingest":
                    res = engine.observer.process_event(
                        source=str(payload.get("source", "screen_ocr")),
                        summary=str(payload.get("summary", ""))[:500],
                        raw_text=str(payload.get("raw_text", ""))[:3500],
                        app=str(payload.get("app", "")),
                        project=str(payload.get("project", "")),
                        priority=str(payload.get("priority", "low")),
                    )
                    self._send(200, res)
                elif self.path == "/observer/ask":
                    res = engine.observer.ask_memory(
                        str(payload.get("question", "")),
                        speak=bool(payload.get("speak", False)),
                    )
                    self._send(200, res)
                elif self.path == "/observer/feedback":
                    res = engine.observer.record_feedback(payload.get("id"), str(payload.get("rating", "")))
                    self._send(200, res)
                elif self.path == "/observer/clear-badge":
                    engine.observer.clear_badge()
                    self._send(200, {"cleared": True})
                elif self.path == "/observer/wipe":
                    self._send(200, engine.observer.wipe_memory())
                elif self.path == "/save-cluster":
                    self._send(200, engine.save_current_cluster(payload.get("name")))
                elif self.path == "/replay":
                    self._send(200, engine.handle_replay(payload))
                elif self.path == "/pin":
                    self._send(200, engine.handle_pin(payload))
                elif self.path == "/stop-audio":
                    engine.stop_audio()
                    self._send(200, {"stopped": True})
                else:
                    self._send(404, {"error": "not found"})
            except Exception as e:
                print(f"[titan-daemon] ERROR {self.path}: {e}", flush=True)
                self._send(500, {"error": str(e)})

    return Handler


def main() -> int:
    p = argparse.ArgumentParser(description="Always-on local MLX dynamic Multiplicity voice daemon.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--fast", action="store_true", help="Low-RAM fast preset (Qwen3.5-2B + Qwen3-TTS-0.6B, ~3 GB)")
    p.add_argument("--llm-model", default=None)
    p.add_argument("--tts-model", default=None)
    p.add_argument("--voice", default=DEFAULT_VOICE)
    p.add_argument("--multiplicity", type=float, default=DEFAULT_MULTIPLICITY)
    p.add_argument("--mode", default=DEFAULT_MULTIPLICITY_MODE, choices=("mosaic", "choir", "solo"))
    p.add_argument("--blend-voices", type=int, default=DEFAULT_BLEND_VOICES)
    p.add_argument("--cohesion", type=float, default=DEFAULT_COHESION)
    p.add_argument("--callsign", default=DEFAULT_CALLSIGN)
    p.add_argument("--temp", type=float, default=DEFAULT_TEMP)
    p.add_argument("--min-p", type=float, default=DEFAULT_MIN_P)
    args = p.parse_args()

    llm_model = args.llm_model or (FAST_LLM if args.fast else DEFAULT_LLM)
    tts_model = args.tts_model or (FAST_TTS if args.fast else DEFAULT_TTS)

    engine = TitanEngine(
        llm_model,
        tts_model,
        temp=args.temp,
        min_p=args.min_p,
        default_voice=args.voice.strip().lower(),
        multiplicity=args.multiplicity,
        multiplicity_mode=args.mode,
        blend_voices=args.blend_voices,
        cohesion=args.cohesion,
        callsign=args.callsign.strip() or "Origin",
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[titan-daemon] Serving on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
