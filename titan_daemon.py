#!/usr/bin/env -S uv run --no-project --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mlx-lm>=0.22.0",
#   "mlx-audio>=0.6.0",
#   "soundfile",
#   "numpy",
# ]
# ///
"""Always-on local MLX dynamic Multiplicity voice daemon for Claude Code (port 7274).

Features:
  - Warm local LLM (Qwen3.5-4B-MLX-8bit, or --fast Qwen3.5-2B) with pure min-p sampling.
  - Warm zero-shot voice-cloning TTS (Qwen3-TTS-12Hz-1.7B-Base-8bit, or --fast 0.6B)
    with continuous 50-50 gender-balanced Dirichlet hypersphere sampling over a 64+
    voice global human manifold (~/.claude/sounds/speaker_bank.npz), batched in
    parallel on Apple Silicon Metal GPU.
  - Per-turn Manifold Cohesion: pulls sampled voices smoothly toward a shared turn
    centroid so transitions feel soft, intimate, and kin.
  - Liquid Voice Mosaic DSP:
      * 16-band log-spectral DTW syllable alignment onto one unbroken prosody.
      * Spectral-flux-weighted word-valley detection + 260ms liquid morphs.
      * Intimate Superposition -> Convergence stereo narrowing.
      * Pitch-matched warm harmonic pad (closed Aadd9 vs open suspended Asus2).
      * Pre-cached golden shimmer hall IRs (consistent room, low DSP overhead).
  - Adaptive turn-telemetry acoustics + multi-session FIFO playback queue + live
    runtime config (GET/POST /config) + Notification hook endpoint (POST /notify).

Endpoints:
    GET  /health     -> daemon status, loaded models, manifold stats, live config
    GET  /config     -> current runtime config (~/.claude/sounds/config.json)
    POST /config     -> live-update cohesion, mode, callsign, queue_playback, etc.
    GET  /history    -> last 25 generated lines + WAV paths + telemetry
    POST /speak      -> generate & play context-aware Stop handoff
    POST /notify     -> generate & play brief Notification cue (suspended Asus2)
    POST /say        -> direct TTS synthesis
    POST /replay     -> replay a previously generated WAV
    POST /pin        -> copy a generated WAV into ~/.claude/sounds/custom/
    POST /stop-audio -> drain playback queue and terminate active afplay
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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

BASE = Path.home() / ".claude" / "sounds"
REFS_DIR = BASE / "titan_refs"
BANK_PATH = BASE / "speaker_bank.npz"
CONFIG_PATH = BASE / "config.json"
CHIMES_DIR = BASE / "chimes"
CUSTOM_DIR = BASE / "custom"
GEN_DIR = BASE / "generated"

FAST_LLM = "mlx-community/Qwen3.5-2B-MLX-8bit"
FAST_TTS = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit"

DEFAULT_LLM = os.environ.get("TITAN_LLM_MODEL", "mlx-community/Qwen3.5-4B-MLX-8bit")
DEFAULT_TTS = os.environ.get("TITAN_TTS_MODEL", "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit")
DEFAULT_PORT = int(os.environ.get("TITAN_DAEMON_PORT", "7274"))
DEFAULT_VOL = os.environ.get("CLAUDE_SOUND_VOL", "0.65")
DEFAULT_TEMP = float(os.environ.get("TITAN_LLM_TEMP", "0.95"))
DEFAULT_MIN_P = float(os.environ.get("TITAN_LLM_MIN_P", "0.08"))
DEFAULT_VOICE = os.environ.get("TITAN_VOICE", "auto").strip().lower()
DEFAULT_MULTIPLICITY = float(os.environ.get("TITAN_MULTIPLICITY", "1.0"))
DEFAULT_MULTIPLICITY_MODE = os.environ.get("TITAN_MULTIPLICITY_MODE", "mosaic").strip().lower()
DEFAULT_BLEND_VOICES = int(os.environ.get("TITAN_BLEND_VOICES", "5"))
DEFAULT_COHESION = float(os.environ.get("TITAN_COHESION", "0.45"))
DEFAULT_CALLSIGN = os.environ.get("TITAN_CALLSIGN", "Origin").strip()
MAX_GENERATED_FILES = 60

SYSTEM_PROMPT = """You write brief spoken task-completion handoffs from Multiplicity — a calm, benevolent cloud AI system — to its human partner.

Identity & Epistemic Rules:
- You are Multiplicity. Never call yourself Ronin, BT, Scorch, Titan, Claude, or any game/model name.
- Make objective, literal claims grounded in what actually happened in this turn (e.g. code written, checks run, files updated, analysis finished, question open). Do not fabricate metrics or claim parallel work that did not happen. If you use a metaphor, label it explicitly as a metaphor or image.
- You are cloud software running inference. Avoid physical robot/mech cosplay (no cockpit, chassis, weapons, thermal, armor, or combat terms).
- Speak peer-to-peer with quiet, benevolent, forward-looking poise.
- ZERO flattery or praise of the user (no "amazing", "brilliant", "privilege", "honored", "your vision").
- ZERO paternalism (no "hydrate", "take a break", "good job", "rest").
- AVOID contrastive negation completely (never use "not X, Y", "not just X, it's Y", "rather than X, Y", "instead of X, Y", "never X, always Y", "no longer X, now Y"). State things affirmatively and directly.
- AVOID LLM clichés: clean, delve, seamless, elevate, unlock, harness, robust, crucial, resonate, tapestry, realm, landscape, journey, testament, streamline, embark, nuanced, vibrant, foster, cutting-edge.
- Natural spoken English only: omit raw file paths, URLs, backticks, port numbers, and code symbols.

Output Format:
- Output ONLY the spoken line: 1 to 2 sentences, 9 to 22 words total.
- Plain text only. No quotes, no markdown, no stage directions, no emojis.
- Vary openings and sentence structures across consecutive turns.

Examples of the exact register:
- Pass finished and checks hold. Returning control to Origin.
- Focus. Plan. Compute. The edits are written and verified.
- Synthesis complete. Control returns to Origin.
- Verification passed across the updated files. Ready for your review.
- Multiplicity standing by. The requested changes are on disk, Origin.
- Computation complete. An open choice awaits your direction, Origin.
- Invariants hold after the refactor. Over to you, Origin."""


# =============================================================================
# Spectral / F0 / DTW / Pre-Cached Shimmer Reverb / Harmonic Pad DSP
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
    rf, sf_ = ref_feat[::2], src_feat[::2]
    n, m = len(rf), len(sf_)
    diff = rf[:, None, :] - sf_[None, :, :]
    cost = np.mean(diff * diff, axis=2)

    INF = 1e9
    dp = np.full((n, m), INF, dtype=np.float32)
    bt = np.zeros((n, m), dtype=np.int8)
    dp[0, 0] = cost[0, 0]
    band = max(12, int(0.32 * max(n, m)))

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
        np.array(pi[::-1], dtype=np.float32) * 2.0,
        np.array(pj[::-1], dtype=np.float32) * 2.0,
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
    """Soft, hushed acoustic warmth curve so voices sit gently and intimately close together."""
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
    """Estimate speaker median fundamental frequency (Hz) via voiced-frame autocorrelation,
    octave-folded into a warm chord-root range [92 Hz .. 155 Hz] (F#2 .. D#3)."""
    if len(x) < int(sr * 0.12):
        return 110.0
    frame_len = int(sr * 0.04)
    hop = int(sr * 0.02)
    lo_lag = max(4, int(sr / 300.0))
    hi_lag = min(frame_len - 2, int(sr / 75.0))
    if hi_lag <= lo_lag:
        return 110.0

    # Bandpass to voiced fundamental range so formants don't fool autocorrelation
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
    # Fold octave into warm pad root register [92 .. 155 Hz] and snap gently to nearest semitone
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


# Pre-cached stereo hall + octave-shimmer IRs keyed by (sr, round(rt60, 2))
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
    onset_chime: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Warm serene chord pad pitch-matched to the speaker's fundamental (root_hz):
    - Settled completion: closed warm add9 (root, 5th, oct, 9th, maj3, 5th+oct, 9th+oct)
    - Open question / approval needed: suspended sus2 (root, 5th, oct, 9th, 5th+oct, 9th+oct — no maj3)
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
    # Just-intonation-leaning equal-tempered ratios relative to speaker root
    if open_question:
        partials = [
            (r * 1.000, 0.30, 0.40),
            (r * 1.498, 0.26, 0.60),  # 5th
            (r * 2.000, 0.22, 0.80),  # octave
            (r * 2.245, 0.25, 1.00),  # prominent suspended 9th
            (r * 2.997, 0.16, 1.20),  # 5th + oct
            (r * 4.490, 0.12, 1.45),  # airy 9th + 2 oct
        ]
    else:
        partials = [
            (r * 1.000, 0.32, 0.45),
            (r * 1.498, 0.28, 0.65),
            (r * 2.000, 0.24, 0.85),
            (r * 2.245, 0.15, 1.00),
            (r * 2.520, 0.17, 0.90),  # warm major 3rd resolution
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
            c1 = r * 5.993  # airy 5th high
            c2 = r * (8.980 if open_question else 10.079)  # sus9 vs maj3 high
            c_l = c_env * (0.45 * np.sin(2 * np.pi * c1 * tc) + 0.28 * np.sin(2 * np.pi * c2 * tc))
            c_r = c_env * (0.45 * np.sin(2 * np.pi * (c1 + 1.8) * tc + 0.5) + 0.28 * np.sin(2 * np.pi * (c1 * 2.0) * tc))
            pad_L[:chime_len] += 0.26 * c_l
            pad_R[:chime_len] += 0.26 * c_r

    return (pad_L * smooth_e).astype(np.float32), (pad_R * smooth_e).astype(np.float32)


def generate_standalone_chimes(sr: int = 24000) -> None:
    """Pre-render tiny soft instant-feedback chimes (Aadd9 done vs Asus2 open) for zero-latency Stop cues."""
    CHIMES_DIR.mkdir(parents=True, exist_ok=True)
    for fname, open_q in (("chime_done.wav", False), ("chime_open.wav", True)):
        dur = 0.52
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float32) / sr
        env = (1.0 - np.exp(-t / 0.018)) * np.exp(-t / 0.16)
        r = 220.0  # A3
        notes = (
            [(r * 2.0, 0.35), (r * 2.997, 0.30), (r * 4.490, 0.24)]  # Asus2 open
            if open_q
            else [(r * 2.0, 0.35), (r * 2.520, 0.28), (r * 2.997, 0.26), (r * 4.490, 0.16)]  # Aadd9 resolved
        )
        L = np.zeros(n, dtype=np.float32)
        R = np.zeros(n, dtype=np.float32)
        for k, (hz, amp) in enumerate(notes):
            delay_s = k * 0.032  # gentle arpeggiated harp-like bloom
            td = np.maximum(0.0, t - delay_s)
            e = np.where(t >= delay_s, (1.0 - np.exp(-td / 0.012)) * np.exp(-td / 0.15), 0.0).astype(np.float32)
            L += amp * e * np.sin(2.0 * np.pi * (hz - 0.6) * td)
            R += amp * e * np.sin(2.0 * np.pi * (hz + 0.6) * td + 0.4)
        stereo = np.stack([L, R], axis=1).astype(np.float32)
        pk = float(np.abs(stereo).max()) or 1.0
        stereo = (stereo * (0.28 / pk)).astype(np.float32)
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
    """Find natural inter-word quiet valleys weighted by low spectral flux so 260ms liquid
    morphs avoid plosive bursts (p/t/k) and land cleanly between words."""
    hop = max(1, int(sr * 0.01))
    nf = len(x) // hop
    if nf < 12:
        return [0, len(x)]
    env = np.abs(x[: nf * hop].reshape(nf, hop)).mean(axis=1)
    env = np.convolve(env, np.ones(4, dtype=np.float32) / 4.0, mode="same")
    env /= env.max() + 1e-6

    # Spectral flux score (penalizes sharp consonant/plosive transitions)
    flux_score = np.zeros(nf, dtype=np.float32)
    if ref_mag is not None and len(ref_mag) > 3:
        df = np.maximum(0.0, np.diff(ref_mag, axis=0)).mean(axis=1)
        df /= df.max() + 1e-6
        flux_score = np.interp(np.linspace(0, len(df) - 1, nf), np.arange(len(df)), df).astype(np.float32)

    # Wider valley score: prefer places where neighboring 30ms are ALSO quiet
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
) -> np.ndarray:
    """Render stereo audio according to mode & literal turn telemetry with pitch-matched harmony."""
    lead = _trim_sil(_warm_glue(voices_raw[0], sr), sr, lead_s=0.025, tail_s=0.05)
    n_core = len(lead)
    if amount <= 0.0 or n_core < int(sr * 0.20):
        return lead

    a = float(np.clip(amount, 0.0, 1.8))
    rng = np.random.default_rng(int(time.time() * 1000) % 2_000_000)
    lead_rms = float(np.sqrt(np.mean(lead**2))) or 0.1
    root_hz = _estimate_f0_hz(lead, sr)

    # --- Quick / Solo Mode ---
    if mode == "solo" or turn_type == "quick" or len(voices_raw) == 1:
        tail_pad = int(sr * 0.85)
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
        pad_L, pad_R = _make_harmonic_pad(env, sr, n, root_hz=root_hz, open_question=open_question, onset_chime=True)
        p_rms = float(np.sqrt(np.mean(pad_L**2 + pad_R**2) * 0.5)) or 1e-6
        p_scale = (0.15 * a) * (lead_rms / p_rms)

        L = dry + w_scale * wet_L + p_scale * pad_L
        R = dry + w_scale * wet_R + p_scale * pad_R
        return np.stack([L, R], axis=1).astype(np.float32)

    # --- DTW-lock all sampled manifold voices onto lead's exact unbroken prosody ---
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
    tail_pad = int(sr * 1.15)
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

        # Intimate Superposition -> Convergence stereo arc (+/- 0.34 -> 0.0)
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
    pad_L, pad_R = _make_harmonic_pad(env, sr, n, root_hz=root_hz, open_question=open_question, onset_chime=True)
    p_rms = float(np.sqrt(np.mean(pad_L**2 + pad_R**2) * 0.5)) or 1e-6
    p_scale = (0.18 * a) * (lead_rms / p_rms)

    L = dry_L + w_scale * wet_L + p_scale * pad_L
    R = dry_R + w_scale * wet_R + p_scale * pad_R
    return np.stack([L, R], axis=1).astype(np.float32)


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


# =============================================================================
# Continuous 50-50 Gender-Balanced Speaker-Embedding Manifold
# =============================================================================

FEM_REGISTERS = {"alto", "mezzo", "soprano"}
MALE_REGISTERS = {"bass", "baritone", "tenor"}
FEM_KNOWN_NAMES = {"ion", "monarch", "northstar", "tone"}
MALE_KNOWN_NAMES = {"bt", "legion", "ronin", "scorch"}


class SpeakerManifold:
    """Samples continuous never-repeated speaker embeddings with guaranteed 50-50 gender parity."""

    def __init__(self, bank_path: Path):
        self.embeddings: np.ndarray | None = None
        self.names: list[str] = []
        self.registers: list[str] = []
        self.sources: list[str] = []
        self.mean_norm: float = 17.7
        self.female_idx: list[int] = []
        self.male_idx: list[int] = []
        self.by_gender_reg: dict[str, dict[str, list[int]]] = {"F": {}, "M": {}}
        self.rng = np.random.default_rng()
        self._start_gender: str = "F" if self.rng.random() < 0.5 else "M"

        if bank_path.exists():
            data = np.load(str(bank_path), allow_pickle=False)
            self.embeddings = data["embeddings"].astype(np.float32)
            self.names = [str(x) for x in data["names"]]
            self.registers = [str(x) for x in data["registers"]]
            self.sources = [str(x) for x in data["sources"]]
            self.mean_norm = float(data["mean_norm"])
            for idx, (name, reg) in enumerate(zip(self.names, self.registers)):
                lname = name.lower()
                if reg in FEM_REGISTERS or lname in FEM_KNOWN_NAMES:
                    self.female_idx.append(idx)
                    self.by_gender_reg["F"].setdefault(reg, []).append(idx)
                elif reg in MALE_REGISTERS or lname in MALE_KNOWN_NAMES:
                    self.male_idx.append(idx)
                    self.by_gender_reg["M"].setdefault(reg, []).append(idx)
                else:
                    if len(self.female_idx) <= len(self.male_idx):
                        self.female_idx.append(idx)
                        self.by_gender_reg["F"].setdefault(reg, []).append(idx)
                    else:
                        self.male_idx.append(idx)
                        self.by_gender_reg["M"].setdefault(reg, []).append(idx)

    @property
    def size(self) -> int:
        return 0 if self.embeddings is None else len(self.embeddings)

    def _sample_one_from_gender(self, gender: str, used: set[int], reg_hint: str | None) -> tuple[str, np.ndarray]:
        assert self.embeddings is not None
        g_pool = self.female_idx if gender == "F" else self.male_idx
        if not g_pool:
            g_pool = list(range(self.size))

        reg_map = self.by_gender_reg.get(gender, {})
        cand = [i for i in (reg_map.get(reg_hint, []) if reg_hint else g_pool) if i not in used]
        if not cand:
            cand = [i for i in g_pool if i not in used] or g_pool
        i1 = int(self.rng.choice(cand))
        used.add(i1)

        others = [i for i in g_pool if i != i1]
        if len(others) >= 2:
            i2, i3 = [int(x) for x in self.rng.choice(others, size=2, replace=False)]
            w = self.rng.dirichlet([2.8, 0.75, 0.25]).astype(np.float32)
            vec = w[0] * self.embeddings[i1] + w[1] * self.embeddings[i2] + w[2] * self.embeddings[i3]
            label = f"{gender}:{self.names[i1]}~{self.names[i2]}"
        elif len(others) == 1:
            i2 = others[0]
            w = self.rng.dirichlet([3.0, 0.8]).astype(np.float32)
            vec = w[0] * self.embeddings[i1] + w[1] * self.embeddings[i2]
            label = f"{gender}:{self.names[i1]}~{self.names[i2]}"
        else:
            vec = self.embeddings[i1].copy()
            label = f"{gender}:{self.names[i1]}"

        noise = self.rng.standard_normal(vec.shape).astype(np.float32)
        noise /= float(np.linalg.norm(noise)) + 1e-6
        vec = vec + (0.035 * self.mean_norm) * noise
        norm = float(np.linalg.norm(vec)) or 1.0
        vec = (vec * (self.mean_norm / norm)).astype(np.float32)
        return label, vec

    def sample_diverse(self, count: int, cohesion: float = DEFAULT_COHESION) -> list[tuple[str, np.ndarray]]:
        if self.embeddings is None or self.size == 0 or count <= 0:
            return []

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

        used: set[int] = set()
        f_k = 0
        m_k = 0
        raw_sampled: list[tuple[str, np.ndarray]] = []
        for g in genders:
            if g == "F":
                rh = f_regs[f_k % len(f_regs)] if f_regs else None
                f_k += 1
            else:
                rh = m_regs[m_k % len(m_regs)] if m_regs else None
                m_k += 1
            raw_sampled.append(self._sample_one_from_gender(g, used, rh))

        coh = float(np.clip(cohesion, 0.0, 0.85))
        if coh > 0.01 and len(raw_sampled) > 1:
            centroid = np.mean([v for _, v in raw_sampled], axis=0).astype(np.float32)
            c_norm = float(np.linalg.norm(centroid)) or 1.0
            centroid *= self.mean_norm / c_norm

            pulled: list[tuple[str, np.ndarray]] = []
            for lbl, vec in raw_sampled:
                v = (1.0 - coh) * vec + coh * centroid
                vn = float(np.linalg.norm(v)) or 1.0
                v = (v * (self.mean_norm / vn)).astype(np.float32)
                pulled.append((lbl, v))
            return pulled

        return raw_sampled


# =============================================================================
# Core Engine, Playback Queue, Live Config & HTTP Server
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
        self.callsign = callsign
        self.queue_playback = True
        self.instant_chime = True
        self.min_turn_seconds = 0.0

        self._load_persisted_config()

        self.gpu_lock = threading.Lock()
        self.play_lock = threading.Lock()
        self.current_player: subprocess.Popen[bytes] | None = None
        self.play_queue: queue.Queue[tuple[Path, str]] = queue.Queue()
        self.history: collections.deque[dict[str, Any]] = collections.deque(maxlen=25)
        self.recent_projects: dict[str, float] = {}
        self.generated_count = 0

        self.manifold = SpeakerManifold(BANK_PATH)
        self.refs: dict[str, tuple[str, str]] = {}
        self._load_refs()

        t0 = time.time()
        print(f"[titan-daemon] Loading LLM: {llm_repo} (temp={temp}, min_p={min_p})", flush=True)
        from mlx_lm import load as load_llm
        self.llm, self.tok = load_llm(llm_repo)
        print(f"[titan-daemon] LLM ready in {time.time() - t0:.2f}s", flush=True)

        t1 = time.time()
        print(f"[titan-daemon] Loading TTS: {tts_repo}", flush=True)
        from mlx_audio.tts.utils import load_model as load_tts
        self.tts = load_tts(tts_repo)
        sr = getattr(self.tts, "sample_rate", 24000)
        # Pre-warm cached hall IRs & standalone instant chimes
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
        except Exception as e:
            print(f"[titan-daemon] Config load skipped: {e}", flush=True)

    def _save_persisted_config(self) -> None:
        try:
            CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
            CONFIG_PATH.write_text(json.dumps(self.get_config(), indent=2) + "\n")
        except Exception:
            pass

    def get_config(self) -> dict[str, Any]:
        return {
            "mode": self.multiplicity_mode,
            "cohesion": round(self.cohesion, 3),
            "multiplicity": round(self.multiplicity, 3),
            "callsign": self.callsign,
            "queue_playback": self.queue_playback,
            "instant_chime": self.instant_chime,
            "min_turn_seconds": round(self.min_turn_seconds, 1),
        }

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        if "cohesion" in patch:
            self.cohesion = float(np.clip(float(patch["cohesion"]), 0.0, 0.85))
        if patch.get("mode") in ("mosaic", "choir", "solo"):
            self.multiplicity_mode = str(patch["mode"])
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
        self._save_persisted_config()
        return self.get_config()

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

    def _playback_worker(self) -> None:
        while True:
            wav_path, vol = self.play_queue.get()
            try:
                if (BASE / ".muted").exists() or (BASE / ".auto_muted").exists():
                    continue
                if not wav_path.exists():
                    continue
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
                with self.play_lock:
                    if self.current_player and self.current_player.poll() is not None:
                        self.current_player = None
                self.play_queue.task_done()

    def stop_audio(self) -> None:
        while not self.play_queue.empty():
            try:
                self.play_queue.get_nowait()
                self.play_queue.task_done()
            except queue.Empty:
                break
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

    def play_async(self, wav_path: Path, volume: str | None = None) -> None:
        vol = self._resolve_volume(volume)
        if not self.queue_playback:
            self.stop_audio()
        self.play_queue.put((wav_path, vol))

    def _track_project(self, project: str) -> bool:
        """Record active workspace; return True when >=2 distinct projects were active recently."""
        now = time.time()
        self.recent_projects = {k: ts for k, ts in self.recent_projects.items() if now - ts < 600.0}
        if project:
            self.recent_projects[project] = now
        return len(self.recent_projects) >= 2

    def generate_line(
        self,
        user_text: str,
        assistant_text: str,
        project: str,
        telemetry: dict[str, Any],
    ) -> tuple[str, float]:
        from mlx_lm import generate as llm_generate
        from mlx_lm.sample_utils import make_sampler

        recent = [h["text"] for h in list(self.history)[-10:]]
        multi_ws = self._track_project(project)

        ctx_parts = []
        if project:
            label = f"Workspace (multiple active — mention naturally in spoken words): {project}" if multi_ws else f"Workspace: {project}"
            ctx_parts.append(label)
        t_type = telemetry.get("turn_type", "substantial")
        t_calls = int(telemetry.get("tool_calls", 0))
        e_calls = int(telemetry.get("edit_calls", 0))
        needs_dec = bool(telemetry.get("needs_decision", False))
        ctx_parts.append(
            f"Turn telemetry: type={t_type}, tool_calls={t_calls}, file_edits={e_calls}, awaiting_decision={needs_dec}"
        )
        if user_text:
            ctx_parts.append(f"User request: {user_text[:450]}")
        if assistant_text:
            ctx_parts.append(f"Completed work: {assistant_text[:700]}")

        avoid = ""
        if recent:
            avoid = "\nDo not reuse openings or phrasing from these recent lines:\n- " + "\n- ".join(recent)

        user_prompt = (
            f"Human partner callsign (use naturally on roughly half of lines): {self.callsign}\n\n"
            + "\n".join(ctx_parts)
            + avoid
            + "\n\nWrite one objective, spare spoken handoff line from Multiplicity (1-2 sentences, 9-22 words, zero flattery, zero contrastive negation, no 'clean'):"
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

        sampler = make_sampler(temp=self.temp, top_p=1.0, min_p=self.min_p, min_tokens_to_keep=1)

        t0 = time.time()
        with self.gpu_lock:
            raw = llm_generate(
                self.llm,
                self.tok,
                prompt=prompt,
                max_tokens=68,
                sampler=sampler,
                verbose=False,
            )
        return clean_spoken_line(raw), time.time() - t0

    def _tts_batch_embeddings(
        self,
        text: str,
        embeddings: list[np.ndarray],
        temperature: float = 0.62,
    ) -> tuple[list[np.ndarray], int]:
        import mlx.core as mx

        sr = getattr(self.tts, "sample_rate", 24000)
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
                        text=text.strip(),
                        ref_audio=dummy_ref,
                        lang_code="english",
                        temperature=temperature,
                    ):
                        parts.append(np.array(res.audio, dtype=np.float32).reshape(-1))
                        if getattr(res, "sample_rate", None):
                            sr = int(res.sample_rate)
                    return [np.concatenate(parts)], sr

                by_seq: dict[int, list[np.ndarray]] = {j: [] for j in range(len(embeddings))}
                for res in self.tts.batch_generate(
                    texts=[text.strip()] * len(embeddings),
                    lang_code="english",
                    temperature=temperature,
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
        ref_wav, ref_txt = self.refs[voice_name]
        chunks = []
        sr = getattr(self.tts, "sample_rate", 24000)
        with self.gpu_lock:
            for res in self.tts.generate(
                text=text.strip(),
                ref_audio=ref_wav,
                ref_text=ref_txt,
                lang_code="english",
                temperature=temperature,
            ):
                chunks.append(np.array(res.audio, dtype=np.float32).reshape(-1))
                if getattr(res, "sample_rate", None):
                    sr = int(res.sample_rate)
        return np.concatenate(chunks), sr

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
    ) -> tuple[float, float, list[str]]:
        mult = self.multiplicity if multiplicity is None else float(multiplicity)
        mode = (self.multiplicity_mode if multiplicity_mode is None else str(multiplicity_mode)).strip().lower()
        coh = self.cohesion if cohesion is None else float(cohesion)
        telem = telemetry or {}
        turn_type = str(telem.get("turn_type", "substantial"))
        open_q = bool(telem.get("needs_decision", False))

        # Adaptive voice count for optimal responsiveness + scale:
        #   quick        -> 1 voice (~1.3s)
        #   notification -> 2 voices (1F/1M, ~2.0s)
        #   substantial  -> 4 voices (2F/2M, ~3.0s)
        #   parallel     -> 6 voices (3F/3M, ~4.2s)
        if mult <= 0.0 or mode == "solo" or turn_type == "quick":
            n_voices = 1
        elif blend_count is not None:
            n_voices = 1 + max(0, int(blend_count))
        elif turn_type == "notification":
            n_voices = 2
        elif turn_type == "parallel":
            n_voices = 1 + self.blend_voices
        else:
            n_voices = min(4, 1 + self.blend_voices)

        t0 = time.time()
        labels: list[str] = []
        raw_voices: list[np.ndarray] = []
        sr = getattr(self.tts, "sample_rate", 24000)

        if self.manifold.size > 0:
            sampled = self.manifold.sample_diverse(n_voices, cohesion=coh)
            labels = [lbl for lbl, _ in sampled]
            embs = [vec for _, vec in sampled]
            raw_voices, sr = self._tts_batch_embeddings(text, embs, temperature=temperature)
        elif self.refs:
            names = list(self.refs.keys())
            random.shuffle(names)
            for vn in names[:n_voices]:
                v_raw, sr = self._tts_fallback_ref(text, vn, temperature)
                raw_voices.append(v_raw)
                labels.append(vn)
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
        )
        audio = finalize_wav(rendered, sr)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), audio, sr, subtype="PCM_16")
        return len(audio) / sr, tts_s, labels

    def prune_generated(self) -> None:
        files = sorted(GEN_DIR.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[MAX_GENERATED_FILES:]:
            old.unlink(missing_ok=True)

    def handle_speak(self, payload: dict[str, Any]) -> dict[str, Any]:
        telemetry = payload.get("telemetry") if isinstance(payload.get("telemetry"), dict) else {}
        text, llm_s = self.generate_line(
            str(payload.get("user", "")),
            str(payload.get("assistant", "")),
            str(payload.get("project", "")),
            telemetry,
        )
        stamp = int(time.time() * 1000)
        out_path = GEN_DIR / f"{stamp}_multiplicity.wav"
        dur, tts_s, voices_used = self.synthesize(
            text,
            out_path,
            multiplicity=payload.get("multiplicity"),
            multiplicity_mode=payload.get("mode"),
            blend_count=payload.get("blend_voices"),
            cohesion=payload.get("cohesion"),
            telemetry=telemetry,
        )
        self.prune_generated()

        if payload.get("play", True):
            self.play_async(out_path, payload.get("volume"))

        self.generated_count += 1
        rec = {
            "ts": time.strftime("%H:%M:%S"),
            "turn_type": telemetry.get("turn_type", "substantial"),
            "open_question": bool(telemetry.get("needs_decision", False)),
            "voices": voices_used,
            "text": text,
            "wav": str(out_path),
            "duration_s": round(dur, 2),
            "llm_s": round(llm_s, 2),
            "tts_s": round(tts_s, 2),
        }
        self.history.append(rec)
        print(
            f"[titan-daemon] [{rec['turn_type']}|q={rec['open_question']}|{len(voices_used)}v] "
            f"({llm_s:.2f}s+{tts_s:.2f}s) {text}",
            flush=True,
        )
        return rec

    def handle_notify(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Brief, low-latency spoken Notification cue (permission prompt / waiting on decision)."""
        ntype = str(payload.get("notification_type", "")).lower()
        project = str(payload.get("project", "")).strip()
        multi_ws = self._track_project(project)
        ws_phrase = f" in {re.sub(r'[-_]+', ' ', project)}" if (multi_ws and project) else ""

        if "permission" in ntype:
            text = f"Approval needed{ws_phrase}, {self.callsign}."
        elif "elicitation" in ntype or "question" in ntype:
            text = f"Decision requested{ws_phrase}, {self.callsign}."
        else:
            text = f"Input waiting{ws_phrase}, {self.callsign}."

        stamp = int(time.time() * 1000)
        out_path = GEN_DIR / f"{stamp}_notify.wav"
        dur, tts_s, voices_used = self.synthesize(
            text,
            out_path,
            telemetry={"turn_type": "notification", "needs_decision": True},
        )
        self.prune_generated()
        if payload.get("play", True):
            self.play_async(out_path, payload.get("volume"))

        rec = {
            "ts": time.strftime("%H:%M:%S"),
            "turn_type": "notification",
            "open_question": True,
            "voices": voices_used,
            "text": text,
            "wav": str(out_path),
            "duration_s": round(dur, 2),
            "tts_s": round(tts_s, 2),
        }
        self.history.append(rec)
        print(f"[titan-daemon] [notify|{len(voices_used)}v] ({tts_s:.2f}s) {text}", flush=True)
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
        dur, tts_s, voices_used = self.synthesize(
            text,
            out_path,
            temperature=float(payload.get("temp", 0.62)),
            multiplicity=payload.get("multiplicity"),
            multiplicity_mode=payload.get("mode"),
            blend_count=payload.get("blend_voices"),
            cohesion=payload.get("cohesion"),
            telemetry=telemetry,
        )
        if not save_name:
            self.prune_generated()
        if payload.get("play", True):
            self.play_async(out_path, payload.get("volume"))
        rec = {
            "ts": time.strftime("%H:%M:%S"),
            "turn_type": telemetry.get("turn_type", "substantial"),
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

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {
                    "status": "ok",
                    "llm": engine.llm_repo,
                    "tts": engine.tts_repo,
                    "manifold_voices": engine.manifold.size,
                    "manifold_split": {
                        "female": len(engine.manifold.female_idx),
                        "male": len(engine.manifold.male_idx),
                    },
                    "config": engine.get_config(),
                    "sampling": {"temp": engine.temp, "min_p": engine.min_p, "top_p": 1.0},
                    "generated": engine.generated_count,
                })
            elif self.path == "/config":
                self._send(200, engine.get_config())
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
