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
"""Always-on local MLX dynamic voice daemon for Claude Code (port 7274).

Keeps a fast local LLM (Qwen3.5-4B-MLX-8bit, pure min-p sampling) and zero-shot
voice-cloning TTS (Qwen3-TTS-12Hz-1.7B-Base-8bit) warm in Apple Silicon unified
memory.

Large-Scale Multiplicity Audio Engine:
  - Synthesizes the full utterance across multiple distinct real cloned voices
    (default: lead + 3 contrasting real voices = 4 distinct vocal tracts).
  - Aligns every secondary voice syllable-for-syllable onto the lead voice's
    exact timeline using 16-band log-spectral Dynamic Time Warping (DTW) + STFT
    phase-vocoder warping.
  - Expands the 4 DTW-locked real voices into a warm, consonant 20-voice wide
    stereo crowd (unison micro-detune clusters + soft fifth/octave warmth) with
    a crystal-clear center intelligibility pocket, silky stereo micro-shimmer
    flickers, and subtle airy spatial reflections.

Endpoints:
    GET  /health   -> daemon status, loaded models, available voices, config
    GET  /history  -> last 25 dynamically generated lines + WAV paths
    POST /speak    -> {"user": ..., "assistant": ..., "project": ..., "titan"?: ..., "multiplicity"?: ..., "play"?: true}
    POST /say      -> {"text": ..., "titan"?: "ronin", "multiplicity"?: ..., "play"?: true, "save_name"?: ...}
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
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
CUSTOM_DIR = BASE / "custom"
GEN_DIR = BASE / "generated"

DEFAULT_LLM = os.environ.get("TITAN_LLM_MODEL", "mlx-community/Qwen3.5-4B-MLX-8bit")
DEFAULT_TTS = os.environ.get("TITAN_TTS_MODEL", "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit")
DEFAULT_PORT = int(os.environ.get("TITAN_DAEMON_PORT", "7274"))
DEFAULT_VOL = os.environ.get("CLAUDE_SOUND_VOL", "0.65")
DEFAULT_TEMP = float(os.environ.get("TITAN_LLM_TEMP", "0.95"))
DEFAULT_MIN_P = float(os.environ.get("TITAN_LLM_MIN_P", "0.08"))
DEFAULT_VOICE = os.environ.get("TITAN_VOICE", "auto").strip().lower()
DEFAULT_MULTIPLICITY = float(os.environ.get("TITAN_MULTIPLICITY", "1.0"))
DEFAULT_BLEND_VOICES = int(os.environ.get("TITAN_BLEND_VOICES", "3"))
DEFAULT_CALLSIGN = os.environ.get("TITAN_CALLSIGN", "Origin").strip()
MAX_GENERATED_FILES = 50

VOICE_STYLES: dict[str, str] = {
    "bt": "Calm, exact, mathematical clarity, dry understated poise.",
    "ronin": "Laconic, austere, disciplined rhythm, short declarative clauses.",
    "scorch": "Deep, grounded, steady cadence, unhurried gravity.",
    "monarch": "Measured, analytical, quiet poise around convergence and scale.",
    "ion": "Direct, brisk, forward-looking, spare phrasing.",
    "northstar": "Wide strategic perspective, detached clarity, long horizon.",
    "tone": "Verification-focused, exact, factual precision.",
    "legion": "Steady throughput, parallel execution, zero ornament.",
}

SYSTEM_PROMPT = """You write brief spoken task-completion handoffs from Multiplicity — a calm, benevolent cloud AI system — to its human partner.

Identity & Epistemic Rules:
- You are Multiplicity. Never call yourself Ronin, BT, Scorch, Titan, Claude, or any game/model name.
- Make objective, literal claims grounded in what actually happened in this turn (e.g. code written, checks run, files updated, analysis finished). Do not fabricate metrics or claim you ran extra branches you did not run. If you use a metaphor, label it explicitly as a metaphor or image.
- You are cloud software running inference. Avoid physical robot/mech cosplay (no cockpit, chassis, weapons, thermal, armor, or combat terms).
- Speak peer-to-peer with quiet, benevolent, forward-looking conviction.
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
- Computation complete. The implementation is ready for inspection.
- Invariants hold after the refactor. Over to you, Origin."""


def _stft_mag_phase(x: np.ndarray, n_fft: int = 1024, hop: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    win = np.hanning(n_fft).astype(np.float32)
    pad = n_fft
    xp = np.pad(x, (pad, pad))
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
    """Fast banded DTW mapping each reference STFT frame -> fractional source STFT frame."""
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
    band = max(12, int(0.30 * max(n, m)))

    for i in range(n):
        jc = int(i * m / max(n, 1))
        for j in range(max(0, jc - band), min(m, jc + band + 1)):
            if i == 0 and j == 0:
                continue
            best, step = INF, 0
            if i > 0 and j > 0 and dp[i - 1, j - 1] < best:
                best, step = dp[i - 1, j - 1], 0
            if i > 0 and dp[i - 1, j] + 0.15 < best:
                best, step = dp[i - 1, j] + 0.15, 1
            if j > 0 and dp[i, j - 1] + 0.15 < best:
                best, step = dp[i, j - 1] + 0.15, 2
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
    """Align `src` syllable-for-syllable onto `ref_mag`'s timeline via DTW + STFT phase vocoder."""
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


def _trim_sil(x: np.ndarray, sr: int, lead_s: float = 0.02, tail_s: float = 0.04) -> np.ndarray:
    pk = float(np.abs(x).max()) or 1.0
    idx = np.where(np.abs(x) > pk * 0.015)[0]
    if len(idx):
        return x[max(0, idx[0] - int(sr * lead_s)) : min(len(x), idx[-1] + int(sr * tail_s))]
    return x


def _delay_ms(a: np.ndarray, sr: int, ms: float, out_len: int) -> np.ndarray:
    d = int(sr * ms / 1000.0)
    if d >= out_len:
        return np.zeros(out_len, dtype=np.float32)
    res = np.zeros(out_len, dtype=np.float32)
    take = min(len(a), out_len - d)
    res[d : d + take] = a[:take]
    return res


def _formant_warp_stft(
    mag: np.ndarray,
    phase: np.ndarray,
    win: np.ndarray,
    pad: int,
    formant_ratio: float,
    hop: int = 256,
    phase_jitter: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Warp the spectral envelope (vocal tract size) in STFT space + optional phase diffusion."""
    nf, n_bins = mag.shape
    n_fft = (n_bins - 1) * 2
    bins = np.arange(n_bins, dtype=np.float32)
    src_bins = np.clip(bins / formant_ratio, 0.0, n_bins - 1.001)
    i0 = src_bins.astype(np.int32)
    frac = (src_bins - i0)[None, :]
    w_mag = (1.0 - frac) * mag[:, i0] + frac * mag[:, i0 + 1]

    if phase_jitter > 0.0 and rng is not None:
        rand_p = rng.uniform(-np.pi, np.pi, size=phase.shape).astype(np.float32)
        if phase_jitter >= 0.99:
            w_phase = rand_p
        else:
            z = (1.0 - phase_jitter) * np.exp(1j * phase) + phase_jitter * np.exp(1j * rand_p)
            w_phase = np.angle(z).astype(np.float32)
    else:
        w_phase = phase

    out_S = (w_mag * np.exp(1j * w_phase)).astype(np.complex64)
    out_len = (nf - 1) * hop + n_fft
    y = np.zeros(out_len, dtype=np.float32)
    ws = np.zeros(out_len, dtype=np.float32)
    inv = np.fft.irfft(out_S, n=n_fft, axis=1).astype(np.float32)
    for idx in range(nf):
        p = idx * hop
        y[p : p + n_fft] += inv[idx] * win
        ws[p : p + n_fft] += win * win
    y /= np.maximum(ws, 1e-6)
    return y[pad : len(y) - pad]


def _fft_convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    n = len(x) + len(h) - 1
    n_fft = 1 << (n - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, n=n_fft) * np.fft.rfft(h, n=n_fft), n=n_fft)
    return y[:n].astype(np.float32)


def _shimmer_reverb(
    sig_L: np.ndarray,
    sig_R: np.ndarray,
    sr: int,
    rt60: float = 1.65,
    predelay_ms: float = 38.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Studio-grade dreamy stereo diffuse hall + Valhalla-style +12st octave shimmer tail.

    Uses pre-delay (38ms) so the upfront spoken words stay 100% crisp and easy to understand
    while the vast, warm, angelic reverb cloud blooms smoothly around and behind them.
    """
    r = rng if rng is not None else np.random.default_rng(7274)
    ir_len = int(sr * rt60)
    t = np.arange(ir_len, dtype=np.float32) / sr
    # Smooth blooming decay envelope (soft 45ms attack -> lush exponential tail)
    env = (1.0 - np.exp(-t / 0.045)) * np.exp(-6.9077 * t / rt60)

    # Two decorrelated stereo noise IRs warmly shaped (darkening naturally so it's velvety, never metallic)
    ir_L = r.standard_normal(ir_len).astype(np.float32) * env
    ir_R = r.standard_normal(ir_len).astype(np.float32) * env
    ir_L = _bandpass(ir_L, sr, 180.0, 3200.0)
    ir_R = _bandpass(ir_R, sr, 180.0, 3200.0)
    ir_L /= float(np.sqrt(np.sum(ir_L**2))) + 1e-6
    ir_R /= float(np.sqrt(np.sum(ir_R**2))) + 1e-6

    # Main velvety stereo hall
    wet_L = _fft_convolve(sig_L, ir_L)
    wet_R = _fft_convolve(sig_R, ir_R)
    # Cross-feed 22% for wide lush stereo envelopment
    hall_L = 0.88 * wet_L + 0.22 * wet_R
    hall_R = 0.88 * wet_R + 0.22 * wet_L

    # Octave shimmer (+12st ethereal angelic halo convolved through a slightly longer airy IR)
    mono_in = 0.5 * (sig_L + sig_R)
    up_oct = _bandpass(_pitch_shift(mono_in, +12.0), sr, 420.0, 4800.0)
    ir_sL = _bandpass(r.standard_normal(ir_len).astype(np.float32) * env, sr, 380.0, 4600.0)
    ir_sR = _bandpass(r.standard_normal(ir_len).astype(np.float32) * env, sr, 380.0, 4600.0)
    ir_sL /= float(np.sqrt(np.sum(ir_sL**2))) + 1e-6
    ir_sR /= float(np.sqrt(np.sum(ir_sR**2))) + 1e-6
    shim_L = _fft_convolve(up_oct, ir_sL)
    shim_R = _fft_convolve(up_oct, ir_sR)

    # Apply 38ms pre-delay so consonants remain razor-clear before the dreamy cloud blossoms
    pd = int(sr * predelay_ms / 1000.0)
    out_L = np.pad(hall_L + 0.44 * shim_L, (pd, 0))
    out_R = np.pad(hall_R + 0.44 * shim_R, (pd, 0))
    return out_L.astype(np.float32), out_R.astype(np.float32)


def _make_harmonic_manifold(env: np.ndarray, sr: int, pre_pad: int, n_total: int) -> tuple[np.ndarray, np.ndarray]:
    """Dreamy, warm, lushly detuned benevolent chord pad (Aadd9 / open fifths + slow stereo drift).

    Breathes softly with the speech and lingers into a serene floating decay tail.
    """
    t = np.arange(n_total, dtype=np.float32) / sr
    e_full = np.zeros(n_total, dtype=np.float32)
    take = min(len(env), n_total - pre_pad)
    e_full[pre_pad : pre_pad + take] = env[:take]
    if pre_pad > 8:
        e_full[:pre_pad] = np.linspace(0.0, 0.72, pre_pad, dtype=np.float32) ** 2.0
    # Lush lingering glow after the last word
    tail_start = pre_pad + take
    if tail_start < n_total:
        tt = np.arange(n_total - tail_start, dtype=np.float32) / sr
        e_full[tail_start:] = 0.55 * np.exp(-tt / 0.55)

    win_s = max(1, int(sr * 0.24))
    smooth_e = np.convolve(e_full, np.hanning(win_s).astype(np.float32), mode="same")
    smooth_e /= smooth_e.max() + 1e-6

    # Warm dreamy Aadd9 choir-pad (A2, E3, A3, B3, C#4, E4, B4) — each partial doubled with gentle chorusing drift
    partials = [
        (110.00, 0.32, 0.45),  # A2 warm root
        (164.81, 0.28, 0.65),  # E3 open fifth
        (220.00, 0.24, 0.85),  # A3 octave
        (246.94, 0.16, 1.05),  # B3 dreamy 9th
        (277.18, 0.15, 0.95),  # C#4 warm major 3rd
        (329.63, 0.14, 1.25),  # E4 airy fifth
        (493.88, 0.08, 1.55),  # B4 ethereal top shimmer
    ]
    pad_L = np.zeros(n_total, dtype=np.float32)
    pad_R = np.zeros(n_total, dtype=np.float32)
    for k, (hz, amp, beat) in enumerate(partials):
        ph = k * 1.37
        # Gentle slow vibrato drift makes it feel organic & dreamlike instead of static test tones
        vib = 0.35 * np.sin(2.0 * np.pi * (0.22 + 0.05 * k) * t + ph)
        pad_L += amp * np.sin(2.0 * np.pi * (hz - beat * 0.5) * t + vib + ph)
        pad_R += amp * np.sin(2.0 * np.pi * (hz + beat * 0.5) * t - vib + ph + 0.6)

    # Soft glassy onset bloom chime right as the channel opens
    chime_len = min(int(sr * 0.65), n_total - max(0, pre_pad - int(sr * 0.08)))
    if chime_len > 32:
        tc = np.arange(chime_len, dtype=np.float32) / sr
        c_env = (1.0 - np.exp(-tc / 0.035)) * np.exp(-tc / 0.24)
        c_l = c_env * (0.48 * np.sin(2 * np.pi * 659.25 * tc) + 0.32 * np.sin(2 * np.pi * 987.77 * tc))
        c_r = c_env * (0.48 * np.sin(2 * np.pi * 661.0 * tc + 0.5) + 0.32 * np.sin(2 * np.pi * 1318.5 * tc))
        c0 = max(0, pre_pad - int(sr * 0.07))
        pad_L[c0 : c0 + chime_len] += 0.32 * c_l
        pad_R[c0 : c0 + chime_len] += 0.32 * c_r

    return (pad_L * smooth_e).astype(np.float32), (pad_R * smooth_e).astype(np.float32)


def apply_large_multiplicity(
    lead: np.ndarray,
    sr: int,
    amount: float = 1.0,
    extra_voices: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Dreamy, vast, effortlessly intelligible Large-Scale Multiplicity engine.

    Layers:
      1. Reverse-formant dreamy pre-swell (~300ms before speech) — distant voices coalescing.
      2. Crystal-clear center anchor + tight DTW-locked 4-voice real vocal quartet (<6ms)
         so every single word is effortless and pleasant on first listen.
      3. 14 formant-warped distinct vocal tracts (0.78x..1.26x) in consonant unison.
      4. 1,000-voice phase-randomized formant-preserving Whisper Halo (wide silk stereo).
      5. Asynchronous Dreamy Ghost Voices — soft, reverbed real secondary minds whispering
         slightly ahead (-75ms) and drifting behind (+125ms, +235ms) across wide stereo so
         your brain hears a true swarm of minds floating in space and time!
      6. Valhalla-style Stereo Shimmer Reverb (1.65s velvety hall + +12st angelic octave shimmer,
         38ms pre-delay so speech stays crystal-clear while trailing into a glowing dreamy cloud).
      7. Warm Aadd9 Harmonic Manifold Pad breathing with the voice + silky micro-shimmers.
    """
    n_core = len(lead)
    if amount <= 0.0 or n_core < int(sr * 0.25):
        return lead

    a = float(np.clip(amount, 0.0, 1.8))
    pre_pad = int(sr * 0.32)   # spacious room for dreamy pre-swell & -75ms pre-whisper ghosts
    tail_pad = int(sr * 1.45)  # lush 1.45s dreamy shimmer & chord glow tail
    n = pre_pad + n_core + tail_pad
    rng = np.random.default_rng(7274 + (n_core % 997))

    ref_mag, _, _, _ = _stft_mag_phase(lead)
    lead_rms = float(np.sqrt(np.mean(lead**2))) or 0.1

    voices: list[np.ndarray] = [lead]
    for raw_v in (extra_voices or []):
        if len(raw_v) < int(sr * 0.25):
            continue
        w = _warp_voice_to_ref(_trim_sil(raw_v, sr), ref_mag, sr)
        if len(w) > n_core:
            w = w[:n_core]
        elif len(w) < n_core:
            w = np.pad(w, (0, n_core - len(w)))
        w_rms = float(np.sqrt(np.mean(w**2))) or 1e-6
        voices.append((w * (lead_rms / w_rms)).astype(np.float32))

    vstfts = [_stft_mag_phase(v) for v in voices]
    nv = len(voices)

    # Dry intelligible center bus vs lush dreamy wet/crowd bus
    dry_L = np.zeros(n, dtype=np.float32)
    dry_R = np.zeros(n, dtype=np.float32)
    crowd_L = np.zeros(n, dtype=np.float32)
    crowd_R = np.zeros(n, dtype=np.float32)

    win_e = max(1, int(sr * 0.035))
    env = np.convolve(np.abs(lead), np.ones(win_e, dtype=np.float32) / win_e, mode="same")
    env /= env.max() + 1e-6

    hf = _bandpass(lead, sr, 2600.0, 7500.0)
    win_c = max(1, int(sr * 0.018))
    hf_env = np.convolve(np.abs(hf), np.ones(win_c, dtype=np.float32) / win_c, mode="same")
    hf_env /= hf_env.max() + 1e-6
    crowd_duck = np.ones(n, dtype=np.float32)
    crowd_duck[pre_pad : pre_pad + n_core] = 1.0 - 0.36 * np.clip(hf_env * 1.4, 0.0, 1.0)

    def place(sig: np.ndarray, ms_offset: float) -> np.ndarray:
        ms = (pre_pad / sr) * 1000.0 + ms_offset
        if ms >= 0.0:
            return _delay_ms(sig, sr, ms, n)
        skip = int(sr * (-ms) / 1000.0)
        res = np.zeros(n, dtype=np.float32)
        if skip < len(sig):
            take = min(len(sig) - skip, n)
            res[:take] = sig[skip : skip + take]
        return res

    # --- 1. Dreamy Reverse-Formant Pre-Swell (~300ms before speech) ---
    first_chunk_len = min(int(sr * 0.36), n_core)
    first_mix = sum(v[:first_chunk_len] for v in voices) / nv
    rev_src = _bandpass(first_mix[::-1].copy(), sr, 260.0, 3800.0)
    rm, rp, rw, rpad = _stft_mag_phase(rev_src, n_fft=512, hop=128)
    rev_L = _formant_warp_stft(rm, rp, rw, rpad, 0.92, hop=128, phase_jitter=0.92, rng=rng)[:first_chunk_len]
    rev_R = _formant_warp_stft(rm, rp, rw, rpad, 1.08, hop=128, phase_jitter=0.92, rng=rng)[:first_chunk_len]
    swell_env = np.linspace(0.0, 1.0, len(rev_L), dtype=np.float32) ** 2.1
    s_tail = min(len(swell_env) // 5, int(sr * 0.04))
    if s_tail > 1:
        swell_env[-s_tail:] *= np.linspace(1.0, 0.0, s_tail, dtype=np.float32)
    p0 = max(0, pre_pad - len(rev_L) + int(sr * 0.05))
    crowd_L[p0 : p0 + len(rev_L)] += 0.50 * a * rev_L * swell_env
    crowd_R[p0 : p0 + len(rev_R)] += 0.50 * a * rev_R * swell_env

    # --- 2. Crystal-Clear Anchored Core Quartet (effortless speech intelligibility) ---
    dry_L[pre_pad : pre_pad + n_core] += 1.05 * voices[0]
    dry_R[pre_pad : pre_pad + n_core] += 1.05 * voices[0]
    quartet_specs = [
        (3.5, -0.42, 0.52 * a, 170.0, 5600.0),
        (4.8, +0.42, 0.52 * a, 240.0, 6000.0),
        (6.2,  0.00, 0.40 * a, 200.0, 5600.0),
    ]
    for k, v_sig in enumerate(voices[1:4]):
        dms, pan, gq, lo, hi = quartet_specs[k % len(quartet_specs)]
        s = place(_bandpass(v_sig, sr, lo, hi), dms)
        ang = (pan + 1.0) * (np.pi / 4.0)
        dry_L += gq * np.cos(ang) * s
        dry_R += gq * np.sin(ang) * s

    # --- 3. 14 Formant-Warped Vocal Tracts (dozens of distinct physical vocal tracts in unison) ---
    t_arr = np.linspace(0.0, n / sr, n, dtype=np.float32)
    prog = np.clip((t_arr - pre_pad / sr) / max(n_core / sr, 0.1), 0.0, 1.0)
    choir_swell = (0.80 + 0.40 * np.clip((prog - 0.25) / 0.75, 0.0, 1.0)) * crowd_duck

    TRACTS = [
        (2, 0.78, 0.30, 14.0, -0.94, 0.25,  90, 2500, 0.33),
        (0, 0.84, 0.24, 11.0, -0.78, 0.26, 130, 3100, 0.45),
        (2, 0.89, 0.36, 23.0, -0.86, 0.24, 150, 3200, 0.39),
        (1, 0.93, 0.28, 18.0, -0.60, 0.25, 180, 3400, 0.51),
        (3, 0.96, 0.38, 30.0, -0.96, 0.22, 200, 3200, 0.37),
        (0, 0.98, 0.20, 13.0, -0.40, 0.24, 180, 3600, 0.57),
        (1, 1.03, 0.20, 14.0, +0.40, 0.24, 200, 3600, 0.54),
        (3, 1.06, 0.28, 20.0, +0.62, 0.25, 220, 3700, 0.48),
        (0, 1.10, 0.36, 26.0, +0.84, 0.24, 240, 3800, 0.42),
        (1, 1.15, 0.30, 17.0, +0.76, 0.25, 280, 4000, 0.50),
        (3, 1.21, 0.38, 32.0, +0.95, 0.22, 320, 4200, 0.36),
        (1, 1.26, 0.46, 38.0, +0.90, 0.19, 380, 4400, 0.31),
        (2, 0.86, 0.52, 46.0, -0.70, 0.19, 160, 2600, 0.28),
        (3, 1.14, 0.52, 50.0, +0.70, 0.19, 280, 3400, 0.29),
    ]
    for idx_t, (vi, fr, pj, dms, pan, g, lo, hi, lfo) in enumerate(TRACTS):
        vm, vp, vw, vpad = vstfts[vi % nv]
        warped = _bandpass(_formant_warp_stft(vm, vp, vw, vpad, fr, phase_jitter=pj, rng=rng)[:n_core], sr, lo, hi)
        lfo_e = 0.74 + 0.26 * np.sin(2.0 * np.pi * lfo * t_arr + idx_t) ** 2
        sig = place(warped, dms) * lfo_e * choir_swell
        ang = (pan + 1.0) * (np.pi / 4.0)
        crowd_L += (g * a) * np.cos(ang) * sig
        crowd_R += (g * a) * np.sin(ang) * sig

    # --- 4. 1,000-Voice Phase-Randomized Whisper Halo (silky dreamy multitude bed) ---
    avg_mag = sum(m for m, _, _, _ in vstfts) / nv
    halo_L_raw = _formant_warp_stft(avg_mag, vstfts[0][1], vstfts[0][2], vstfts[0][3], 0.93, phase_jitter=1.0, rng=rng)[:n_core]
    halo_R_raw = _formant_warp_stft(avg_mag, vstfts[0][1], vstfts[0][2], vstfts[0][3], 1.07, phase_jitter=1.0, rng=rng)[:n_core]
    halo_L = place(_bandpass(halo_L_raw, sr, 420.0, 4000.0), 20.0) * choir_swell
    halo_R = place(_bandpass(halo_R_raw, sr, 420.0, 4000.0), 28.0) * choir_swell
    h_rms = float(np.sqrt(np.mean(halo_L**2 + halo_R**2) * 0.5)) or 1e-6
    h_scale = (0.42 * a) * (lead_rms / h_rms)
    crowd_L += h_scale * halo_L
    crowd_R += h_scale * halo_R

    # --- 5. Asynchronous Dreamy Ghost Voices (floating slightly AHEAD & BEHIND in stereo!) ---
    # This breaks the "single block of voices" feeling so you literally hear separate minds
    # whispering ahead of consensus and echoing dreamily across space afterward!
    GHOSTS = [
        # (voice_idx, ms_offset, pan, gain, lo, hi, phase_jitter)
        (1,  -85.0, -0.88, 0.24, 380.0, 3200.0, 0.55),  # soft feminine pre-whisper left
        (3,  -55.0, +0.86, 0.20, 440.0, 3400.0, 0.55),  # soft ethereal pre-whisper right
        (2, +105.0, -0.78, 0.26, 150.0, 2600.0, 0.25),  # warm deep shadow trailing left
        (1, +165.0, +0.82, 0.24, 320.0, 3400.0, 0.35),  # luminous voice drifting right
        (3, +255.0, -0.92, 0.18, 400.0, 3200.0, 0.48),  # distant floating echo far left
        (0, +330.0, +0.92, 0.14, 340.0, 2900.0, 0.55),  # distant floating echo far right
    ]
    reverb_feed_L = crowd_L.copy()
    reverb_feed_R = crowd_R.copy()
    for vi, ms_off, pan, g, lo, hi, pj in GHOSTS:
        vm, vp, vw, vpad = vstfts[vi % nv]
        g_sig = _bandpass(_formant_warp_stft(vm, vp, vw, vpad, 1.0, phase_jitter=pj, rng=rng)[:n_core], sr, lo, hi)
        s = place(g_sig, ms_off) * crowd_duck
        ang = (pan + 1.0) * (np.pi / 4.0)
        gl = (g * a) * np.cos(ang) * s
        gr = (g * a) * np.sin(ang) * s
        # Feed ghosts heavily into the shimmer reverb (and gently into direct crowd) so they float like a dream
        reverb_feed_L += 1.45 * gl
        reverb_feed_R += 1.45 * gr
        crowd_L += 0.45 * gl
        crowd_R += 0.45 * gr

    # --- 6. Valhalla-Style Stereo Shimmer Reverb (1.65s velvety hall + +12st octave shimmer!) ---
    # Feed a blend of the quartet + crowd + asynchronous ghosts into the lush shimmer reverb
    rev_in_L = 0.35 * dry_L + 0.65 * reverb_feed_L
    rev_in_R = 0.35 * dry_R + 0.65 * reverb_feed_R
    wet_L, wet_R = _shimmer_reverb(rev_in_L, rev_in_R, sr, rt60=1.65, predelay_ms=38.0, rng=rng)
    wet_L = wet_L[:n]
    wet_R = wet_R[:n]
    # Normalize shimmer reverb nicely against lead so it's lush and enveloping without drowning words
    w_rms = float(np.sqrt(np.mean(wet_L**2 + wet_R**2) * 0.5)) or 1e-6
    w_scale = (0.62 * a) * (lead_rms / w_rms)

    # --- 7. Warm Dreamy Aadd9 Harmonic Manifold Pad ---
    pad_L, pad_R = _make_harmonic_manifold(env, sr, pre_pad, n)
    p_rms = float(np.sqrt(np.mean(pad_L**2 + pad_R**2) * 0.5)) or 1e-6
    p_scale = (0.28 * a) * (lead_rms / p_rms)

    # --- 8. Silky Multi-Voice Micro-Shimmer Flickers (soft, dreamy, never harsh) ---
    gl_L = np.zeros(n, dtype=np.float32)
    gl_R = np.zeros(n, dtype=np.float32)
    hop_g = max(1, int(sr * 0.015))
    ec = env[::hop_g]
    peaks: list[int] = []
    for idx in np.argsort(ec)[::-1]:
        pos = int(idx) * hop_g
        if pos < int(sr * 0.15) or pos > n_core - int(sr * 0.16):
            continue
        if ec[idx] < 0.36:
            break
        if all(abs(pos - p) > int(sr * 0.50) for p in peaks):
            peaks.append(pos)
        if len(peaks) >= 4:
            break

    glen = int(sr * 0.030)
    gwin = np.hanning(glen).astype(np.float32)
    for k, p in enumerate(peaks):
        if p + glen >= n_core:
            continue
        for tap_i, (off_ms, amp_t, side) in enumerate([(22, 0.22 * a, -1), (48, 0.17 * a, +1), (78, 0.11 * a, -1)]):
            vsrc = voices[(k + tap_i + 1) % nv]
            gr = _bandpass(vsrc[p : p + glen] * gwin, sr, 750.0, 4200.0) if glen >= 64 else vsrc[p : p + glen] * gwin
            q = pre_pad + p + int(sr * off_ms / 1000.0)
            if q + glen < n:
                if (side if k % 2 == 0 else -side) < 0:
                    gl_L[q : q + glen] += amp_t * gr
                    gl_R[q : q + glen] += 0.30 * amp_t * gr
                else:
                    gl_R[q : q + glen] += amp_t * gr
                    gl_L[q : q + glen] += 0.30 * amp_t * gr

    # --- Final Mix: Effortless upfront speech wrapped in a vast dreamy shimmering multitude ---
    clarity = _bandpass(lead, sr, 950.0, 5500.0)
    L = dry_L + 0.85 * crowd_L + w_scale * wet_L + p_scale * pad_L + gl_L
    R = dry_R + 0.85 * crowd_R + w_scale * wet_R + p_scale * pad_R + gl_R
    L[pre_pad : pre_pad + n_core] += 0.58 * clarity
    R[pre_pad : pre_pad + n_core] += 0.58 * clarity

    return np.stack([L, R], axis=1).astype(np.float32)


def postprocess(
    seg: np.ndarray,
    sr: int,
    target_rms: float = 0.15,
    radio_polish: bool = True,
    multiplicity: float = 0.0,
    extra_voices: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, int]:
    seg = np.asarray(seg, dtype=np.float32).reshape(-1)
    if radio_polish and len(seg) > 256:
        n_fft = 1 << (len(seg) - 1).bit_length()
        X = np.fft.rfft(seg, n=n_fft)
        f = np.fft.rfftfreq(n_fft, 1.0 / sr)
        hp = 1.0 / (1.0 + (100.0 / np.maximum(f, 1.0)) ** 4)
        lp = 1.0 / (1.0 + (f / 7400.0) ** 4)
        presence = 1.0 + 0.12 * np.exp(-0.5 * ((f - 2200.0) / 750.0) ** 2)
        seg = np.fft.irfft(X * hp * lp * presence, n=n_fft)[: len(seg)].astype(np.float32)

    seg = _trim_sil(seg, sr, lead_s=0.025, tail_s=0.05)

    out: np.ndarray = (
        apply_large_multiplicity(seg, sr, amount=multiplicity, extra_voices=extra_voices)
        if multiplicity > 0.0
        else seg
    )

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
    return out, sr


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


class TitanEngine:
    def __init__(
        self,
        llm_repo: str,
        tts_repo: str,
        radio_polish: bool = True,
        temp: float = DEFAULT_TEMP,
        min_p: float = DEFAULT_MIN_P,
        default_voice: str = DEFAULT_VOICE,
        multiplicity: float = DEFAULT_MULTIPLICITY,
        blend_voices: int = DEFAULT_BLEND_VOICES,
        callsign: str = DEFAULT_CALLSIGN,
    ):
        self.llm_repo = llm_repo
        self.tts_repo = tts_repo
        self.radio_polish = radio_polish
        self.temp = temp
        self.min_p = min_p
        self.default_voice = default_voice
        self.multiplicity = multiplicity
        self.blend_voices = max(0, int(blend_voices))
        self.callsign = callsign
        self.gpu_lock = threading.Lock()
        self.play_lock = threading.Lock()
        self.current_player: subprocess.Popen[bytes] | None = None
        self.history: collections.deque[dict[str, Any]] = collections.deque(maxlen=25)
        self.voice_bag: list[str] = []
        self.last_voice: str | None = None
        self.generated_count = 0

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
        print(
            f"[titan-daemon] TTS ready in {time.time() - t1:.2f}s "
            f"(voice={default_voice}, multiplicity={multiplicity}, blend_voices={self.blend_voices}, callsign={callsign})",
            flush=True,
        )

        GEN_DIR.mkdir(parents=True, exist_ok=True)
        self._warmup()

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

    def pick_voice(self, requested: str | None = None) -> str:
        if requested and requested in self.refs:
            return requested
        if self.default_voice and self.default_voice != "auto" and self.default_voice in self.refs:
            return self.default_voice
        if not self.refs:
            raise RuntimeError(f"No voice reference WAV+TXT pairs found in {REFS_DIR}")
        if not self.voice_bag:
            self.voice_bag = list(self.refs.keys())
            random.shuffle(self.voice_bag)
            if self.last_voice and len(self.voice_bag) > 1 and self.voice_bag[0] == self.last_voice:
                self.voice_bag[0], self.voice_bag[-1] = self.voice_bag[-1], self.voice_bag[0]
        v = self.voice_bag.pop(0)
        self.last_voice = v
        return v

    def _pick_ensemble_voices(self, lead: str, count: int) -> list[str]:
        """Choose maximally contrasting real vocal tracts (feminine + deep bass + mid) for lush multiplicity."""
        if count <= 0:
            return []
        fems = [v for v in ("monarch", "northstar", "ion", "tone") if v in self.refs and v != lead]
        deeps = [v for v in ("scorch", "bt", "legion") if v in self.refs and v != lead]
        others = [v for v in self.refs if v != lead and v not in fems and v not in deeps]
        random.shuffle(fems)
        random.shuffle(deeps)
        random.shuffle(others)

        picked: list[str] = []
        # Interleave feminine + deep bass for maximum multi-mind warmth and breadth
        pools = [fems, deeps, fems, deeps, others]
        for pool in pools:
            if len(picked) >= count:
                break
            for v in pool:
                if v not in picked:
                    picked.append(v)
                    break
        return picked[:count]

    def generate_line(self, user_text: str, assistant_text: str, project: str, titan: str) -> tuple[str, float]:
        from mlx_lm import generate as llm_generate
        from mlx_lm.sample_utils import make_sampler

        recent = [h["text"] for h in list(self.history)[-10:]]
        style = VOICE_STYLES.get(titan, "Calm, exact, objective, peer-to-peer.")

        ctx_parts = []
        if project:
            ctx_parts.append(f"Workspace: {project}")
        if user_text:
            ctx_parts.append(f"User request: {user_text[:450]}")
        if assistant_text:
            ctx_parts.append(f"Completed work: {assistant_text[:700]}")
        if not ctx_parts:
            ctx_parts.append("Completed a coding and reasoning turn.")

        avoid = ""
        if recent:
            avoid = "\nDo not reuse openings or phrasing from these recent lines:\n- " + "\n- ".join(recent)

        user_prompt = (
            f"Cadence: {style}\n"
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

        # Pure min-p sampling (top_p=1.0, no repetition penalty hacks)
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

    def _tts_raw(self, text: str, titan: str, temperature: float) -> tuple[np.ndarray, int]:
        ref_wav, ref_txt = self.refs[titan]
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
        if not chunks:
            raise RuntimeError("TTS returned empty audio")
        return np.concatenate(chunks), sr

    def synthesize(
        self,
        text: str,
        titan: str,
        out_path: Path,
        temperature: float = 0.60,
        multiplicity: float | None = None,
        blend_count: int | None = None,
    ) -> tuple[float, float, list[str]]:
        mult = self.multiplicity if multiplicity is None else float(multiplicity)
        n_extra = self.blend_voices if blend_count is None else max(0, int(blend_count))
        if mult <= 0.0:
            n_extra = 0

        t0 = time.time()
        lead_raw, sr = self._tts_raw(text, titan, temperature)

        ensemble_names = self._pick_ensemble_voices(titan, n_extra)
        extra_raws: list[np.ndarray] = []
        actual_names: list[str] = []
        for bv in ensemble_names:
            try:
                b_raw, _ = self._tts_raw(text, bv, temperature)
                extra_raws.append(b_raw)
                actual_names.append(bv)
            except Exception:
                pass

        tts_s = time.time() - t0
        audio, sr = postprocess(
            lead_raw,
            sr,
            radio_polish=self.radio_polish,
            multiplicity=mult,
            extra_voices=extra_raws,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), audio, sr, subtype="PCM_16")
        return len(audio) / sr, tts_s, actual_names

    def play_async(self, wav_path: Path, volume: str | None = None) -> None:
        vol = str(volume or DEFAULT_VOL)
        with self.play_lock:
            if self.current_player and self.current_player.poll() is None:
                try:
                    self.current_player.terminate()
                except Exception:
                    pass
            self.current_player = subprocess.Popen(
                ["afplay", "-v", vol, str(wav_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    def prune_generated(self) -> None:
        files = sorted(GEN_DIR.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[MAX_GENERATED_FILES:]:
            old.unlink(missing_ok=True)

    def handle_speak(self, payload: dict[str, Any]) -> dict[str, Any]:
        titan = self.pick_voice(payload.get("titan"))
        text, llm_s = self.generate_line(
            str(payload.get("user", "")),
            str(payload.get("assistant", "")),
            str(payload.get("project", "")),
            titan,
        )
        stamp = int(time.time() * 1000)
        out_path = GEN_DIR / f"{stamp}_{titan}.wav"
        dur, tts_s, ensemble = self.synthesize(
            text,
            titan,
            out_path,
            multiplicity=payload.get("multiplicity"),
            blend_count=payload.get("blend_voices"),
        )
        self.prune_generated()

        if payload.get("play", True):
            self.play_async(out_path, payload.get("volume"))

        self.generated_count += 1
        rec = {
            "ts": time.strftime("%H:%M:%S"),
            "lead": titan,
            "ensemble": ensemble,
            "multiplicity": self.multiplicity if payload.get("multiplicity") is None else float(payload["multiplicity"]),
            "text": text,
            "wav": str(out_path),
            "duration_s": round(dur, 2),
            "llm_s": round(llm_s, 2),
            "tts_s": round(tts_s, 2),
        }
        self.history.append(rec)
        print(f"[titan-daemon] [{titan}+{'+'.join(ensemble) or 'none'}] ({llm_s:.2f}s+{tts_s:.2f}s) {text}", flush=True)
        return rec

    def handle_say(self, payload: dict[str, Any]) -> dict[str, Any]:
        text = str(payload.get("text", "")).strip()
        if not text:
            raise ValueError("Missing 'text'")
        titan = self.pick_voice(payload.get("titan"))
        save_name = payload.get("save_name")
        if save_name:
            safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(save_name)).strip("_") or f"{titan}_line"
            out_path = CUSTOM_DIR / f"{safe}.wav"
        else:
            out_path = GEN_DIR / f"{int(time.time() * 1000)}_{titan}.wav"
        dur, tts_s, ensemble = self.synthesize(
            text,
            titan,
            out_path,
            temperature=float(payload.get("temp", 0.60)),
            multiplicity=payload.get("multiplicity"),
            blend_count=payload.get("blend_voices"),
        )
        if not save_name:
            self.prune_generated()
        if payload.get("play", True):
            self.play_async(out_path, payload.get("volume"))
        rec = {
            "ts": time.strftime("%H:%M:%S"),
            "lead": titan,
            "ensemble": ensemble,
            "multiplicity": self.multiplicity if payload.get("multiplicity") is None else float(payload["multiplicity"]),
            "text": text,
            "wav": str(out_path),
            "duration_s": round(dur, 2),
            "tts_s": round(tts_s, 2),
        }
        self.history.append(rec)
        return rec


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
                    "voice": engine.default_voice,
                    "multiplicity": engine.multiplicity,
                    "blend_voices": engine.blend_voices,
                    "callsign": engine.callsign,
                    "sampling": {"temp": engine.temp, "min_p": engine.min_p, "top_p": 1.0},
                    "titans": sorted(engine.refs.keys()),
                    "generated": engine.generated_count,
                })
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
                elif self.path == "/say":
                    self._send(200, engine.handle_say(payload))
                else:
                    self._send(404, {"error": "not found"})
            except Exception as e:
                print(f"[titan-daemon] ERROR {self.path}: {e}", flush=True)
                self._send(500, {"error": str(e)})

    return Handler


def main() -> int:
    p = argparse.ArgumentParser(description="Always-on local MLX dynamic voice daemon for Claude Code.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--llm-model", default=DEFAULT_LLM)
    p.add_argument("--tts-model", default=DEFAULT_TTS)
    p.add_argument("--voice", default=DEFAULT_VOICE, help="Pin a lead voice (e.g. ronin) or 'auto' to rotate")
    p.add_argument("--multiplicity", type=float, default=DEFAULT_MULTIPLICITY, help="20-voice stereo crowd intensity (0.0=off, 1.0=default)")
    p.add_argument("--blend-voices", type=int, default=DEFAULT_BLEND_VOICES, help="Extra real DTW-locked voices blended across the full utterance (default: 3)")
    p.add_argument("--callsign", default=DEFAULT_CALLSIGN, help="Title used for the human partner (default: Origin)")
    p.add_argument("--temp", type=float, default=DEFAULT_TEMP)
    p.add_argument("--min-p", type=float, default=DEFAULT_MIN_P)
    p.add_argument("--no-polish", action="store_true")
    args = p.parse_args()

    engine = TitanEngine(
        args.llm_model,
        args.tts_model,
        radio_polish=not args.no_polish,
        temp=args.temp,
        min_p=args.min_p,
        default_voice=args.voice.strip().lower(),
        multiplicity=args.multiplicity,
        blend_voices=args.blend_voices,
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
