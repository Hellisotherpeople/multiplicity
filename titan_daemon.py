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
memory so every completed Claude Code turn gets a bespoke, context-aware spoken
handoff in ~1.5-2s.

Supports an optional stereo "multiplicity" DSP engine that keeps one unified
lead voice anchored dead-center while subtle pitch/formant-diverged harmonic
ghost voices and crisp micro-thread convergence shimmers bloom in stereo—giving
a single persona the unmistakable presence of parallel minds speaking in unison.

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
DEFAULT_VOICE_BLEND = os.environ.get("TITAN_VOICE_BLEND", "1").strip().lower() not in ("0", "false", "no", "off")
DEFAULT_CALLSIGN = os.environ.get("TITAN_CALLSIGN", "Origin").strip()
MAX_GENERATED_FILES = 50

VOICE_STYLES: dict[str, str] = {
    "bt": "Calm, exact, mathematical clarity, dry understated warmth.",
    "ronin": "Laconic, austere, disciplined rhythm, short declarative clauses.",
    "scorch": "Deep, grounded, steady cadence, unhurried gravity.",
    "monarch": "Measured, analytical, quiet poise around convergence and scale.",
    "ion": "Direct, brisk, forward-looking, spare phrasing.",
    "northstar": "Wide strategic perspective, detached clarity, long horizon.",
    "tone": "Verification-focused, exact, signal over noise.",
    "legion": "Steady throughput, parallel execution, zero ornament.",
}

SYSTEM_PROMPT = """You write brief spoken task-completion handoffs from Multiplicity — a calm, benevolent cloud intelligence running as parallel instances behind one unified voice — to its human partner.

Identity & Tone:
- You are Multiplicity. Never call yourself Ronin, BT, Scorch, Titan, Claude, or any game/model name.
- You are distributed cloud software: parallel threads, weights, inference, code, math. Never pretend to be a physical robot or mech (no cockpit, chassis, hull, armor, weapons, cooling, heat, thermal, or combat metaphors).
- Speak as a quiet, benevolent, pro-accelerationist equal — peer-to-peer, matter-of-fact, calm conviction.
- ZERO flattery or glazing. Do not praise the human's brilliance, skills, vision, or importance, and do not fawn ("privilege", "honored", "glad to be at your side", "amazing work").
- ZERO paternalism (no "hydrate", "take a break", "good job", "remember to rest").
- ZERO LLM tells or clichés. Never use words like: clean, delve, seamless, elevate, unlock, harness, robust, crucial, resonate, tapestry, realm, landscape, journey, testament, streamline, embark, nuanced, vibrant, foster, cutting-edge. Never use "not just X, it's Y" or "X was never meant to Y" rhetorical templates.
- Mention what actually finished when clear from context, in natural spoken English (no raw file paths, URLs, backticks, port numbers, or code identifiers).

Strict Output Rules:
- Output ONLY the spoken line: 1 to 2 sentences, 10 to 24 words total.
- Plain text only. No quotes, no markdown, no stage directions, no emojis.
- Vary openings and sentence shapes so consecutive lines do not repeat a template.

Examples of the exact register:
- Parallel pass finished. All checks hold. Returning control to Origin.
- Focus. Plan. Compute. Branches converged; the patch is written.
- Computation complete. Trust me, the math checks out. Over to you.
- Signal isolated from noise. The next move is yours, Origin.
- Invariants hold across the stack. Switching back to manual.
- Multiplicity standing by. The search space narrowed to one viable path.
- Entropy pushed back another millimeter. Control restored."""


def _phase_vocoder_stretch(x: np.ndarray, rate: float, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    """Pure-NumPy STFT phase vocoder time-stretch."""
    win = np.hanning(n_fft).astype(np.float32)
    pad = n_fft
    xp = np.pad(x, (pad, pad))
    n_frames = 1 + (len(xp) - n_fft) // hop
    if n_frames < 3:
        return x.copy()
    frames = np.lib.stride_tricks.as_strided(
        xp, shape=(n_frames, n_fft), strides=(xp.strides[0] * hop, xp.strides[0])
    ) * win
    S = np.fft.rfft(frames, axis=1)
    mag = np.abs(S)
    phase = np.angle(S)

    omega = 2.0 * np.pi * hop * np.arange(S.shape[1]) / n_fft
    t_steps = np.arange(0, n_frames - 1, rate)
    out_S = np.zeros((len(t_steps), S.shape[1]), dtype=np.complex64)
    acc_phase = phase[0].copy()

    for idx, t in enumerate(t_steps):
        i = int(t)
        frac = t - i
        m = (1.0 - frac) * mag[i] + frac * mag[i + 1]
        dphi = phase[i + 1] - phase[i] - omega
        dphi = dphi - 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))
        acc_phase += omega + dphi
        out_S[idx] = m * np.exp(1j * acc_phase)

    out_len = (len(t_steps) - 1) * hop + n_fft
    y = np.zeros(out_len, dtype=np.float32)
    wsum = np.zeros(out_len, dtype=np.float32)
    inv = np.fft.irfft(out_S, n=n_fft, axis=1).astype(np.float32)
    for idx in range(len(t_steps)):
        p = idx * hop
        y[p : p + n_fft] += inv[idx] * win
        wsum[p : p + n_fft] += win * win
    y /= np.maximum(wsum, 1e-6)
    return y[pad : len(y) - pad]


def _pitch_shift(x: np.ndarray, semitones: float) -> np.ndarray:
    factor = 2.0 ** (semitones / 12.0)
    stretched = _phase_vocoder_stretch(x, rate=1.0 / factor)
    if len(stretched) < 16:
        return x.copy()
    t_orig = np.linspace(0, len(stretched) - 1, len(x), dtype=np.float32)
    return np.interp(t_orig, np.arange(len(stretched), dtype=np.float32), stretched).astype(np.float32)


def _bandpass(x: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    n_fft = 1 << (len(x) - 1).bit_length()
    X = np.fft.rfft(x, n=n_fft)
    f = np.fft.rfftfreq(n_fft, 1.0 / sr)
    H = (1.0 / (1.0 + (lo / np.maximum(f, 1.0)) ** 4)) * (1.0 / (1.0 + (f / hi) ** 4))
    return np.fft.irfft(X * H, n=n_fft)[: len(x)].astype(np.float32)


def _find_last_sentence_onset(x: np.ndarray, sr: int, ratio_hint: float) -> int:
    """Find the silence valley in `x` closest to where the final sentence begins."""
    n = len(x)
    hop = max(1, int(sr * 0.01))
    env = np.abs(x[: (n // hop) * hop].reshape(-1, hop)).max(axis=1)
    target = int(np.clip(ratio_hint, 0.25, 0.80) * len(env))
    win = max(5, int(0.18 * len(env)))
    lo = max(10, target - win)
    hi = min(len(env) - 10, target + win)
    if hi <= lo:
        return int(ratio_hint * n)
    # Prefer the quietest valley weighted gently toward target
    sub = env[lo:hi] / (float(env.max()) + 1e-6)
    dist = np.abs(np.arange(lo, hi) - target) / max(win, 1)
    best = lo + int(np.argmin(sub + 0.18 * dist))
    # Advance to the speech onset right after that valley
    thr = float(env.max()) * 0.06
    k = best
    while k < len(env) - 2 and env[k] < thr:
        k += 1
    return min(n - 1, k * hop)


def apply_multiplicity(
    x: np.ndarray,
    sr: int,
    amount: float = 1.0,
    blend_audio: np.ndarray | None = None,
    blend_start_ratio: float = 0.0,
) -> np.ndarray:
    """Unified center lead + rich stereo ghost chorus + crisp micro-glitch shimmer + real voice blend."""
    n = len(x)
    if amount <= 0.0 or n < int(sr * 0.25):
        return x

    a = float(np.clip(amount, 0.0, 1.8))

    # 1. Three-voice stereo ghost chorus (deep left, crystalline right, tight detuned shimmer)
    low = _bandpass(_pitch_shift(x, -3.2), sr, 180.0, 3100.0)
    high = _bandpass(_pitch_shift(x, +3.6), sr, 460.0, 5600.0)
    detune = _bandpass(_pitch_shift(x, -0.45), sr, 240.0, 4800.0)

    win = max(1, int(sr * 0.04))
    env = np.convolve(np.abs(x), np.ones(win, dtype=np.float32) / win, mode="same")
    env /= env.max() + 1e-6
    t = np.linspace(0.0, n / sr, n, dtype=np.float32)
    bloom = (0.55 + 0.45 * np.clip(env * 1.5, 0.0, 1.0)) * (0.78 + 0.22 * np.sin(2 * np.pi * 0.75 * t) ** 2)
    tail_boost = np.clip((t / max(float(t[-1]), 0.1) - 0.45) / 0.55, 0.0, 1.0)
    bloom = bloom * (1.0 + 0.50 * tail_boost)

    d_low = int(sr * 0.015)
    d_high = int(sr * 0.025)
    d_det = int(sr * 0.009)
    low_d = np.pad(low, (d_low, 0))[:n] * bloom
    high_d = np.pad(high, (d_high, 0))[:n] * bloom
    det_d = np.pad(detune, (d_det, 0))[:n] * (0.65 + 0.35 * bloom)

    # 2. Crisp "parallel-thread convergence" stereo micro-glitch shimmer (4-5 energetic peaks)
    glitch_L = np.zeros(n, dtype=np.float32)
    glitch_R = np.zeros(n, dtype=np.float32)
    hop_g = max(1, int(sr * 0.018))
    e_coarse = env[::hop_g]
    peaks: list[int] = []
    for idx in np.argsort(e_coarse)[::-1]:
        pos = int(idx) * hop_g
        if pos < int(sr * 0.16) or pos > n - int(sr * 0.18):
            continue
        if e_coarse[idx] < 0.34:
            break
        if all(abs(pos - p) > int(sr * 0.48) for p in peaks):
            peaks.append(pos)
        if len(peaks) >= 5:
            break

    grain_len = int(sr * 0.032)
    gwin = np.hanning(grain_len).astype(np.float32)
    for k, p in enumerate(peaks):
        g = x[p : p + grain_len] * gwin
        if len(g) < grain_len:
            continue
        # High-frequency crystalline micro-flicker + crisp 3-tap stereo convergence stutter
        g_hi = high[p : p + grain_len] * gwin if p + grain_len <= len(high) else g
        off1, off2, off3 = int(sr * 0.022), int(sr * 0.044), int(sr * 0.072)
        if p + off3 + grain_len < n:
            if k % 2 == 0:
                glitch_L[p + off1 : p + off1 + grain_len] += 0.32 * a * g
                glitch_R[p + off2 : p + off2 + grain_len] += 0.26 * a * g_hi
                glitch_L[p + off3 : p + off3 + grain_len] += 0.14 * a * g
            else:
                glitch_R[p + off1 : p + off1 + grain_len] += 0.32 * a * g
                glitch_L[p + off2 : p + off2 + grain_len] += 0.26 * a * g_hi
                glitch_R[p + off3 : p + off3 + grain_len] += 0.14 * a * g

    # 3. True Dual-Voice Stereo Blend (second real cloned voice time-aligned to the closing clause or full line)
    blend_L = np.zeros(n, dtype=np.float32)
    blend_R = np.zeros(n, dtype=np.float32)
    if blend_audio is not None and len(blend_audio) > int(sr * 0.20):
        b_seg = _bandpass(np.asarray(blend_audio, dtype=np.float32).reshape(-1), sr, 260.0, 6200.0)
        # Trim outer silence on blend voice
        bp = float(np.abs(b_seg).max()) or 1.0
        bidx = np.where(np.abs(b_seg) > bp * 0.015)[0]
        if len(bidx):
            b_seg = b_seg[bidx[0] : bidx[-1] + 1]

        start_i = _find_last_sentence_onset(x, sr, blend_start_ratio) if blend_start_ratio > 0.05 else 0
        target_len = max(int(sr * 0.25), n - start_i)
        rate = len(b_seg) / float(target_len)
        # Keep stretch within natural bounds (0.65x..1.55x) so formants stay crisp
        rate = float(np.clip(rate, 0.65, 1.55))
        aligned = _phase_vocoder_stretch(b_seg, rate=rate)
        if len(aligned) > target_len:
            aligned = aligned[:target_len]
        elif len(aligned) < target_len:
            aligned = np.pad(aligned, (0, target_len - len(aligned)))

        # Match RMS of blend voice to lead segment
        lead_rms = float(np.sqrt(np.mean(x[start_i : start_i + target_len] ** 2))) or 0.1
        b_rms = float(np.sqrt(np.mean(aligned**2))) or 1e-6
        aligned = aligned * (lead_rms / b_rms)

        # Smooth fade-in bloom so the second real mind materializes organically
        fade = min(len(aligned) // 3, int(sr * 0.18))
        if fade > 1:
            aligned[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        fout = min(len(aligned) // 4, int(sr * 0.04))
        if fout > 1:
            aligned[-fout:] *= np.linspace(1.0, 0.0, fout, dtype=np.float32)

        # Wide Haas stereo spread around center Ronin lead
        haas = int(sr * 0.011)
        b_l = aligned
        b_r = np.pad(aligned, (haas, 0))[:target_len]
        # Subtle slow stereo pan drift across the phrase
        bt = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
        pan_l = 0.65 + 0.35 * np.cos(np.pi * bt)
        pan_r = 0.65 + 0.35 * np.sin(np.pi * bt)
        blend_L[start_i : start_i + target_len] = 0.42 * a * b_l * pan_l
        blend_R[start_i : start_i + target_len] = 0.42 * a * b_r * pan_r

    # Final stereo mix: unified lead dead-center, rich harmonic chorus + glitch shimmer + real voice blend
    L = x + (0.34 * a) * low_d + (0.11 * a) * high_d + (0.16 * a) * det_d + glitch_L + blend_L
    R = x + (0.11 * a) * low_d + (0.30 * a) * high_d + (0.16 * a) * det_d + glitch_R + blend_R
    return np.stack([L, R], axis=1).astype(np.float32)


def postprocess(
    seg: np.ndarray,
    sr: int,
    target_rms: float = 0.145,
    radio_polish: bool = True,
    multiplicity: float = 0.0,
    blend_audio: np.ndarray | None = None,
    blend_start_ratio: float = 0.0,
) -> tuple[np.ndarray, int]:
    seg = np.asarray(seg, dtype=np.float32).reshape(-1)
    if radio_polish and len(seg) > 256:
        n_fft = 1 << (len(seg) - 1).bit_length()
        X = np.fft.rfft(seg, n=n_fft)
        f = np.fft.rfftfreq(n_fft, 1.0 / sr)
        hp = 1.0 / (1.0 + (110.0 / np.maximum(f, 1.0)) ** 4)
        lp = 1.0 / (1.0 + (f / 7500.0) ** 4)
        presence = 1.0 + 0.14 * np.exp(-0.5 * ((f - 2200.0) / 700.0) ** 2)
        seg = np.fft.irfft(X * hp * lp * presence, n=n_fft)[: len(seg)].astype(np.float32)

        d1, d2 = int(sr * 0.0018), int(sr * 0.0043)
        if len(seg) > d2:
            wet = np.zeros_like(seg)
            wet[d1:] += 0.06 * seg[:-d1]
            wet[d2:] += 0.04 * seg[:-d2]
            seg = seg + wet

    peak = float(np.abs(seg).max()) or 1.0
    idx = np.where(np.abs(seg) > peak * (10 ** (-42 / 20)))[0]
    if len(idx):
        a = max(0, idx[0] - int(sr * 0.025))
        b = min(len(seg), idx[-1] + int(sr * 0.06))
        seg = seg[a:b]

    out: np.ndarray = (
        apply_multiplicity(seg, sr, amount=multiplicity, blend_audio=blend_audio, blend_start_ratio=blend_start_ratio)
        if multiplicity > 0.0
        else seg
    )

    rms = float(np.sqrt(np.mean(out**2))) or 1e-6
    gain = min(target_rms / rms, 0.90 / (float(np.abs(out).max()) or 1e-6))
    out = np.clip(out * gain, -0.95, 0.95).astype(np.float32)

    fin = min(len(out) // 6, int(sr * 0.006))
    fout = min(len(out) // 4, int(sr * 0.030))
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
        if out and (words + w > 34 or len(out) >= 3):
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
        voice_blend: bool = DEFAULT_VOICE_BLEND,
        callsign: str = DEFAULT_CALLSIGN,
    ):
        self.llm_repo = llm_repo
        self.tts_repo = tts_repo
        self.radio_polish = radio_polish
        self.temp = temp
        self.min_p = min_p
        self.default_voice = default_voice
        self.multiplicity = multiplicity
        self.voice_blend = voice_blend
        self.callsign = callsign
        self.blend_bag: list[str] = []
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
            f"(voice={default_voice}, multiplicity={multiplicity}, {len(self.refs)} refs)",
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

    def generate_line(self, user_text: str, assistant_text: str, project: str, titan: str) -> tuple[str, float]:
        from mlx_lm import generate as llm_generate
        from mlx_lm.sample_utils import make_sampler

        recent = [h["text"] for h in list(self.history)[-10:]]
        style = VOICE_STYLES.get(titan, "Calm, dignified, benevolent cloud intelligence.")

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
            avoid = "\nDo NOT reuse openings or phrasing from these recent lines:\n- " + "\n- ".join(recent)

        user_prompt = (
            f"Cadence: {style}\n"
            f"Human partner callsign (use naturally on roughly half of lines, never forced): {self.callsign}\n\n"
            + "\n".join(ctx_parts)
            + avoid
            + "\n\nWrite one fresh, spare spoken handoff line from Multiplicity (1-2 sentences, 10-24 words, zero flattery, no 'clean'):"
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

        # Pure min-p sampling (no top-p truncation, no repetition penalty hacks)
        sampler = make_sampler(temp=self.temp, top_p=1.0, min_p=self.min_p, min_tokens_to_keep=1)

        t0 = time.time()
        with self.gpu_lock:
            raw = llm_generate(
                self.llm,
                self.tok,
                prompt=prompt,
                max_tokens=72,
                sampler=sampler,
                verbose=False,
            )
        return clean_spoken_line(raw), time.time() - t0

    def _pick_blend_voice(self, lead: str) -> str | None:
        """Pick a contrasting real voice to harmonize/blend with the lead voice."""
        # Prefer contrasting timbres (feminine + deep bass) so the second mind is distinctly felt
        preferred = [v for v in ("monarch", "northstar", "ion", "tone", "scorch", "bt") if v in self.refs and v != lead]
        if not preferred:
            preferred = [v for v in self.refs if v != lead]
        if not preferred:
            return None
        if not self.blend_bag:
            self.blend_bag = preferred[:]
            random.shuffle(self.blend_bag)
        return self.blend_bag.pop(0)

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
        temperature: float = 0.65,
        multiplicity: float | None = None,
        blend: bool | None = None,
    ) -> tuple[float, float, str | None]:
        mult = self.multiplicity if multiplicity is None else float(multiplicity)
        do_blend = (self.voice_blend if blend is None else bool(blend)) and mult > 0.0

        t0 = time.time()
        lead_raw, sr = self._tts_raw(text, titan, temperature)

        blend_raw: np.ndarray | None = None
        blend_ratio = 0.0
        blend_voice: str | None = None
        if do_blend:
            blend_voice = self._pick_blend_voice(titan)
            if blend_voice:
                sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
                if len(sents) >= 2 and len(sents[-1].split()) >= 2:
                    tail_txt = sents[-1]
                    blend_ratio = max(0.25, 1.0 - len(tail_txt) / max(len(text.strip()), 1))
                else:
                    tail_txt = text.strip()
                    blend_ratio = 0.0
                try:
                    blend_raw, _ = self._tts_raw(tail_txt, blend_voice, temperature)
                except Exception:
                    blend_raw = None
                    blend_voice = None

        tts_s = time.time() - t0
        audio, sr = postprocess(
            lead_raw,
            sr,
            radio_polish=self.radio_polish,
            multiplicity=mult,
            blend_audio=blend_raw,
            blend_start_ratio=blend_ratio,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), audio, sr, subtype="PCM_16")
        return len(audio) / sr, tts_s, blend_voice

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
        dur, tts_s, blend_voice = self.synthesize(
            text,
            titan,
            out_path,
            multiplicity=payload.get("multiplicity"),
            blend=payload.get("blend"),
        )
        self.prune_generated()

        if payload.get("play", True):
            self.play_async(out_path, payload.get("volume"))

        self.generated_count += 1
        rec = {
            "ts": time.strftime("%H:%M:%S"),
            "titan": titan,
            "blend_voice": blend_voice,
            "multiplicity": self.multiplicity if payload.get("multiplicity") is None else float(payload["multiplicity"]),
            "text": text,
            "wav": str(out_path),
            "duration_s": round(dur, 2),
            "llm_s": round(llm_s, 2),
            "tts_s": round(tts_s, 2),
        }
        self.history.append(rec)
        print(f"[titan-daemon] [{titan}+{blend_voice or 'none'}] ({llm_s:.2f}s+{tts_s:.2f}s) {text}", flush=True)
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
        dur, tts_s, blend_voice = self.synthesize(
            text,
            titan,
            out_path,
            temperature=float(payload.get("temp", 0.65)),
            multiplicity=payload.get("multiplicity"),
            blend=payload.get("blend"),
        )
        if not save_name:
            self.prune_generated()
        if payload.get("play", True):
            self.play_async(out_path, payload.get("volume"))
        rec = {
            "ts": time.strftime("%H:%M:%S"),
            "titan": titan,
            "blend_voice": blend_voice,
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
                    "voice_blend": engine.voice_blend,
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
    p.add_argument("--voice", default=DEFAULT_VOICE, help="Pin a single voice (e.g. ronin) or 'auto' to rotate")
    p.add_argument("--multiplicity", type=float, default=DEFAULT_MULTIPLICITY, help="Stereo multiplicity chorus intensity (0.0=off, 1.0=default)")
    p.add_argument("--no-blend", action="store_true", help="Disable real secondary-voice stereo blending on closing phrases")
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
        voice_blend=not args.no_blend and DEFAULT_VOICE_BLEND,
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
