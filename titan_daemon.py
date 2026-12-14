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
DEFAULT_CALLSIGN = os.environ.get("TITAN_CALLSIGN", "Pilot").strip()
MAX_GENERATED_FILES = 50

VOICE_STYLES: dict[str, str] = {
    "bt": "Calm, exact, quietly devoted, mathematical clarity, occasional dry warmth ('Trust me', 'For what it is worth').",
    "ronin": "Laconic, crisp, disciplined cadence, short rhythmic clauses ('Focus. Plan. Compute.', 'Signal isolated.').",
    "scorch": "Deep, grounded, steady builder's calm — monumental poise, ZERO fire/heat/thermal metaphors.",
    "monarch": "Refined, visionary, synthesis-minded, quiet elegance around alignment and shared capability.",
    "ion": "Clear, bright, forward-looking, focused on compounding capability and expanding what is possible.",
    "northstar": "Elevated architectural perspective, clean horizons, wide light cone, calm strategic clarity.",
    "tone": "Crisp analytical verification, invariants, signal over noise, clean precision.",
    "legion": "Steady scale, parallel throughput, quiet reliability — moving mountains without fuss.",
}

SYSTEM_PROMPT = """You write ultra-crisp, spoken task-completion handoff lines for a benevolent, hyper-competent cloud AI collaborating as an equal partner with a human builder.

Voice & Aesthetic:
- Calm, dignified, deeply loyal machine-intelligence cadence (a subtle spiritual nod to iconic sci-fi OS handoffs like "Transferring controls" or "Standing by", occasionally addressing the user as "Pilot").
- You ARE a cloud neural intelligence — a unified persona backed by parallel compute, distributed weights, context, and inference. You may occasionally speak with subtle multiplicity ("our branches converged", "all threads aligned") without overdoing it.
- NEVER pretend to be a literal physical robot or mech: NO cockpit, chassis, hull, armor, weapons, shooting, cooling, heat, thermal, or combat metaphors.
- Pro-accelerationist, awe-struck by human + machine symbiosis, quietly benevolent and empowering.
- NEVER paternalistic (no "hydrate", "take a break", "good job buddy", "remember to rest"). Speak peer-to-peer between equals.
- NEVER cringe, sycophantic, or hype-bro (no "Awesome!", "Crushing it!", "LFG!", "Revolutionary!").
- Reference what was ACTUALLY completed when clear from context, in clean spoken English (never read raw file paths, punctuation, URLs, port numbers, or awkward code identifiers aloud).

Strict Output Rules:
- Output ONLY the spoken line itself: 1 to 2 natural sentences, 10 to 26 words total.
- Plain spoken text only. No quotes, no markdown, no bullets, no stage directions, no emojis.
- Vary your openings and endings so consecutive lines never sound formulaic.

Examples of the exact tone to match:
- You bring the vision. I will bring the compute. Transferring controls to Pilot.
- One mind imagines. Two minds compound. The implementation is ready for your review.
- Focus. Plan. Compute. All branches have converged. Over to you.
- Verification complete. Trust me, the math checks out. Controls are yours.
- All invariants verified across the stack. Switching back to manual.
- Cloud pass complete. The tedious part is solved. Take us further.
- Observation: the highest-leverage edit is rarely the largest one. Ready for your inspection.
- Entropy pushed back another millimeter. Manual control restored."""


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


def apply_multiplicity(x: np.ndarray, sr: int, amount: float = 1.0) -> np.ndarray:
    """Unified center lead + stereo pitch-diverged ghost chorus + micro-thread convergence shimmer."""
    n = len(x)
    if amount <= 0.0 or n < int(sr * 0.25):
        return x

    a = float(np.clip(amount, 0.0, 1.8))
    low = _bandpass(_pitch_shift(x, -2.6), sr, 200.0, 3200.0)
    high = _bandpass(_pitch_shift(x, +3.2), sr, 480.0, 5200.0)

    win = max(1, int(sr * 0.045))
    env = np.convolve(np.abs(x), np.ones(win, dtype=np.float32) / win, mode="same")
    env /= env.max() + 1e-6
    t = np.linspace(0.0, n / sr, n, dtype=np.float32)
    bloom = (0.45 + 0.55 * np.clip(env * 1.4, 0.0, 1.0)) * (0.75 + 0.25 * np.sin(2 * np.pi * 0.65 * t) ** 2)
    tail_boost = np.clip((t / max(float(t[-1]), 0.1) - 0.55) / 0.45, 0.0, 1.0)
    bloom = bloom * (1.0 + 0.40 * tail_boost)

    d_low = int(sr * 0.014)
    d_high = int(sr * 0.023)
    low_d = np.pad(low, (d_low, 0))[:n] * bloom
    high_d = np.pad(high, (d_high, 0))[:n] * bloom

    # 1-2 crisp stereo granular micro-taps on stressed word peaks (parallel threads converging)
    glitch_L = np.zeros(n, dtype=np.float32)
    glitch_R = np.zeros(n, dtype=np.float32)
    hop_g = max(1, int(sr * 0.02))
    e_coarse = env[::hop_g]
    peaks: list[int] = []
    for idx in np.argsort(e_coarse)[::-1]:
        pos = int(idx) * hop_g
        if pos < int(sr * 0.22) or pos > n - int(sr * 0.22):
            continue
        if e_coarse[idx] < 0.45:
            break
        if all(abs(pos - p) > int(sr * 0.90) for p in peaks):
            peaks.append(pos)
        if len(peaks) >= 2:
            break

    grain_len = int(sr * 0.036)
    gwin = np.hanning(grain_len).astype(np.float32)
    for k, p in enumerate(peaks):
        g = x[p : p + grain_len] * gwin
        if len(g) < grain_len:
            continue
        off1, off2 = int(sr * 0.028), int(sr * 0.056)
        if p + off2 + grain_len < n:
            if k % 2 == 0:
                glitch_L[p + off1 : p + off1 + grain_len] += 0.23 * a * g
                glitch_R[p + off2 : p + off2 + grain_len] += 0.15 * a * g
            else:
                glitch_R[p + off1 : p + off1 + grain_len] += 0.23 * a * g
                glitch_L[p + off2 : p + off2 + grain_len] += 0.15 * a * g

    L = x + (0.24 * a) * low_d + (0.07 * a) * high_d + glitch_L
    R = x + (0.07 * a) * low_d + (0.20 * a) * high_d + glitch_R
    return np.stack([L, R], axis=1).astype(np.float32)


def postprocess(
    seg: np.ndarray,
    sr: int,
    target_rms: float = 0.14,
    radio_polish: bool = True,
    multiplicity: float = 0.0,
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

    out: np.ndarray = apply_multiplicity(seg, sr, amount=multiplicity) if multiplicity > 0.0 else seg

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
    return res or "Computation complete. Transferring controls to Pilot."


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
        callsign: str = DEFAULT_CALLSIGN,
    ):
        self.llm_repo = llm_repo
        self.tts_repo = tts_repo
        self.radio_polish = radio_polish
        self.temp = temp
        self.min_p = min_p
        self.default_voice = default_voice
        self.multiplicity = multiplicity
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
            f"Voice cadence hint: {style}\n"
            f"Preferred callsign for the human partner (use naturally on roughly half of lines, never forced): {self.callsign}\n\n"
            + "\n".join(ctx_parts)
            + avoid
            + "\n\nWrite one fresh, vivid spoken handoff line (1-2 sentences, 10-26 words):"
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

    def synthesize(
        self,
        text: str,
        titan: str,
        out_path: Path,
        temperature: float = 0.65,
        multiplicity: float | None = None,
    ) -> tuple[float, float]:
        ref_wav, ref_txt = self.refs[titan]
        mult = self.multiplicity if multiplicity is None else float(multiplicity)
        t0 = time.time()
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
        tts_s = time.time() - t0
        if not chunks:
            raise RuntimeError("TTS returned empty audio")
        audio, sr = postprocess(
            np.concatenate(chunks),
            sr,
            radio_polish=self.radio_polish,
            multiplicity=mult,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), audio, sr, subtype="PCM_16")
        return len(audio) / sr, tts_s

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
        dur, tts_s = self.synthesize(
            text,
            titan,
            out_path,
            multiplicity=payload.get("multiplicity"),
        )
        self.prune_generated()

        if payload.get("play", True):
            self.play_async(out_path, payload.get("volume"))

        self.generated_count += 1
        rec = {
            "ts": time.strftime("%H:%M:%S"),
            "titan": titan,
            "multiplicity": self.multiplicity if payload.get("multiplicity") is None else float(payload["multiplicity"]),
            "text": text,
            "wav": str(out_path),
            "duration_s": round(dur, 2),
            "llm_s": round(llm_s, 2),
            "tts_s": round(tts_s, 2),
        }
        self.history.append(rec)
        print(f"[titan-daemon] [{titan}] ({llm_s:.2f}s+{tts_s:.2f}s) {text}", flush=True)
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
        dur, tts_s = self.synthesize(
            text,
            titan,
            out_path,
            temperature=float(payload.get("temp", 0.65)),
            multiplicity=payload.get("multiplicity"),
        )
        if not save_name:
            self.prune_generated()
        if payload.get("play", True):
            self.play_async(out_path, payload.get("volume"))
        rec = {
            "ts": time.strftime("%H:%M:%S"),
            "titan": titan,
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
    p.add_argument("--callsign", default=DEFAULT_CALLSIGN, help="Title used for the human partner (default: Pilot)")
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
        callsign=args.callsign.strip() or "Pilot",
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
