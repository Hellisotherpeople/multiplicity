#!/usr/bin/env -S uv run --no-project --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mlx-audio>=0.6.0",
#   "soundfile",
#   "numpy",
# ]
# ///
"""Zero-shot Titan OS voice cloner for Apple Silicon (Qwen3-TTS 1.7B via MLX-Audio).

Examples:
    uv run --no-project ~/.claude/sounds/titan_speak.py -t ronin "Pilot control initiated. Focus. Plan. Compute." --play --save
    uv run --no-project ~/.claude/sounds/titan_speak.py -t bt "Computation complete. Transferring controls to Pilot." --save -n bt_computation_complete
    uv run --no-project ~/.claude/sounds/titan_speak.py --batch lines.json --save
    uv run --no-project ~/.claude/sounds/titan_speak.py --list-titans
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

BASE = Path.home() / ".claude" / "sounds"
REFS_DIR = BASE / "titan_refs"
CUSTOM_DIR = BASE / "custom"

DEFAULT_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"
TITANS = ("bt", "ronin", "scorch", "ion", "northstar", "tone", "legion", "monarch")


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:48] or "line"


def postprocess(seg: np.ndarray, sr: int, target_rms: float = 0.14, radio_polish: bool = True) -> tuple[np.ndarray, int]:
    """Trim silence, apply subtle Titan cockpit comms polish, and loudness-match to game samples."""
    seg = np.asarray(seg, dtype=np.float32).reshape(-1)

    if radio_polish and len(seg) > 256:
        n_fft = 1 << (len(seg) - 1).bit_length()
        X = np.fft.rfft(seg, n=n_fft)
        f = np.fft.rfftfreq(n_fft, 1.0 / sr)
        hp = 1.0 / (1.0 + (110.0 / np.maximum(f, 1.0)) ** 4)
        lp = 1.0 / (1.0 + (f / 7500.0) ** 4)
        presence = 1.0 + 0.14 * np.exp(-0.5 * ((f - 2200.0) / 700.0) ** 2)
        seg = np.fft.irfft(X * hp * lp * presence, n=n_fft)[: len(seg)].astype(np.float32)

        # Very subtle cockpit early-reflection resonance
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

    rms = float(np.sqrt(np.mean(seg**2))) or 1e-6
    gain = min(target_rms / rms, 0.90 / (float(np.abs(seg).max()) or 1e-6))
    seg = np.clip(seg * gain, -0.95, 0.95).astype(np.float32)

    fin = min(len(seg) // 6, int(sr * 0.006))
    fout = min(len(seg) // 4, int(sr * 0.030))
    if fin:
        seg[:fin] *= np.linspace(0, 1, fin, dtype=np.float32)
    if fout:
        seg[-fout:] *= np.linspace(1, 0, fout, dtype=np.float32) ** 1.5

    return seg, sr


def synthesize_one(
    model,
    titan: str,
    text: str,
    out_path: Path,
    *,
    temperature: float = 0.7,
    radio_polish: bool = True,
) -> float:
    ref_wav = REFS_DIR / f"{titan}.wav"
    ref_txt = REFS_DIR / f"{titan}.txt"
    if not ref_wav.exists() or not ref_txt.exists():
        raise SystemExit(f"Unknown titan '{titan}'. Available: {', '.join(TITANS)}")

    chunks = []
    sr = getattr(model, "sample_rate", 24000)
    for res in model.generate(
        text=text.strip(),
        ref_audio=str(ref_wav),
        ref_text=ref_txt.read_text().strip(),
        lang_code="english",
        temperature=temperature,
    ):
        chunks.append(np.array(res.audio, dtype=np.float32).reshape(-1))
        if getattr(res, "sample_rate", None):
            sr = int(res.sample_rate)

    if not chunks:
        raise RuntimeError(f"Model produced no audio for: {text!r}")

    audio = np.concatenate(chunks)
    audio, sr = postprocess(audio, sr, radio_polish=radio_polish)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), audio, sr, subtype="PCM_16")
    return len(audio) / sr


def main() -> int:
    p = argparse.ArgumentParser(description="Generate custom Titan OS voice lines locally via Qwen3-TTS (MLX).")
    p.add_argument("text", nargs="?", help="Line for the Titan OS to speak")
    p.add_argument("-t", "--titan", default="bt", choices=TITANS, help="Voice to clone (default: bt)")
    p.add_argument("-o", "--out", type=Path, help="Explicit output WAV path")
    p.add_argument("-n", "--name", help="Filename stem when using --save (without .wav)")
    p.add_argument("--batch", type=Path, help="JSON file of [{titan, text, name?}, ...] to synthesize in one model load")
    p.add_argument("--save", action="store_true", help="Save into ~/.claude/sounds/custom/ (auto-included in Stop rotation)")
    p.add_argument("--play", action="store_true", help="Play generated clip(s) immediately via afplay")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"MLX-Audio model repo (default: {DEFAULT_MODEL})")
    p.add_argument("--temp", type=float, default=0.7, help="Sampling temperature (default: 0.7)")
    p.add_argument("--no-polish", action="store_true", help="Skip subtle cockpit radio post-EQ")
    p.add_argument("--list-titans", action="store_true", help="List available Titan voice presets")
    args = p.parse_args()

    if args.list_titans:
        for t in TITANS:
            txt = (REFS_DIR / f"{t}.txt").read_text().strip() if (REFS_DIR / f"{t}.txt").exists() else ""
            print(f"{t:10s} | {txt[:90]}...")
        return 0

    if not args.batch and not args.text:
        p.error("Provide text or --batch <file.json> (or --list-titans)")

    from mlx_audio.tts.utils import load_model

    model = load_model(args.model)

    if args.batch:
        items = json.loads(args.batch.read_text())
        for item in items:
            titan = item["titan"]
            text = item["text"]
            stem = item.get("name") or f"{titan}_{slugify(text)}"
            out_path = CUSTOM_DIR / f"{stem}.wav"
            dur = synthesize_one(model, titan, text, out_path, temperature=args.temp, radio_polish=not args.no_polish)
            print(f"Generated {out_path.name:40s} ({dur:4.2f}s) [{titan}]: {text}")
            if args.play:
                subprocess.run(["afplay", "-v", "0.65", str(out_path)], check=False)
        return 0

    cleanup = False
    if args.out:
        out_path = args.out
    elif args.save:
        stem = args.name or f"{args.titan}_{slugify(args.text)}"
        out_path = CUSTOM_DIR / f"{stem}.wav"
    else:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        out_path = Path(tmp.name)
        cleanup = True

    dur = synthesize_one(model, args.titan, args.text, out_path, temperature=args.temp, radio_polish=not args.no_polish)
    print(f"Generated {out_path} ({dur:.2f}s) [{args.titan}]: {args.text}")

    if args.play or not (args.save or args.out):
        subprocess.run(["afplay", "-v", "0.65", str(out_path)], check=False)

    if cleanup:
        out_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
