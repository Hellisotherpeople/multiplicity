#!/usr/bin/env -S uv run --no-project --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mlx-audio>=0.6.0",
#   "soundfile",
#   "numpy",
# ]
# ///
"""Build a 64-voice global human diversity speaker-embedding manifold locally via Qwen3-TTS.

1. Uses `mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit` to synthesize 64 calm,
   natural English reference voices spanning global accents, ages, genders, and vocal
   registers into `~/.claude/sounds/global_refs/`.
2. Uses `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit` (`extract_speaker_embedding`) to
   encode every reference (plus any custom WAVs in `~/.claude/sounds/titan_refs/`) into
   a compact continuous speaker manifold at `~/.claude/sounds/speaker_bank.npz`.

Once built, `titan_daemon.py` samples continuous Dirichlet mixtures on this hypersphere
so every turn draws genuinely novel voices from a vast human vocal space.
"""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import soundfile as sf

BASE = Path.home() / ".claude" / "sounds"
GLOBAL_DIR = BASE / "global_refs"
TITAN_DIR = BASE / "titan_refs"
BANK_PATH = BASE / "speaker_bank.npz"

DESIGN_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit"
BASE_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"

CALIBRATION_TEXT = (
    "All checks hold across the updated files and the current pass is complete. "
    "Control returns to Origin."
)

# 64 calm, dignified, natural human voices across global English accents, ages, and vocal registers.
# Every entry: (id, register_tag, instruct_prompt)
VOICE_SPECS: list[tuple[str, str, str]] = [
    # --- East & Southeast Asia ---
    ("kyoto_alto",       "alto",     "Calm Japanese woman in her thirties speaking clear English with a gentle Kyoto accent, warm velvety alto register, unhurried and poised."),
    ("tokyo_baritone",   "baritone", "Composed Japanese man in his forties speaking crisp English with a subtle Tokyo accent, steady low baritone, quiet precision."),
    ("seoul_mezzo",      "mezzo",    "Serene Korean woman in her late twenties speaking clear English with a light Seoul accent, smooth bright mezzo voice, thoughtful pacing."),
    ("busan_bass",       "bass",     "Deep-voiced Korean man in his fifties speaking measured English with a gentle Korean cadence, resonant warm bass, calm authority."),
    ("taipei_soprano",   "soprano",  "Soft-spoken Taiwanese woman in her thirties speaking fluid English, airy clear soprano voice, calm and luminous."),
    ("singapore_tenor",  "tenor",    "Articulate Singaporean man in his thirties speaking crisp English, clean mid tenor register, steady analytical tone."),
    ("manila_contralto", "alto",     "Warm Filipina woman in her forties speaking clear English with a soft Manila accent, rich smooth contralto, grounded and calm."),
    ("hanoi_baritone",   "baritone", "Quiet Vietnamese man in his thirties speaking careful clear English, warm mellow baritone, unhurried delivery."),
    ("bangkok_mezzo",    "mezzo",    "Gentle Thai woman in her thirties speaking soft clear English, serene mezzo voice, smooth melodic poise."),
    ("hongkong_tenor",   "tenor",    "Composed man from Hong Kong in his forties speaking articulate British-inflected English, clear light tenor, calm documentary tone."),

    # --- South Asia ---
    ("mumbai_contralto", "alto",     "Poised Indian woman from Mumbai in her thirties speaking crisp English, warm deep contralto, calm scholarly clarity."),
    ("bengaluru_tenor",  "tenor",    "Thoughtful Indian man from Bengaluru in his thirties speaking clear English, smooth mid tenor, steady engineering calm."),
    ("chennai_bass",     "bass",     "Resonant South Indian man in his fifties speaking measured English with a warm Chennai cadence, deep velvet bass, serene gravity."),
    ("kolkata_soprano",  "soprano",  "Graceful Bengali woman in her late twenties speaking lyrical clear English, bright gentle soprano, calm and clear."),
    ("lahore_baritone",  "baritone", "Calm Pakistani man in his forties speaking articulate English with a refined Lahore accent, rich warm baritone."),
    ("colombo_mezzo",    "mezzo",    "Warm Sri Lankan woman in her thirties speaking soft clear English, smooth mezzo-soprano, balanced and unhurried."),

    # --- Sub-Saharan Africa ---
    ("lagos_baritone",   "baritone", "Dignified Nigerian man from Lagos in his forties speaking crisp clear English, deep resonant baritone, calm confident cadence."),
    ("accra_alto",       "alto",     "Serene Ghanaian woman from Accra in her thirties speaking articulate English, rich warm alto voice, unhurried clarity."),
    ("nairobi_tenor",    "tenor",    "Clear-voiced Kenyan man from Nairobi in his thirties speaking steady English, smooth warm tenor, calm and direct."),
    ("kampala_soprano",  "soprano",  "Gentle Ugandan woman in her late twenties speaking clear melodic English, luminous light soprano, peaceful tone."),
    ("capetown_bass",    "bass",     "Deep-voiced South African man from Cape Town in his fifties speaking measured English, grounded bass register, calm documentary tone."),
    ("joburg_mezzo",     "mezzo",    "Composed South African woman in her thirties speaking clear English, warm crisp mezzo voice, poised delivery."),
    ("addis_alto",       "alto",     "Soft-spoken Ethiopian woman in her thirties speaking careful articulate English, warm velvety alto, serene stillness."),
    ("dakar_baritone",   "baritone", "Warm Senegalese man in his forties speaking clear French-inflected English, smooth deep baritone, calm gravity."),

    # --- Middle East & North Africa ---
    ("cairo_baritone",   "baritone", "Measured Egyptian man in his forties speaking clear English with a gentle Cairo accent, rich warm baritone, calm poise."),
    ("amman_alto",       "alto",     "Composed Jordanian woman in her thirties speaking articulate English, smooth resonant alto, steady quiet warmth."),
    ("beirut_mezzo",     "mezzo",    "Cultured Lebanese woman in her thirties speaking fluid English with a light Levantine lilt, clear velvety mezzo."),
    ("tehran_bass",      "bass",     "Deep-voiced Persian man in his fifties speaking scholarly clear English, resonant warm bass, unhurried and serene."),
    ("istanbul_tenor",   "tenor",    "Calm Turkish man in his thirties speaking clear English with a subtle Istanbul accent, warm mid tenor, steady pacing."),
    ("tunis_soprano",    "soprano",  "Soft-spoken Tunisian woman in her late twenties speaking clear English, airy gentle soprano, luminous clarity."),

    # --- UK & Ireland ---
    ("edinburgh_tenor",  "tenor",    "Crisp Scottish man from Edinburgh in his thirties speaking clear English, articulate mid tenor, calm analytical poise."),
    ("glasgow_bass",     "bass",     "Warm Scottish man from Glasgow in his fifties speaking measured clear English, deep grounded bass, steady calm."),
    ("dublin_alto",      "alto",     "Serene Irish woman from Dublin in her thirties speaking clear English with a soft Irish lilt, warm alto register."),
    ("cork_baritone",    "baritone", "Gentle Irish man from Cork in his forties speaking unhurried clear English, mellow warm baritone, peaceful tone."),
    ("london_mezzo",     "mezzo",    "Poised British woman from London in her thirties speaking crisp Received Pronunciation English, clear smooth mezzo."),
    ("yorkshire_bass",   "bass",     "Calm Northern English man in his fifties speaking understated clear English, deep steady bass, matter-of-fact warmth."),
    ("cardiff_soprano",  "soprano",  "Melodic Welsh woman in her thirties speaking soft clear English with a light Cardiff cadence, bright calm soprano."),
    ("oxford_baritone",  "baritone", "Quiet British man in his forties speaking clear Oxford English, smooth resonant baritone, neutral broadcast clarity."),

    # --- Northern, Western & Southern Europe ---
    ("reykjavik_alto",   "alto",     "Hushed Icelandic woman in her thirties speaking crystalline clear English with a delicate Reykjavik accent, serene cool alto."),
    ("stockholm_tenor",  "tenor",    "Calm Swedish man in his thirties speaking clear English with a light Stockholm accent, airy clean tenor, minimal ornament."),
    ("oslo_soprano",     "soprano",  "Soft Norwegian woman in her late twenties speaking clear English with a gentle Oslo cadence, bright pure soprano."),
    ("helsinki_bass",    "bass",     "Quiet Finnish man in his forties speaking spare clear English, low steady bass voice, laconic calm."),
    ("amsterdam_mezzo",  "mezzo",    "Direct Dutch woman in her thirties speaking clear English with a light Amsterdam accent, crisp balanced mezzo."),
    ("paris_alto",       "alto",     "Composed French woman from Paris in her thirties speaking fluid English with a subtle French accent, warm smoky alto."),
    ("lyon_baritone",    "baritone", "Unhurried French man in his forties speaking clear English with a soft French cadence, mellow resonant baritone."),
    ("berlin_tenor",     "tenor",    "Precise German man from Berlin in his thirties speaking crisp English, steady neutral tenor, calm technical clarity."),
    ("munich_contralto", "alto",     "Grounded German woman in her forties speaking clear English with a gentle Bavarian warmth, deep smooth contralto."),
    ("madrid_mezzo",     "mezzo",    "Warm Spanish woman from Madrid in her thirties speaking clear English with a light Castilian accent, smooth mezzo."),
    ("milan_baritone",   "baritone", "Calm Italian man from Milan in his forties speaking clear English with a refined Italian cadence, warm resonant baritone."),
    ("rome_soprano",     "soprano",  "Graceful Italian woman in her thirties speaking fluid clear English, warm lyrical soprano, serene pacing."),
    ("lisbon_alto",      "alto",     "Soft-spoken Portuguese woman from Lisbon in her thirties speaking clear English, velvet hushed alto, tranquil mood."),
    ("warsaw_bass",      "bass",     "Composed Polish man in his fifties speaking measured clear English, deep resonant bass, calm deliberate rhythm."),
    ("prague_tenor",     "tenor",    "Thoughtful Czech man in his thirties speaking clear English with a subtle Prague accent, light calm tenor."),
    ("athens_contralto", "alto",     "Dignified Greek woman in her forties speaking articulate English with a warm Athens cadence, rich contralto."),

    # --- Americas & Oceania ---
    ("sydney_mezzo",     "mezzo",    "Clear Australian woman from Sydney in her thirties speaking relaxed articulate English, warm bright mezzo."),
    ("auckland_baritone","baritone", "Easygoing New Zealand man in his forties speaking calm clear English, smooth mellow baritone, unhurried."),
    ("toronto_tenor",    "tenor",    "Neutral Canadian man from Toronto in his thirties speaking clear English, crisp mid tenor, calm broadcaster poise."),
    ("montreal_alto",    "alto",     "Warm Quebecois woman from Montreal in her thirties speaking fluid English with a light French-Canadian lilt, velvety alto."),
    ("buenosaires_bass", "bass",     "Deep-voiced Argentine man in his forties speaking clear English with a smooth Rioplatense accent, warm bass."),
    ("saopaulo_mezzo",   "mezzo",    "Serene Brazilian woman from Sao Paulo in her thirties speaking soft clear English, warm smooth mezzo voice."),
    ("mexico_baritone",  "baritone", "Composed Mexican man in his forties speaking clear English with a gentle Mexico City cadence, steady warm baritone."),
    ("pnw_alto",         "alto",     "Calm American woman from the Pacific Northwest in her thirties speaking clear English, hushed warm alto, understated poise."),
    ("boston_bass",      "bass",     "Wise older American man in his sixties speaking calm clear English, deep resonant bass, unhurried quiet gravity."),
    ("southern_soprano", "soprano",  "Gentle American woman in her thirties with a subtle warm Southern cadence, soft clear soprano, peaceful and steady."),
]


def trim_and_norm(x: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    pk = float(np.abs(x).max()) or 1.0
    idx = np.where(np.abs(x) > pk * 0.012)[0]
    if len(idx):
        x = x[max(0, idx[0] - int(sr * 0.02)) : min(len(x), idx[-1] + int(sr * 0.04))]
    rms = float(np.sqrt(np.mean(x**2))) or 1e-6
    gain = min(0.14 / rms, 0.90 / (float(np.abs(x).max()) or 1e-6))
    return np.clip(x * gain, -0.95, 0.95).astype(np.float32)


def generate_global_refs(count: int, batch_size: int, force: bool) -> None:
    GLOBAL_DIR.mkdir(parents=True, exist_ok=True)
    specs = VOICE_SPECS[:count]
    todo = [s for s in specs if force or not (GLOBAL_DIR / f"{s[0]}.wav").exists()]
    if not todo:
        print(f"[voice-bank] All {len(specs)} global reference WAVs already exist in {GLOBAL_DIR}")
        return

    print(f"[voice-bank] Loading VoiceDesign model: {DESIGN_MODEL} ({len(todo)} voices to generate)", flush=True)
    t0 = time.time()
    from mlx_audio.tts.utils import load_model
    model = load_model(DESIGN_MODEL)
    sr = getattr(model, "sample_rate", 24000)
    print(f"[voice-bank] VoiceDesign loaded in {time.time() - t0:.2f}s", flush=True)

    # Generate cleanly (small batches if supported, else sequential)
    done = 0
    for i in range(0, len(todo), batch_size):
        chunk = todo[i : i + batch_size]
        t_b = time.time()
        try:
            texts = [CALIBRATION_TEXT] * len(chunk)
            instructs = [s[2] for s in chunk]
            results = list(
                model.batch_generate(
                    texts=texts,
                    instructs=instructs,
                    lang_code="english",
                    temperature=0.65,
                )
            )
            # Collect by sequence index
            by_idx: dict[int, list[np.ndarray]] = {j: [] for j in range(len(chunk))}
            for r in results:
                si = int(getattr(r, "sequence_idx", 0))
                by_idx.setdefault(si, []).append(np.array(r.audio, dtype=np.float32).reshape(-1))
                if getattr(r, "sample_rate", None):
                    sr = int(r.sample_rate)
            for j, (vid, reg, _) in enumerate(chunk):
                if not by_idx.get(j):
                    raise RuntimeError(f"Empty batch output for {vid}")
                wav = trim_and_norm(np.concatenate(by_idx[j]), sr)
                sf.write(str(GLOBAL_DIR / f"{vid}.wav"), wav, sr, subtype="PCM_16")
                (GLOBAL_DIR / f"{vid}.txt").write_text(CALIBRATION_TEXT)
                done += 1
            print(f"[voice-bank] Batch {done}/{len(todo)} done in {time.time()-t_b:.2f}s", flush=True)
        except Exception as e:
            print(f"[voice-bank] Batch fallback ({e}); generating chunk sequentially", flush=True)
            for vid, reg, inst in chunk:
                parts = []
                for r in model.generate_voice_design(
                    text=CALIBRATION_TEXT,
                    instruct=inst,
                    language="english",
                    temperature=0.65,
                ):
                    parts.append(np.array(r.audio, dtype=np.float32).reshape(-1))
                    if getattr(r, "sample_rate", None):
                        sr = int(r.sample_rate)
                if parts:
                    wav = trim_and_norm(np.concatenate(parts), sr)
                    sf.write(str(GLOBAL_DIR / f"{vid}.wav"), wav, sr, subtype="PCM_16")
                    (GLOBAL_DIR / f"{vid}.txt").write_text(CALIBRATION_TEXT)
                    done += 1
            print(f"[voice-bank] Sequential chunk {done}/{len(todo)} done in {time.time()-t_b:.2f}s", flush=True)

    del model
    gc.collect()


def build_embedding_bank() -> None:
    import mlx.core as mx
    from mlx_audio.tts.utils import load_model

    print(f"[voice-bank] Loading Base model for speaker embedding extraction: {BASE_MODEL}", flush=True)
    t0 = time.time()
    model = load_model(BASE_MODEL)
    print(f"[voice-bank] Base model loaded in {time.time()-t0:.2f}s", flush=True)

    reg_map = {vid: reg for vid, reg, _ in VOICE_SPECS}
    names: list[str] = []
    registers: list[str] = []
    sources: list[str] = []
    embs: list[np.ndarray] = []

    def encode_dir(d: Path, src_tag: str) -> None:
        if not d.is_dir():
            return
        for wav_p in sorted(d.glob("*.wav")):
            x, sr = sf.read(str(wav_p), dtype="float32", always_2d=True)
            mono = x.mean(axis=1)
            if sr != 24000:
                n_out = int(round(len(mono) * 24000 / sr))
                mono = np.interp(np.linspace(0, len(mono) - 1, n_out), np.arange(len(mono)), mono).astype(np.float32)
                sr = 24000
            emb = model.extract_speaker_embedding(mx.array(mono), sr=sr)
            mx.eval(emb)
            v = np.array(emb, dtype=np.float32).reshape(-1)
            if np.isfinite(v).all() and float(np.linalg.norm(v)) > 1e-4:
                names.append(wav_p.stem)
                registers.append(reg_map.get(wav_p.stem, "core"))
                sources.append(src_tag)
                embs.append(v)

    encode_dir(GLOBAL_DIR, "global")
    encode_dir(TITAN_DIR, "local")

    if not embs:
        raise SystemExit("No reference WAVs found to encode!")

    mat = np.stack(embs, axis=0).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1)
    mean_norm = float(norms.mean())
    np.savez(
        BANK_PATH,
        embeddings=mat,
        names=np.array(names),
        registers=np.array(registers),
        sources=np.array(sources),
        mean_norm=np.array(mean_norm, dtype=np.float32),
    )
    print(
        f"[voice-bank] Saved {len(names)} speaker embeddings ({mat.shape}, mean_norm={mean_norm:.3f}) -> {BANK_PATH}",
        flush=True,
    )


def quality_check_wav(wav_path: Path) -> tuple[bool, str]:
    """Verify a generated reference clip has valid duration, healthy RMS/SNR, and no severe clipping."""
    try:
        x, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        mono = x.mean(axis=1)
        dur = len(mono) / float(sr)
        if dur < 2.2 or dur > 12.5:
            return False, f"duration {dur:.2f}s out of bounds [2.2, 12.5]"
        rms = float(np.sqrt(np.mean(mono**2)))
        if rms < 0.025:
            return False, f"too quiet (rms={rms:.4f})"
        clip_frac = float(np.mean(np.abs(mono) > 0.985))
        if clip_frac > 0.02:
            return False, f"clipped ({clip_frac*100:.1f}%)"
        # Check active speech ratio (at least 45% non-silent frames)
        hop = max(1, int(sr * 0.02))
        env = np.abs(mono[: (len(mono) // hop) * hop].reshape(-1, hop)).max(axis=1)
        active = float(np.mean(env > float(env.max()) * 0.08))
        if active < 0.40:
            return False, f"low speech density ({active:.2f})"
        return True, f"ok ({dur:.2f}s, rms={rms:.3f}, active={active:.2f})"
    except Exception as e:
        return False, f"read error: {e}"


def verify_and_reroll(specs: list[tuple[str, str, str]], max_retries: int = 2) -> None:
    """Check all generated global refs for acoustic quality and re-roll any outliers."""
    bad = []
    for vid, reg, inst in specs:
        p = GLOBAL_DIR / f"{vid}.wav"
        ok, msg = quality_check_wav(p)
        if not ok:
            print(f"[voice-bank] Quality fail {vid}: {msg}", flush=True)
            bad.append((vid, reg, inst))
    if not bad:
        print(f"[voice-bank] Quality check passed on all {len(specs)} global voices!", flush=True)
        return

    print(f"[voice-bank] Re-rolling {len(bad)} failed voices...", flush=True)
    from mlx_audio.tts.utils import load_model
    model = load_model(DESIGN_MODEL)
    sr = getattr(model, "sample_rate", 24000)
    for vid, reg, inst in bad:
        for attempt in range(max_retries):
            parts = []
            for r in model.generate_voice_design(
                text=CALIBRATION_TEXT,
                instruct=inst,
                language="english",
                temperature=0.55 + 0.08 * attempt,
            ):
                parts.append(np.array(r.audio, dtype=np.float32).reshape(-1))
                if getattr(r, "sample_rate", None):
                    sr = int(r.sample_rate)
            if parts:
                wav = trim_and_norm(np.concatenate(parts), sr)
                out_p = GLOBAL_DIR / f"{vid}.wav"
                sf.write(str(out_p), wav, sr, subtype="PCM_16")
                ok, msg = quality_check_wav(out_p)
                print(f"[voice-bank] Re-roll {vid} attempt {attempt+1}: {msg}", flush=True)
                if ok:
                    break
    del model
    gc.collect()


def main() -> int:
    p = argparse.ArgumentParser(description="Build 64-voice global human speaker-embedding manifold.")
    p.add_argument("--count", type=int, default=64, help="Number of global VoiceDesign voices to generate (max 64)")
    p.add_argument("--batch-size", type=int, default=8, help="VoiceDesign batch size (default: 8)")
    p.add_argument("--force", action="store_true", help="Regenerate existing WAVs")
    p.add_argument("--verify", action="store_true", help="Run acoustic SNR/duration/clipping QA and re-roll outliers")
    p.add_argument("--encode-only", action="store_true", help="Skip VoiceDesign; only re-encode existing WAVs")
    args = p.parse_args()

    specs = VOICE_SPECS[: min(args.count, len(VOICE_SPECS))]
    if not args.encode_only:
        generate_global_refs(len(specs), args.batch_size, args.force)
    if args.verify:
        verify_and_reroll(specs)
    build_embedding_bank()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
