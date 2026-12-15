"""Fast, GPU-free unit tests for Multiplicity (play_done telemetry, manifold parity, DSP)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import play_done
import titan_daemon as td


# =============================================================================
# 1. Transcript Telemetry Extraction (play_done.py)
# =============================================================================

def _write_transcript(tmp_path: Path, rows: list[dict]) -> Path:
    p = tmp_path / "session.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def test_telemetry_quick_turn(tmp_path: Path):
    tp = _write_transcript(tmp_path, [
        {"type": "user", "timestamp": "2026-12-14T07:00:00Z", "message": {"role": "user", "content": "What is 2+2?"}},
        {"type": "assistant", "timestamp": "2026-12-14T07:00:04Z", "message": {"role": "assistant", "content": [{"type": "text", "text": "Four."}]}},
    ])
    ctx = play_done.extract_turn_context({"cwd": "/tmp/myproj", "transcript_path": str(tp)})
    t = ctx["telemetry"]
    assert ctx["project"] == "myproj"
    assert t["turn_type"] == "quick"
    assert t["tool_calls"] == 0
    assert t["edit_calls"] == 0
    assert t["needs_decision"] is False
    assert t["turn_seconds"] == pytest.approx(4.0, abs=0.1)


def test_telemetry_parallel_edits_and_open_question(tmp_path: Path):
    tp = _write_transcript(tmp_path, [
        {"type": "user", "timestamp": "2026-12-14T07:00:00Z", "message": {"role": "user", "content": "Refactor audio and tests."}},
        {
            "type": "assistant",
            "timestamp": "2026-12-14T07:00:10Z",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "name": "Edit", "input": {}},
                    {"type": "tool_use", "name": "Write", "input": {}},
                    {"type": "tool_use", "name": "Bash", "input": {}},
                ],
            },
        },
        {"type": "user", "timestamp": "2026-12-14T07:00:12Z", "message": {"role": "user", "content": [{"type": "tool_result", "content": "ok"}]}},
        {
            "type": "assistant",
            "timestamp": "2026-12-14T07:00:25Z",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "Refactored both files and all tests pass. Should I push this branch?"}],
            },
        },
    ])
    ctx = play_done.extract_turn_context({"cwd": "/Users/test/claude-titan-os", "transcript_path": str(tp)})
    t = ctx["telemetry"]
    assert t["turn_type"] == "parallel"
    assert t["tool_calls"] == 3
    assert t["edit_calls"] == 2
    assert t["parallel_max"] == 3
    assert t["needs_decision"] is True
    assert t["turn_seconds"] == pytest.approx(25.0, abs=0.1)


def test_telemetry_substantial_single_tool(tmp_path: Path):
    tp = _write_transcript(tmp_path, [
        {"type": "user", "timestamp": "2026-12-14T07:00:00Z", "message": {"role": "user", "content": "Fix the bug."}},
        {"type": "assistant", "timestamp": "2026-12-14T07:00:05Z", "message": {"role": "assistant", "content": [{"type": "tool_use", "name": "Edit", "input": {}}]}},
        {"type": "assistant", "timestamp": "2026-12-14T07:00:14Z", "message": {"role": "assistant", "content": [{"type": "text", "text": "Fixed the off-by-one bug and verified."}]}},
    ])
    ctx = play_done.extract_turn_context({"transcript_path": str(tp)})
    t = ctx["telemetry"]
    assert t["turn_type"] == "substantial"
    assert t["edit_calls"] == 1
    assert t["needs_decision"] is False


# =============================================================================
# 2. SpeakerManifold: 50-50 Gender Parity & Cohesion Geometry
# =============================================================================

def _make_fake_bank(tmp_path: Path) -> Path:
    rng = np.random.default_rng(42)
    embs = []
    names = []
    regs = []
    sources = []
    # Distinct female cluster vs male cluster on hypersphere
    f_center = np.zeros(64, dtype=np.float32); f_center[0] = 1.0
    m_center = np.zeros(64, dtype=np.float32); m_center[1] = 1.0
    for i in range(12):
        v = f_center + 0.35 * rng.standard_normal(64).astype(np.float32)
        v *= 17.5 / float(np.linalg.norm(v))
        embs.append(v); names.append(f"fem_{i}"); regs.append(("alto", "mezzo", "soprano")[i % 3]); sources.append("global")
    for i in range(12):
        v = m_center + 0.35 * rng.standard_normal(64).astype(np.float32)
        v *= 17.5 / float(np.linalg.norm(v))
        embs.append(v); names.append(f"male_{i}"); regs.append(("bass", "baritone", "tenor")[i % 3]); sources.append("global")

    p = tmp_path / "speaker_bank.npz"
    np.savez(
        p,
        embeddings=np.stack(embs),
        names=np.array(names),
        registers=np.array(regs),
        sources=np.array(sources),
        mean_norm=np.array(17.5, dtype=np.float32),
    )
    return p


def test_manifold_strict_50_50_gender_parity(tmp_path: Path):
    m = td.SpeakerManifold(_make_fake_bank(tmp_path))
    assert len(m.female_idx) == 12
    assert len(m.male_idx) == 12

    for count in (2, 4, 6):
        for _ in range(10):
            s = m.sample_diverse(count, cohesion=0.45)
            assert len(s) == count
            f_cnt = sum(1 for lbl, _ in s if lbl.startswith("F:"))
            m_cnt = sum(1 for lbl, _ in s if lbl.startswith("M:"))
            assert f_cnt == count // 2
            assert m_cnt == count // 2
            # Norm preserved on manifold hypersphere
            for _, vec in s:
                assert float(np.linalg.norm(vec)) == pytest.approx(17.5, rel=1e-3)

    # Consecutive single-voice (quick) turns strictly balance 50-50
    singles = [m.sample_diverse(1)[0][0][0] for _ in range(10)]
    assert singles.count("F") == 5
    assert singles.count("M") == 5


def test_manifold_cohesion_pulls_voices_closer(tmp_path: Path):
    bank = _make_fake_bank(tmp_path)

    def avg_pairwise_dist(coh: float) -> float:
        m = td.SpeakerManifold(bank)
        m.rng = np.random.default_rng(123)
        dists = []
        for _ in range(15):
            vecs = [v for _, v in m.sample_diverse(6, cohesion=coh)]
            for i in range(len(vecs)):
                for j in range(i + 1, len(vecs)):
                    dists.append(float(np.linalg.norm(vecs[i] - vecs[j])))
        return float(np.mean(dists))

    d_low = avg_pairwise_dist(0.0)
    d_high = avg_pairwise_dist(0.55)
    assert d_high < d_low * 0.70


# =============================================================================
# 3. DSP Pipeline: F0 Pitch Tracking, Reverb Cache, Boundaries & Modes
# =============================================================================

def _synth_voiced_phrase(sr: int = 24000, f0: float = 130.81, dur: float = 2.2) -> np.ndarray:
    t = np.arange(int(sr * dur), dtype=np.float32) / sr
    # Harmonic buzz (fundamental + 4 overtones) modulated into 4 word envelopes with clear valleys
    wave = (
        0.55 * np.sin(2 * np.pi * f0 * t)
        + 0.30 * np.sin(2 * np.pi * 2 * f0 * t)
        + 0.18 * np.sin(2 * np.pi * 3 * f0 * t)
        + 0.10 * np.sin(2 * np.pi * 4 * f0 * t)
    )
    env = np.zeros_like(t)
    for a, b in [(0.08, 0.46), (0.56, 1.02), (1.14, 1.58), (1.68, 2.10)]:
        mask = (t >= a) & (t <= b)
        u = (t[mask] - a) / (b - a)
        env[mask] = np.maximum(0.0, np.sin(np.pi * u)) ** 0.7
    return (0.4 * wave * env).astype(np.float32)


def test_f0_pitch_tracking_and_pad_chord_difference():
    sr = 24000
    sig = _synth_voiced_phrase(sr=sr, f0=130.81)  # C3
    est = td._estimate_f0_hz(sig, sr)
    # Should land right on C3 (~130.8 Hz) within 1 semitone
    assert abs(12.0 * np.log2(est / 130.81)) <= 1.0

    env = np.ones(sr, dtype=np.float32)
    pad_closed_L, _ = td._make_harmonic_pad(env, sr, sr, root_hz=110.0, open_question=False, onset_chime=False)
    pad_open_L, _ = td._make_harmonic_pad(env, sr, sr, root_hz=110.0, open_question=True, onset_chime=False)

    # Check FFT energy at major 3rd (277.2 Hz): closed Aadd9 has strong C#4, open Asus2 has none
    freqs = np.fft.rfftfreq(sr, 1.0 / sr)
    mag_closed = np.abs(np.fft.rfft(pad_closed_L))
    mag_open = np.abs(np.fft.rfft(pad_open_L))
    maj3_band = (freqs >= 272.0) & (freqs <= 282.0)
    assert float(mag_closed[maj3_band].max()) > float(mag_open[maj3_band].max()) * 5.0

    # Failure outcome uses minor 3rd (261.6 Hz for root 110 Hz -> 110 * 2.378 = 261.6 Hz)
    pad_fail_L, _ = td._make_harmonic_pad(env, sr, sr, root_hz=110.0, outcome="failure", onset_chime=False)
    mag_fail = np.abs(np.fft.rfft(pad_fail_L))
    min3_band = (freqs >= 256.0) & (freqs <= 267.0)
    assert float(mag_fail[min3_band].max()) > float(mag_closed[min3_band].max()) * 5.0


def test_pronunciation_normalizer_and_sentence_split():
    s = td.normalize_for_speech("Updated README.md, JSONL parser, min-p sampler, and pytest CLI for v3.0.")
    assert "read me" in s.lower()
    assert "json lines" in s.lower()
    assert "min p" in s.lower()
    assert "pie test" in s.lower()
    assert "version 3 point 0" in s.lower()

    parts = td.split_pipeline_sentences("All eleven unit tests passed cleanly. Control returns to Origin.")
    assert len(parts) == 2
    assert parts[0].endswith("cleanly.")
    assert parts[1] == "Control returns to Origin."
    assert td.split_pipeline_sentences("Done. Go.") == ["Done. Go."]


def test_telemetry_failure_outcome(tmp_path: Path):
    tp = _write_transcript(tmp_path, [
        {"type": "user", "timestamp": "2026-12-14T07:00:00Z", "message": {"role": "user", "content": "Run pytest."}},
        {"type": "assistant", "timestamp": "2026-12-14T07:00:04Z", "message": {"role": "assistant", "content": [{"type": "tool_use", "name": "Bash", "input": {"command": "pytest tests/"}}]}},
        {"type": "user", "timestamp": "2026-12-14T07:00:08Z", "message": {"role": "user", "content": [{"type": "tool_result", "is_error": True, "content": "Exit code 1\nFAILED tests/test_a.py"}]}},
        {"type": "assistant", "timestamp": "2026-12-14T07:00:12Z", "message": {"role": "assistant", "content": [{"type": "text", "text": "Two unit tests failed on the latest run."}]}},
    ])
    ctx = play_done.extract_turn_context({"transcript_path": str(tp)})
    assert ctx["telemetry"]["outcome"] == "failure"
    assert "ran_tests" in ctx["telemetry"]["already_done"]


def test_telemetry_tracks_already_done_actions(tmp_path: Path):
    tp = _write_transcript(tmp_path, [
        {"type": "user", "timestamp": "2026-12-14T07:00:00Z", "message": {"role": "user", "content": "Fix, test, commit, and push."}},
        {
            "type": "assistant",
            "timestamp": "2026-12-14T07:00:05Z",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "name": "Edit", "input": {"file_path": "a.py"}},
                    {"type": "tool_use", "name": "Bash", "input": {"command": "pytest -q && git commit -m fix && git push origin main"}},
                ],
            },
        },
        {"type": "assistant", "timestamp": "2026-12-14T07:00:15Z", "message": {"role": "assistant", "content": [{"type": "text", "text": "Fixed, tested, and pushed."}]}},
    ])
    ctx = play_done.extract_turn_context({"transcript_path": str(tp)})
    done = set(ctx["telemetry"]["already_done"])
    assert {"edited_files", "ran_tests", "committed", "pushed"}.issubset(done)


def test_saved_cluster_anchor_pulls_manifold(tmp_path: Path):
    m = td.SpeakerManifold(_make_fake_bank(tmp_path))
    m.rng = np.random.default_rng(7)
    anchor = np.zeros(64, dtype=np.float32)
    anchor[5] = 17.5
    vecs = [v for _, v in m.sample_diverse(6, cohesion=0.55, anchor_centroid=anchor)]
    # Every sampled vector should have strong positive projection onto the bookmarked cluster anchor
    cos_sims = [float(np.dot(v, anchor) / (np.linalg.norm(v) * np.linalg.norm(anchor))) for v in vecs]
    assert np.mean(cos_sims) > 0.35


# =============================================================================
# 4. Experimental (Beta) Ambient Observer: Memory, Supervisor & Silence Gate
# =============================================================================

import observer as obs_mod


def test_observer_memory_store_fts_prune_and_wipe(tmp_path: Path):
    mem = obs_mod.MemoryStore(tmp_path / "mem.db")
    old_ts = 1000.0
    mem.add("claude_turn", "Old expired entry", "ancient", ts=old_ts)
    mem.add("claude_session", "Pytest failed in audio module", "AssertionError in shimmer", project="multiplicity")
    mem.add("screen_ocr", "Reading NeurIPS sampling paper", "min-p truncation threshold", app="Preview")
    assert mem.count() == 3

    pruned = mem.prune(retention_hours=24.0)
    assert pruned == 1
    assert mem.count() == 2

    hits = mem.search("shimmer pytest")
    assert any("audio module" in h["summary"] for h in hits)

    mem.wipe()
    assert mem.count() == 0


def test_session_supervisor_detects_collision_and_retry_loop(tmp_path: Path):
    proj = tmp_path / "-Users-test-demo"
    proj.mkdir()

    # Two concurrent sessions editing the same file -> file_collision
    s1 = proj / "sess1.jsonl"
    s2 = proj / "sess2.jsonl"
    edit_row = {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "name": "Edit", "input": {"file_path": "/repo/core.py"}}]}}
    s1.write_text(json.dumps(edit_row) + "\n")

    # Session 2 also hits 3 consecutive tool errors -> retry_loop
    loop_rows = [edit_row]
    for _ in range(3):
        loop_rows.append({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "name": "Bash", "input": {"command": "pytest"}}]}})
        loop_rows.append({"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "is_error": True, "content": "Exit code 1"}]}})
    s2.write_text("\n".join(json.dumps(r) for r in loop_rows) + "\n")

    sup = obs_mod.SessionSupervisor(projects_dir=tmp_path)
    findings = sup.scan(active_window_s=300.0)
    kinds = {f["kind"] for f in findings}
    assert "file_collision" in kinds
    assert "retry_loop" in kinds


def test_observer_dormant_by_default_and_silence_gate(tmp_path: Path):
    spoken: list[str] = []

    def fake_llm(_sys: str, user_p: str, _max: int) -> str:
        if "Question from Origin" in user_p:
            return "The audio module hit a test failure in shimmer."
        return json.dumps({"intervene": True, "urgency": "badge", "message": "Two sessions edited core.py. Returning to Origin."})

    ob = obs_mod.AmbientObserver(
        local_llm_fn=fake_llm,
        speak_fn=lambda txt, _out: spoken.append(txt),
        get_callsign_fn=lambda: "Origin",
        initial_config={"enabled": False},
        memory_path=tmp_path / "ob.db",
    )
    # Dormant when disabled: ignores events & writes nothing
    res_off = ob.process_event(source="claude_session", summary="Ignored event", priority="urgent")
    assert res_off.get("ignored") == "observer disabled"
    assert ob.memory.count() == 0

    # Enable, ingest event -> badge insight + queryable memory
    ob.update_config({"enabled": True, "watch_sessions": False})
    try:
        res_on = ob.process_event(source="claude_session", summary="Two sessions edited core.py", raw_text="shimmer failure", priority="urgent")
        assert res_on["urgency"] == "badge"
        assert ob.unread_badge is not None
        assert ob.memory.count() == 1

        qa = ob.ask_memory("What failed in shimmer?")
        assert "shimmer" in qa["answer"].lower()
        assert qa["model"] == "local"
    finally:
        ob.update_config({"enabled": False})


def test_hybrid_semantic_memory_matches_oom_to_gpu_memory_crash(tmp_path: Path):
    mem = obs_mod.MemoryStore(tmp_path / "sem.db")
    mem.add("claude_turn", "Updated CSS color tokens", "border radius and padding", project="web")
    mem.add("job_log", "Worker died with CUDA OOM", "torch.cuda.OutOfMemoryError allocating 4 GiB", project="train")

    # Query shares zero exact keywords with "CUDA OOM" except via semantic concepts (gpu/memory/crash <-> cuda/oom/outofmemoryerror)
    hits = mem.search("that GPU memory crash earlier", limit=2)
    assert len(hits) >= 1
    assert "CUDA OOM" in hits[0]["summary"]


def test_observer_feedback_calibration_and_spend_cap(tmp_path: Path):
    ob = obs_mod.AmbientObserver(
        local_llm_fn=lambda _s, _u, _m: '{"intervene": true, "urgency": "badge", "message": "Test alert."}',
        speak_fn=lambda _t, _o: None,
        get_callsign_fn=lambda: "Origin",
        initial_config={"enabled": True, "watch_sessions": False, "backend": "frontier", "daily_budget_usd": 0.50},
        memory_path=tmp_path / "cap.db",
    )
    try:
        # Record feedback and verify calibration prompt includes it
        ob.process_event(source="claude_session", summary="Alert", priority="high")
        ob.record_feedback(None, "noisy")
        cal = ob._build_calibration_block()
        assert "TOO NOISY" in cal

        # Exceed daily cap -> _run_llm must downgrade to local without touching Anthropic API
        ob.memory.record_spend("claude-opus-5-5", input_tokens=200_000, output_tokens=50_000)  # > $1.50
        _out, used = ob._run_llm("sys", "user", mode="frontier")
        assert used == "local (budget cap)"
        assert ob.get_status()["budget_exceeded"] is True
    finally:
        ob.update_config({"enabled": False})


def test_log_watcher_detects_oom_and_completion(tmp_path: Path):
    logf = tmp_path / "train.log"
    logf.write_text("Old historical CUDA out of memory line before startup\n")

    lw = obs_mod.LogWatcher()
    # First scan anchors at EOF -> does not replay historical errors
    assert lw.scan([str(logf)]) == []

    with open(logf, "a") as f:
        f.write("Step 42: RuntimeError: CUDA out of memory\n")
    hits1 = lw.scan([str(logf)])
    assert len(hits1) == 1 and hits1[0]["kind"] == "log_crash"

    with open(logf, "a") as f:
        f.write("Epoch 10/10 — Training complete in 42m\n")
    hits2 = lw.scan([str(logf)])
    assert len(hits2) == 1 and hits2[0]["kind"] == "log_done"


def test_manifold_pca_map_and_reconstruction(tmp_path: Path):
    m = td.SpeakerManifold(_make_fake_bank(tmp_path))
    mp = m.pca_map()
    assert mp["count"] == 24
    assert len(mp["points"]) == 24
    for pt in mp["points"]:
        assert -1.001 <= pt["x"] <= 1.001
        assert -1.001 <= pt["y"] <= 1.001
        assert pt["gender"] in ("F", "M")

    vec = m.vector_from_pca(0.35, -0.40)
    assert np.isfinite(vec).all()
    assert float(np.linalg.norm(vec)) == pytest.approx(17.5, rel=1e-3)


def test_constrained_handoff_always_closes_with_origin():
    allowed = set(td.allowed_closings("Origin"))

    # 1. Valid constrained JSON -> preserves chosen closing
    out1 = td.parse_constrained_handoff(
        '{"body": "Patch written and all checks hold.", "closing": "Transferring controls to Origin."}',
        "Origin",
    )
    assert out1 == "Patch written and all checks hold. Transferring controls to Origin."

    # 2. Model leaked a closing into body AND returned an invalid closing -> deduped + forced canonical closing
    out2 = td.parse_constrained_handoff(
        '{"body": "Build finished. Over to you, Origin.", "closing": "All done!"}',
        "Origin",
        fallback_closing="Returning to Origin.",
    )
    assert out2 == "Build finished. Returning to Origin."

    # 3. Truncated / malformed output -> still 100% guaranteed canonical closing
    out3 = td.parse_constrained_handoff(
        '{"body": "Tests passed across the stack',
        "Origin",
        fallback_closing="Returning control to Origin.",
    )
    assert out3 == "Tests passed across the stack. Returning control to Origin."
    assert any(out3.endswith(c) for c in allowed)
    assert len(allowed) >= 64
    assert len(td.EXEMPLAR_POOL) >= 48
    assert len(td.RHETORICAL_LENSES) >= 24
    assert sum(len(v) for v in td.NOTIFICATION_TEMPLATES.values()) >= 45

    # 3-sentence turns now ALSO pipeline cleanly into [first_sentence, rest]
    p3 = td.split_pipeline_sentences("All checks passed across four modules. Ship the working cut now. Systems are yours, Origin.")
    assert len(p3) == 2
    assert p3[0] == "All checks passed across four modules."
    assert p3[1] == "Ship the working cut now. Systems are yours, Origin."

    # 4. Complete three-beat triad MUST NEVER be truncated to a lone stub word
    out4 = td.parse_constrained_handoff(
        '{"body": "Patch written across four modules. Focus. Plan. Compute.", "closing": "Systems are yours, Origin."}',
        "Origin",
    )
    assert out4 == "Patch written across four modules. Focus. Plan. Compute. Systems are yours, Origin."


def test_manifold_voice_pools_local_global_hybrid(tmp_path: Path):
    rng = np.random.default_rng(9)
    embs, names, regs, sources = [], [], [], []
    for n, r in [("bt", "core"), ("ronin", "core"), ("scorch", "core"), ("legion", "core"),
                 ("monarch", "core"), ("northstar", "core"), ("ion", "core"), ("tone", "core")]:
        v = rng.standard_normal(64).astype(np.float32); v *= 17.5 / float(np.linalg.norm(v))
        embs.append(v); names.append(n); regs.append(r); sources.append("local")
    for i in range(8):
        v = rng.standard_normal(64).astype(np.float32); v *= 17.5 / float(np.linalg.norm(v))
        embs.append(v); names.append(f"g_f_{i}"); regs.append("alto"); sources.append("global")
        v2 = rng.standard_normal(64).astype(np.float32); v2 *= 17.5 / float(np.linalg.norm(v2))
        embs.append(v2); names.append(f"g_m_{i}"); regs.append("baritone"); sources.append("global")

    p = tmp_path / "mixed_bank.npz"
    np.savez(p, embeddings=np.stack(embs), names=np.array(names), registers=np.array(regs),
             sources=np.array(sources), mean_norm=np.array(17.5, dtype=np.float32))
    m = td.SpeakerManifold(p)
    titan_names = {"bt", "ronin", "scorch", "legion", "monarch", "northstar", "ion", "tone"}

    # local pool -> 100% Titans, 50-50 parity
    s_loc = m.sample_diverse(4, voice_pool="local")
    assert sum(1 for l, _ in s_loc if l.startswith("F:")) == 2
    assert all(l.split(":", 1)[1].split("~")[0] in titan_names for l, _ in s_loc)

    # global pool -> 0% Titans, 50-50 parity
    s_glob = m.sample_diverse(4, voice_pool="global")
    assert sum(1 for l, _ in s_glob if l.startswith("F:")) == 2
    assert all(l.split(":", 1)[1].split("~")[0] not in titan_names for l, _ in s_glob)

    # hybrid pool -> guaranteed BOTH local Titans AND global voices in every 4-voice turn!
    s_hyb = m.sample_diverse(4, voice_pool="hybrid")
    primaries = [l.split(":", 1)[1].split("~")[0] for l, _ in s_hyb]
    assert sum(1 for x in primaries if x in titan_names) == 2
    assert sum(1 for x in primaries if x not in titan_names) == 2


def test_reverb_ir_cache_and_all_render_modes():
    sr = 24000
    ir1 = td._get_reverb_irs(sr, 1.30)
    ir2 = td._get_reverb_irs(sr, 1.30)
    assert ir1 is ir2  # exact cached tuple object

    voices = [_synth_voiced_phrase(sr=sr, f0=f) for f in (110.0, 210.0, 130.0, 235.0)]
    for mode, ttype, open_q in [
        ("mosaic", "quick", False),
        ("mosaic", "substantial", False),
        ("mosaic", "parallel", False),
        ("mosaic", "substantial", True),
        ("choir", "substantial", False),
        ("solo", "substantial", False),
    ]:
        rendered = td.render_multiplicity_audio(
            voices[:1] if ttype == "quick" else voices,
            sr,
            amount=1.0,
            mode=mode,
            turn_type=ttype,
            open_question=open_q,
        )
        out = td.finalize_wav(rendered, sr)
        assert out.ndim == 2 and out.shape[1] == 2
        assert np.isfinite(out).all()
        assert float(np.abs(out).max()) <= 0.96
        assert float(np.sqrt(np.mean(out**2))) > 0.02
