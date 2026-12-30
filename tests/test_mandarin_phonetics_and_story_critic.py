from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import wave

import cv2
import numpy as np
import pytest

from story_media_orchestrator.causal_graph import save_story_causal_graph
from story_media_orchestrator.cli import main as cli_main
from story_media_orchestrator.mandarin_phonetics import compare_mandarin_pronunciation, scan_tts_pronunciation_risks
from story_media_orchestrator.manifest import ProjectManifest, Shot
from story_media_orchestrator.mcp_server import create_mcp_server
from story_media_orchestrator.script_audit import audit_full_drama_beat_sheet, rehearse_project_script
from story_media_orchestrator.speech_audit import (
    SpeechSegment,
    TranscriptResult,
    TranscriptSegment,
    audit_shot_speech,
    is_ignorable_speech_warning,
)
from story_media_orchestrator.story_critic import (
    audit_blind_story_structure,
    extract_blind_story_script,
    load_current_story_review,
    review_episode_story,
    submit_story_review,
)
from story_media_orchestrator.tts import synthesize_and_verify_shot_audio, verify_dry_stem_pronunciation


def _write_tone_wav(path: Path, *, duration_sec: float = 1.6, freq_hz: float = 175.0) -> Path:
    sr = 16000
    n = int(round(sr * duration_sec))
    t = np.arange(n, dtype=np.float32) / sr
    # Envelope with quiet gap at start/end so contrast/voiced checks have clean frames
    wave_f = np.zeros(n, dtype=np.float32)
    a, b = int(0.2 * sr), int(1.3 * sr)
    wave_f[a:b] = 0.25 * np.sin(2.0 * np.pi * freq_hz * t[a:b])
    pcm = np.clip(wave_f * 32767.0, -32767, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _write_motion_mp4(path: Path, *, frames: int = 48) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (320, 180))
    rng = np.random.default_rng(7)
    bg = rng.integers(45, 130, size=(180, 420, 3), dtype=np.uint8)
    for i in range(frames):
        frame = bg[:, i : i + 320].copy()
        cv2.circle(frame, (80 + i * 3, 90), 22, (200, 175, 100), -1)
        writer.write(frame)
    writer.release()
    return path


class _FakeASRBackend:
    def __init__(self, transcript: str, *, segments: list[SpeechSegment] | None = None) -> None:
        self.transcript = transcript
        self._segments = segments if segments is not None else [SpeechSegment(0.2, 1.3)]

    def detect_speech_segments(self, audio_path: Path, **kwargs) -> list[SpeechSegment]:
        return list(self._segments)

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "zh",
        initial_prompt: str | None = None,
        **kwargs,
    ) -> TranscriptResult:
        end_t = self._segments[-1].end if self._segments else 1.2
        seg = TranscriptSegment(
            text=self.transcript,
            start=0.2 if self._segments else 0.0,
            end=end_t,
            no_speech_prob=0.1 if self.transcript else 0.85,
            avg_logprob=-0.2,
        )
        return TranscriptResult(text=self.transcript, language=language, segments=(seg,), words=())


def test_mandarin_phonetics_catches_louyi_misread_and_passes_homophones():
    # Genuine misread from ep04_v2 shot-11: 蝼蚁(yi) -> 楼企(qi)
    bad = compare_mandarin_pronunciation(
        "苍天准我族收血食，两只蝼蚁也敢拦？",
        "苍天准我足收雪石,两只楼企也敢拦。",
    )
    assert bad.severe_pronunciation_error is True
    assert any(h["expected"] == "蚁" and h["got"] == "企" for h in bad.hard_mismatches)

    # Real homophone ASR diffs from ep04_v2 / ep05_v2 should NOT fail as mispronunciations
    for expected, hyp in (
        ("这箭头我认得，高崖藏着墨家机关。", "这箭头我认的,高牙藏着墨迦机关。"),
        ("私传符露又毁妖部血食，今夜绝你们生路。", "死传俘虏又毁腰部血石,今夜绝你们生路。"),
        ("沈烬，还愣着干什么，往右翼暗道撤！", "沈济,还愣着干什么?往右一岸倒车!"),
        ("凡人之火，也想照进九天？", "繁人只活也想照进九天"),
    ):
        rep = compare_mandarin_pronunciation(expected, hyp)
        assert rep.severe_pronunciation_error is False, f"Unexpected severe mismatch for {expected!r} vs {hyp!r}: {rep.to_dict()}"

    risks = scan_tts_pronunciation_risks("两只蝼蚁也敢拦险隘！")
    tokens = {r["token"] for r in risks}
    assert {"蝼蚁", "险隘"}.issubset(tokens)


def test_mandarin_phonetics_normalizes_arabic_numerals_without_masking_wrong_numbers():
    for expected, hyp in (
        ("断香第十二年，招安的卷到了。", "断乡第12年,昭安地卷到了。"),
        ("十七户散民交了香，换来的只有空石坑。", "17户散民交了箱,换来的只有空时坑。"),
        ("三十六方盟约", "36方盟约"),
    ):
        rep = compare_mandarin_pronunciation(expected, hyp)
        assert rep.phonetic_cer == 0.0, rep.to_dict()
        assert rep.homophone_only is True, rep.to_dict()
        assert rep.severe_pronunciation_error is False, rep.to_dict()

    wrong_num = compare_mandarin_pronunciation("十二年", "13年")
    assert wrong_num.phonetic_cer > 0.0
    assert any(h["expected"] == "二" and h["got"] == "三" for h in wrong_num.hard_mismatches)

    bad_mix = compare_mandarin_pronunciation("西岭十年的粮账", "7010年的良账")
    assert bad_mix.severe_pronunciation_error is True


def test_speech_audit_blocks_pronunciation_error_and_ignores_homophone_and_boilerplate(tmp_path):
    wav = _write_tone_wav(tmp_path / "shot11.wav")
    bad_audit = audit_shot_speech(
        wav,
        shot_id="shot-11",
        expected_line="苍天准我族收血食，两只蝼蚁也敢拦？",
        backend=_FakeASRBackend("苍天准我足收雪石,两只楼企也敢拦。"),
        check_asd_lip_sync=False,
    )
    assert bad_audit.ok is False
    assert any(e.code == "DIALOGUE_PRONUNCIATION_ERROR" for e in bad_audit.errors)

    homophone_audit = audit_shot_speech(
        wav,
        shot_id="shot-06",
        expected_line="这箭头我认得，高崖藏着墨家机关。",
        backend=_FakeASRBackend("这箭头我认的,高牙藏着墨迦机关。"),
        check_asd_lip_sync=False,
    )
    assert homophone_audit.ok is True
    for w in homophone_audit.warnings:
        assert is_ignorable_speech_warning(w) is True

    silent_audit = audit_shot_speech(
        wav,
        shot_id="shot-29",
        expected_line=None,
        backend=_FakeASRBackend("字幕by索兰娅", segments=[SpeechSegment(0.0, 0.5)]),
        check_asd_lip_sync=False,
    )
    assert silent_audit.ok is True
    assert silent_audit.warnings and all(is_ignorable_speech_warning(w) for w in silent_audit.warnings)


def test_sound_gate_auto_passes_clean_speech_and_filters_false_alarms(tmp_path):
    sound_review = pytest.importorskip("story_media_orchestrator.sound_review")
    sound_gate = sound_review.sound_gate

    chap = tmp_path / "chapter04"
    chap.mkdir(parents=True)
    for fn in ("ch04_master.mp4", "ch04_web16.mp4", "mix.json", "verify_web.json", "verify_archive.json"):
        (chap / fn).write_bytes(b"stub")
    (chap / "chapter_audit.json").write_text(
        json.dumps({"shots": [{"id": "01", "shot_id": "shot-01", "frames": 36, "dialogue": {"speaker": "A", "line": "认得。"}}]}),
        encoding="utf-8",
    )
    (chap / "speech_audit.json").write_text(
        json.dumps(
            {
                "ok": True,
                "shots": [
                    {
                        "shot_id": "01",
                        "cer": 0.0,
                        "phonetic_cer": 0.0,
                        "warnings": [
                            {
                                "code": "DIALOGUE_CER_WARN",
                                "detail": {"expected": "这箭头我认得", "transcript": "这箭头我认的", "homophone_only": True, "phonetic_cer": 0.0},
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    fake_items = [{"shot": "shot-01", "start": 0.0, "end": 1.5, "line": "这箭头我认得", "flags": [], "uncertain": ["voice_uncertain"]}]
    with patch.object(sound_review, "analyze", return_value=fake_items), patch("story_media_orchestrator.sound_player.render", return_value=None):
        res = sound_gate(chap, run=True)
    assert res["decision"] == "passed"
    assert res["auto_screened"] is True
    assert res["flagged"] == 0


def test_tts_dry_stem_verification_retries_misread_and_cli_mcp(tmp_path, capsys):
    class _RetryStubTTS:
        def __init__(self) -> None:
            self.calls = 0

        def synthesize(self, text: str, output: Path, voice: str | None = None) -> Path:
            self.calls += 1
            return _write_tone_wav(Path(output), freq_hz=130.0 if self.calls == 1 else 150.0)

    class _AlternatingASR:
        def __init__(self) -> None:
            self.n = 0

        def detect_speech_segments(self, audio_path: Path, **kwargs) -> list[SpeechSegment]:
            return [SpeechSegment(0.2, 1.3)]

        def transcribe(self, audio_path: Path, *, language: str = "zh", initial_prompt: str | None = None, **kwargs) -> TranscriptResult:
            self.n += 1
            txt = "两只楼企也敢拦。" if self.n == 1 else "苍天准我族收血食，两只蝼蚁也敢拦？"
            return TranscriptResult(
                text=txt,
                language="zh",
                segments=(TranscriptSegment(text=txt, start=0.2, end=1.3, no_speech_prob=0.1, avg_logprob=-0.2),),
                words=(),
            )

    shot = Shot(
        id="shot-11",
        text="赤羽妖君俯睨喝问。",
        dialogue_lines=[{"speaker": "赤羽妖君", "text": "苍天准我族收血食，两只蝼蚁也敢拦？"}],
    )
    res = synthesize_and_verify_shot_audio(
        _RetryStubTTS(),
        shot,
        tmp_path / "stem.wav",
        character_bible={"赤羽妖君": {"gender": "male"}},
        backend=_AlternatingASR(),
        max_attempts=2,
    )
    assert res["ok"] is True
    assert res["attempts"] == 2
    assert res["verified"] is True

    # Strict mode raises when all attempts misread
    always_bad_tts = _RetryStubTTS()
    with pytest.raises(ValueError, match="TTS dry-stem pronunciation verification failed"):
        synthesize_and_verify_shot_audio(
            always_bad_tts,
            shot,
            tmp_path / "bad_stem.wav",
            backend=_FakeASRBackend("苍天准我足收雪石,两只楼企也敢拦。"),
            max_attempts=1,
            strict=True,
        )

    # Verify CLI verify-tts parses and forwards expected_line cleanly (using mock backend)
    good_wav = _write_tone_wav(tmp_path / "good.wav")
    with patch("story_media_orchestrator.speech_audit.FasterWhisperBackend", return_value=_FakeASRBackend("这箭头我认得")):
        rc = cli_main(["verify-tts", str(good_wav), "--expected-line", "这箭头我认得", "--speaker", "墨璃"])
        out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["ok"] is True

    # Direct verify_dry_stem_pronunciation signature still works with backend arg
    direct = verify_dry_stem_pronunciation(
        good_wav,
        expected_line="这箭头我认得",
        backend=_FakeASRBackend("这箭头我认得"),
    )
    assert direct["ok"] is True


def test_v8_runner_post_render_speech_gate_blocks_mispronunciation(tmp_path):
    pytest.importorskip("story_media_orchestrator.v8_h3_runner")
    from story_media_orchestrator.direction_gate import digest, review
    from story_media_orchestrator.v8_h3_runner import run_v8_safe_h3

    proj = tmp_path / "ep_speech_gate"
    kf = proj / "frames" / "0001.png"
    kf.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((720, 1280, 3), 90, dtype=np.uint8)
    cv2.rectangle(img, (200, 160), (900, 560), (140, 130, 120), -1)
    cv2.imwrite(str(kf), img)

    m = ProjectManifest.create("ep_speech_gate", "干声后验门禁测试")
    m.character_bible = {"赤羽妖君": {"gender": "male"}}
    m.shots = [
        Shot(
            id="shot-01",
            text="古庙石阶，赤羽妖君冷声喝问，震落尘灰。",
            duration=4.46,
            assets={"image": str(kf)},
            dialogue_lines=[{"speaker": "赤羽妖君", "text": "苍天准我族收血食，两只蝼蚁也敢拦？"}],
            scene_context={
                "act": "第一幕",
                "framing": "近景",
                "location": "废村石井",
                "mood_preset": "warm amber dusk",
                "continuity": "红羽黑甲，无可读文字，红云压村、井畔干粮、白发劈碎尘土",
                "visual_action": "赤羽妖君仰颌俯睨开口喝问，双手负后站定",
                "video_prompt": "Close medium shot of demon lord speaking clearly, warm dusk wind, no text.",
                "soundscape": "Dry evening wind.",
                "speech_delivery": "on_screen_dialogue",
                "frames": 107,
                "causal": {"introduces_props": ["赤羽"], "foreshadows": ["clash"], "carried_to_next_episode": ["clash"]},
            },
        )
    ]
    m.save(proj / "project.json")
    save_story_causal_graph(proj, export_html=False)
    (proj / "diagnostics").mkdir(parents=True, exist_ok=True)
    (proj / "diagnostics" / "writing_brief.json").write_text(
        json.dumps({"retrieved_count": 1, "references": [{"card_id": "c1"}]}),
        encoding="utf-8",
    )
    review(proj, "shot-01", {
        "stage": "image",
        "image_sha256": digest(kf),
        "reviewer": "fixture",
        "observation": "起势前静止帧已核对",
        "contract": {"starting_pose": "站定", "primary_action": "仰颌俯睨", "visible_result": "开口", "handoff_state": "保持对峙"},
        "before_action": True,
    })

    def _mock_render(*, dest_tmp: Path, **kw) -> None:
        import subprocess
        from story_media_orchestrator.local_media import find_ffmpeg

        raw_v = dest_tmp.with_suffix(".raw.mp4")
        raw_a = dest_tmp.with_suffix(".raw.wav")
        _write_motion_mp4(raw_v, frames=48)
        _write_tone_wav(raw_a, duration_sec=2.0, freq_hz=135.0)
        subprocess.run(
            [find_ffmpeg(), "-y", "-v", "error", "-i", str(raw_v), "-i", str(raw_a), "-c:v", "copy", "-c:a", "aac", "-shortest", str(dest_tmp)],
            check=True,
        )
        raw_v.unlink(missing_ok=True)
        raw_a.unlink(missing_ok=True)

    res = run_v8_safe_h3(
        proj,
        shots="shot-01",
        critic_mode="off",
        render_shot_fn=_mock_render,
        speech_backend=_FakeASRBackend("苍天准我足收雪石,两只楼企也敢拦。"),
        audit_speech_after_render=True,
    )
    assert res["ok"] is False
    assert "shot-01" in res["failed_shots"]
    assert res["pending_review"]["shot-01"] == ["SPEECH_RECHECK_REQUIRED"]
    report = json.loads((proj / "diagnostics" / "v8_runner_report.json").read_text(encoding="utf-8"))
    assert report["shots"]["shot-01"]["status"] == "FAILED_SPEECH_AUDIT"
    reloaded = ProjectManifest.load(proj / "project.json")
    assert reloaded.shot("shot-01").quality_report["failure_code"] == "DIALOGUE_PRONUNCIATION_ERROR"


def test_repair_policy_review_video_filters_homophone_warnings(tmp_path):
    rp = pytest.importorskip("story_media_orchestrator.repair_policy")
    dg = pytest.importorskip("story_media_orchestrator.direction_gate")
    from story_media_orchestrator.speech_audit import ShotSpeechAudit, SpeechFinding

    proj = tmp_path / "ep_rp"
    img = proj / "frames" / "0001.png"
    vid = proj / "videos" / "shot-01.mp4"
    strip = proj / "diagnostics" / "strip.png"
    roi = proj / "diagnostics" / "roi.png"
    for p in (img, vid, strip, roi):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"stub")

    shot = Shot(
        id="shot-01",
        text="墨璃冷声开口。",
        assets={"image": str(img), "video": str(vid)},
        dialogue_lines=[{"speaker": "墨璃", "text": "这箭头我认得。"}],
        diagnostics={"video": {"dense_strip_path": str(strip), "roi_zoom_path": str(roi)}},
    )
    ticket = {
        "design": "d1",
        "automatic_image": {"key": "fk"},
        "plan": {"shot_id": "shot-01", "video_sha256": "vsha", "edits": [{"id": "shot-01"}]},
    }
    record = {
        "video_key": "vk1",
        "performed": True,
        "continuous": True,
        "trajectory_checked": True,
        "roi_checked": True,
        "adjacent_checked": True,
        "contact_verified": True,
        "identity": True,
        "clean": True,
        "observation": "动作连贯",
        "dense_strip_path_sha256": "h",
        "roi_zoom_path_sha256": "h",
        "frames": [0, 12, 24],
    }
    homophone_warn = ShotSpeechAudit(
        shot_id="shot-01",
        media_path=str(vid),
        expected_dialogue=True,
        expected_line="这箭头我认得。",
        ok=True,
        warnings=[SpeechFinding("warning", "DIALOGUE_CER_WARN", "shot-01", "warn", {"expected": "这箭头我认得", "transcript": "这箭头我认的", "homophone_only": True, "phonetic_cer": 0.0})],
    )
    pron_err = ShotSpeechAudit(
        shot_id="shot-01",
        media_path=str(vid),
        expected_dialogue=True,
        expected_line="两只蝼蚁",
        ok=False,
        errors=[SpeechFinding("error", "DIALOGUE_PRONUNCIATION_ERROR", "shot-01", "misread")],
    )
    with (
        patch.object(dg, "audit", return_value={"shots": {"shot-01": {"video_key": "vk1", "image_sha256": "img_sha", "issues": ["ACTION_REVIEW_PENDING"]}}}),
        patch.object(rp, "review", return_value={}),
        patch.object(rp, "read", return_value={"shots": {"shot-01": {"semantic_critic": {"decision": "passed", "panel": {"verdicts": [{"decision": "passed"}]}}}}}),
        patch.object(rp, "digest", return_value="h"),
        patch("story_media_orchestrator.speech_audit.audit_shot_speech", return_value=homophone_warn),
    ):
        rp.review_video(proj, ticket, shot, record)
        assert ticket["automatic_video"]["performed"] is True

    with (
        patch.object(dg, "audit", return_value={"shots": {"shot-01": {"video_key": "vk1", "image_sha256": "img_sha", "issues": ["ACTION_REVIEW_PENDING"]}}}),
        patch.object(rp, "read", return_value={"shots": {"shot-01": {"semantic_critic": {"decision": "passed", "panel": {"verdicts": [{"decision": "passed"}]}}}}}),
        patch.object(rp, "digest", return_value="h"),
        patch("story_media_orchestrator.speech_audit.audit_shot_speech", return_value=pron_err),
    ):
        with pytest.raises(ValueError, match="Speech needs review"):
            rp.review_video(proj, ticket, shot, record)


def test_blind_story_critic_strips_metadata_catches_plot_flaws_and_blocks_gates(tmp_path, capsys):
    vg_mod = pytest.importorskip("story_media_orchestrator.v8_guardrails")
    verify_episode_preproduction_gates = vg_mod.verify_episode_preproduction_gates
    proj = tmp_path / "story_gate_proj"
    proj.mkdir(parents=True)
    shots: list[Shot] = []
    # Build 8 shots: 6 consecutive pure talking-head shots with exposition dumps and weak opening hook
    for i in range(1, 9):
        has_dlg = i <= 6
        shots.append(
            Shot(
                id=f"shot-{i:02d}",
                text=f"两人静立茶亭中面无表情对谈第{i}句，微风吹拂衣角。",
                duration=4.46,
                dialogue_lines=(
                    [{"speaker": "甲" if i % 2 else "乙", "text": "所谓自古以来天条规矩便是如此，你有所不知，这背后其实真相是长老私自定下的规矩。"}]
                    if has_dlg
                    else []
                ),
                scene_context={
                    "act": "第一幕",
                    "framing": "中近景",
                    "location": "山腰茶亭",
                    "continuity": "无字，黑发，白发干粮水井劈碎余波",
                    "visual_action": f"两人立于茶亭静态交谈第{i}拍（风吹过石柱）",
                    "video_prompt": "SECRET_TECH_TOKEN_DO_NOT_LEAK slow dolly in 85mm anamorphic",
                    "frames": 107,
                    "causal": (
                        {"introduces_props": ["木牌"], "foreshadows": ["arc"]}
                        if i == 1
                        else ({"uses_props": ["木牌"], "pays_off": ["arc"]} if i == 8 else {})
                    ),
                },
            )
        )
    m = ProjectManifest(
        project_id="ep99_v2",
        genre="honghuang",
        story="测试故事",
        story_package={"episode_id": "ep99", "series_id": "demo", "title": "站桩科普测试集"},  # intentionally omits drama_format!
        shots=shots,
    )
    m.save(proj / "project.json")
    (proj / "diagnostics").mkdir(parents=True, exist_ok=True)
    (proj / "diagnostics" / "writing_brief.json").write_text(
        json.dumps({"retrieved_count": 1, "references": [{"card_id": "c1"}]}),
        encoding="utf-8",
    )
    save_story_causal_graph(proj, export_html=False)

    # 1) Metadata stripped cleanly
    blind = extract_blind_story_script(m)
    assert "SECRET_TECH_TOKEN_DO_NOT_LEAK" not in blind["blind_script"]
    assert "85mm anamorphic" not in blind["blind_script"]

    # 2) Structural checks catch talking head streak >=6, exposition overload, and weak hook
    structural = audit_blind_story_structure(m)
    scodes = {f["code"] for f in structural["findings"]}
    assert {"TALKING_HEAD_STREAK", "EXPOSITORY_DIALOGUE_OVERLOAD", "OPENING_HOOK_WEAK"}.issubset(scodes)
    assert structural["ok"] is False

    # 3) drama_format omitted on unrendered episode still triggers beat sheet gate
    bs = audit_full_drama_beat_sheet(m)
    assert bs["enforced"] is True
    assert bs["ok"] is False

    # 4) Rehearsal + preproduction gate both block before image/video generation
    reh = rehearse_project_script(proj, genre="honghuang", corpus_dir=None)
    assert reh["ready_for_production"] is False
    assert reh["p0_blocking_count"] >= 1
    assert reh["blind_story_structure"]["ok"] is False

    vg = verify_episode_preproduction_gates(proj)
    assert vg["ok"] is False
    assert any(b["code"] == "SCRIPT_REHEARSAL_P0_BLOCKED" for b in vg["blocking_errors"])

    # 5) Interactive/LLM verdict submission binds story_sha256 and detects stale scripts on edit
    failed_verdict = {
        "decision": "failed",
        "failure_code": "EXPOSITION_DUMP",
        "scores": {
            "hook_strength": 0.3,
            "motivation_causality": 0.4,
            "dialogue_naturalness": 0.3,
            "pacing_and_escalation": 0.3,
            "episode_arc_and_stinger": 0.5,
            "show_dont_tell": 0.2,
        },
        "summary": "前6镜全是站桩科普设定，无危机钩子。",
        "blocking_issues": [{"code": "EXPOSITION_DUMP", "shot_range": ["shot-01", "shot-03"], "issue": "纯嘴炮", "fix": "改动作"}],
        "warnings": [],
        "rewrite_targets": ["shot-01", "shot-02"],
    }
    sub = review_episode_story(proj, evaluator_fn=lambda prompt, b: failed_verdict)
    assert sub["decision"] == "failed"
    assert load_current_story_review(proj)["decision"] == "failed"

    vg2 = verify_episode_preproduction_gates(proj)
    assert any(b["code"] == "STORY_BLIND_REVIEW_FAILED" for b in vg2["blocking_errors"])

    # Edit script -> stored story_review becomes stale automatically
    m2 = ProjectManifest.load(proj / "project.json")
    m2.shots[0].text = "暴雨夜石门炸裂，少年拎刀滚地扑救！"
    m2.save(proj / "project.json")
    cur = load_current_story_review(proj)
    assert cur["fresh"] is False and cur["status"] == "stale"

    # CLI & MCP surface exposure check
    verdict_json = tmp_path / "story_v.json"
    verdict_json.write_text(json.dumps({**failed_verdict, "story_sha256": cur["story_sha256"]}), encoding="utf-8")
    rc = cli_main(["review-story", str(proj), "--record", str(verdict_json), "--reviewer", "codex"])
    assert rc == 1  # failed story review exits non-zero cleanly
    capsys.readouterr()

    for prof in ("producer", "critic", "core"):
        names = {t.name for t in asyncio.run(create_mcp_server(profile=prof).list_tools())}
        assert {"story_review_story", "story_submit_story_review", "story_verify_dry_stem"}.issubset(names)
