"""Spoken-shot hard cuts and subtitle edges locked to measured speech."""
from __future__ import annotations

import numpy as np
import pytest

from story_media_orchestrator.dialogue_sync import (
    SYNC_TOLERANCE_SEC,
    assert_spoken_cues_locked,
    cue_edge_error_sec,
    shot_local_speech_window,
    speech_bounds_from_rms,
    spoken_shot_audio_cuts,
)


def _tone(sample_rate: int, start: float, end: float, total: float, amp: float = 0.2) -> np.ndarray:
    n = int(round(total * sample_rate))
    t = np.arange(n) / sample_rate
    wave = amp * np.sin(2.0 * np.pi * 220.0 * t)
    audio = np.zeros(n, dtype=np.float64)
    a = int(round(start * sample_rate))
    b = int(round(end * sample_rate))
    audio[a:b] = wave[a:b]
    return audio


def test_speech_bounds_ignore_lead_tail_and_internal_pause() -> None:
    sample_rate = 16000
    audio = _tone(sample_rate, 0.25, 0.70, 1.40)
    audio += _tone(sample_rate, 1.05, 1.20, 1.40)
    onset, offset = speech_bounds_from_rms(audio, sample_rate)
    assert onset == pytest.approx(0.25, abs=0.02)
    assert offset == pytest.approx(1.20, abs=0.02)


def test_silence_and_click_do_not_invent_speech() -> None:
    sample_rate = 16000
    assert speech_bounds_from_rms(np.zeros(sample_rate), sample_rate) is None
    click = np.zeros(sample_rate, dtype=np.float64)
    click[100:140] = 0.4
    assert speech_bounds_from_rms(click, sample_rate) is None


def test_subtitle_window_follows_mux_delay_within_tolerance() -> None:
    start, end = shot_local_speech_window(0.21, 2.40, mux_delay_sec=0.15, shot_duration_sec=4.0)
    assert start == pytest.approx(0.36, abs=0.001)
    assert end == pytest.approx(2.55, abs=0.001)
    start_err, end_err = cue_edge_error_sec(start, end, 0.21, 2.40, mux_delay_sec=0.15)
    assert start_err <= SYNC_TOLERANCE_SEC
    assert end_err <= SYNC_TOLERANCE_SEC


def test_subtitle_window_rejects_speech_that_cannot_fit() -> None:
    with pytest.raises(ValueError, match="exceeds the shot window"):
        shot_local_speech_window(0.0, 3.2, mux_delay_sec=0.15, shot_duration_sec=3.0)


def test_spoken_shots_cancel_jl_cuts_silent_shots_keep_ambience_cuts() -> None:
    assert spoken_shot_audio_cuts(True, 0.25, 0.30) == (0.0, 0.0)
    assert spoken_shot_audio_cuts(False, 0.15, 0.20) == (0.15, 0.20)


def test_lock_rejects_a_late_cue_and_a_leftover_j_cut() -> None:
    with pytest.raises(RuntimeError, match="cue error"):
        assert_spoken_cues_locked([
            {
                "shot_id": "S01",
                "has_spoken_line": True,
                "j_cut_sec": 0.0,
                "l_cut_sec": 0.0,
                "speech_onset_sec": 0.20,
                "speech_offset_sec": 1.80,
                "local_start": 0.15,
                "local_end": 2.10,
            }
        ])
    with pytest.raises(RuntimeError, match="J/L cut"):
        assert_spoken_cues_locked([
            {
                "shot_id": "S02",
                "has_spoken_line": True,
                "j_cut_sec": 0.25,
                "l_cut_sec": 0.0,
                "speech_onset_sec": 0.20,
                "speech_offset_sec": 1.80,
                "local_start": 0.35,
                "local_end": 1.95,
            }
        ])


def test_audit_onscreen_dialogue_lipsync_flags_unsynced_and_accepts_h3_native():
    from story_media_orchestrator.dialogue_sync import audit_onscreen_dialogue_lipsync
    from story_media_orchestrator.manifest import ProjectManifest, Shot

    manifest = ProjectManifest(
        "lip_test",
        "story",
        shots=[
            Shot(
                "S01",
                "阿石：嘴裂成这样，还抢着当善人？",
                dialogue_lines=[{"speaker": "阿石", "text": "嘴裂成这样，还抢着当善人？"}],
                scene_context={"speech_delivery": "on_screen_dialogue"},
            ),
            Shot(
                "S02",
                "旁白：寒风吹过矿洞。",
                narration="寒风吹过矿洞。",
                scene_context={"speech_delivery": "voiceover"},
            ),
        ],
    )
    res1 = audit_onscreen_dialogue_lipsync(manifest)
    assert res1["ok"] is False
    assert res1["checked_count"] == 1
    assert res1["unsynced_count"] == 1
    assert res1["unsynced_shots"][0]["shot_id"] == "S01"

    manifest.shots[0].scene_context["speech_sync_mode"] = "native_i2va_speech"
    res2 = audit_onscreen_dialogue_lipsync(manifest)
    assert res2["ok"] is True
    assert res2["synced_count"] == 1
    assert res2["unsynced_count"] == 0


def test_h3_native_dialogue_prompt_builder_and_validator():
    from story_media_orchestrator.dialogue_sync import (
        build_h3_native_dialogue_prompt,
        validate_h3_onscreen_dialogue_prompt,
    )

    prompt = build_h3_native_dialogue_prompt(
        visual_action="阿石看着陆南，咬牙紧闭双唇，严禁张嘴，眼神凌厉。",
        speaker="阿石",
        dialogue_text="你疯了吗？",
        soundscape="矿洞低鸣",
    )
    assert "紧闭双唇" not in prompt
    assert "严禁张嘴" not in prompt
    assert "From 0.25s to" in prompt
    assert "你疯了吗？" in prompt
    ok, reasons = validate_h3_onscreen_dialogue_prompt(prompt, "你疯了吗？")
    assert ok is True
    assert reasons == []

    bad_ok, bad_reasons = validate_h3_onscreen_dialogue_prompt("阿石双唇紧闭盯着前方：你疯了吗？", "你疯了吗？")
    assert bad_ok is False
    assert "prompt_contains_closed_mouth_contradiction" in bad_reasons

    miss_ok, miss_reasons = validate_h3_onscreen_dialogue_prompt("阿石站在矿洞里低头沉默。", "你疯了吗？")
    assert miss_ok is False
    assert "prompt_missing_spoken_dialogue_text" in miss_reasons


def test_verify_master_subtitle_sync_locked_vs_drifted(tmp_path):
    import subprocess
    import wave
    import numpy as np
    from PIL import Image
    from story_media_orchestrator.dialogue_sync import verify_master_subtitle_sync
    from story_media_orchestrator.local_media import find_ffmpeg

    ffmpeg = find_ffmpeg()
    sr = 16000
    t = np.arange(int(3.0 * sr), dtype=np.float32) / float(sr)
    sig = np.where((t >= 1.0) & (t <= 1.6), 0.5 * np.sin(2.0 * np.pi * 440.0 * t), 0.0)
    pcm16 = np.clip(sig * 32767.0, -32767.0, 32767.0).astype("<i2")

    wav_path = tmp_path / "tone.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    png_path = tmp_path / "bg.png"
    Image.new("RGB", (320, 180), (20, 30, 40)).save(png_path)
    mp4_path = tmp_path / "master.mp4"
    subprocess.run(
        [
            ffmpeg, "-y",
            "-loop", "1", "-framerate", "24", "-i", str(png_path),
            "-i", str(wav_path),
            "-t", "3.0", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
            str(mp4_path),
        ],
        check=True,
        capture_output=True,
    )

    locked = verify_master_subtitle_sync(
        mp4_path,
        [{"start": 1.00, "end": 1.60, "speaker": "阿石", "text": "试试看"}],
        ffmpeg_bin=ffmpeg,
    )
    assert locked["ok"] is True
    assert locked["median_abs_delta_sec"] <= 0.15

    drifted = verify_master_subtitle_sync(
        mp4_path,
        [{"start": 0.40, "end": 1.00, "speaker": "阿石", "text": "试试看"}],
        ffmpeg_bin=ffmpeg,
    )
    assert drifted["ok"] is False
    assert drifted["median_abs_delta_sec"] >= 0.40


def test_cut_review_board_and_keyframe_story_readiness(tmp_path):
    from pathlib import Path
    from PIL import Image
    from story_media_orchestrator.frame_decomposer import generate_episode_cut_review_board
    from story_media_orchestrator.manifest import ProjectManifest, Shot
    from story_media_orchestrator.script_audit import audit_keyframe_story_readiness

    proj = tmp_path / "ep_check"
    img_dir = proj / "keyframes"
    img_dir.mkdir(parents=True, exist_ok=True)
    kf1 = img_dir / "S01.png"
    kf2 = img_dir / "S02.png"
    Image.new("RGB", (320, 180), (80, 100, 140)).save(kf1)
    Image.new("RGB", (320, 180), (140, 90, 70)).save(kf2)

    manifest = ProjectManifest(
        "ep_check",
        "story",
        character_bible={"lunan": {"name": "陆南"}},
        shots=[
            Shot(
                "S01",
                "洞口石闸轰然坠落。",
                dialogue_lines=[{"speaker": "阿石", "text": "快走！"}],
                assets={"image": str(kf1)},
                scene_context={"speech_delivery": "on_screen_dialogue"},
            ),
            Shot(
                "S02",
                "陆南点点头。",
                assets={"image": str(kf2)},
                scene_context={"speech_delivery": "silent"},
            ),
        ],
    )
    manifest.save(proj / "project.json")

    board = generate_episode_cut_review_board(proj)
    assert board["ok"] is True
    assert board["shot_count"] == 2
    assert Path(board["output_path"]).is_file()

    not_ready = audit_keyframe_story_readiness(manifest)
    assert not_ready["ok"] is False
    assert {e["code"] for e in not_ready["errors"]} == {"KEYFRAME_UNAPPROVED"}
    assert {w["code"] for w in not_ready["warnings"]} >= {
        "SPEAKER_NOT_IN_CHARACTER_BIBLE",
        "SPEAKER_MISSING_FROM_SCENE_CONTEXT",
    }

    for shot in manifest.shots:
        shot.scene_context["keyframe_visual_approved"] = True
    ready = audit_keyframe_story_readiness(manifest)
    assert ready["ok"] is True
