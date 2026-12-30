"""Lock spoken-shot audio to the picture and subtitles to measured TTS speech.

J-cuts pull the next line into the previous shot. Subtitle cues that stay on the
picture clock then land late, and Edge-TTS leading silence makes a fixed 0.15s
cue early once that pre-roll is removed. Spoken shots therefore hard-cut, and
cues track the measured speech envelope within ``SYNC_TOLERANCE_SEC``.
"""
from __future__ import annotations

import re
from pathlib import Path
import statistics
import subprocess
from typing import Any

import numpy as np

SYNC_TOLERANCE_SEC = 0.05
DEFAULT_MUX_DELAY_SEC = 0.15
# Measured on stripped shots after the AAC assembly: heard speech lags the
# TTS-plus-mux-delay cue by 0.040s (median). Subtitles follow what is heard.
PLAYBACK_DELAY_SEC = 0.040


def speech_bounds_from_rms(
    samples: np.ndarray,
    sample_rate: int,
    *,
    frame_sec: float = 0.02,
    abs_threshold_db: float = -42.0,
    relative_db: float = 28.0,
    min_run_sec: float = 0.04,
) -> tuple[float, float] | None:
    """Return ``(onset, offset)`` of the first-to-last speech run, or None if silent.

    Internal pauses stay inside the window. Isolated blips shorter than
    ``min_run_sec`` are ignored so a click does not move the cue.
    """
    if sample_rate <= 0 or frame_sec <= 0:
        raise ValueError("sample_rate and frame_sec must be positive")
    audio = np.asarray(samples, dtype=np.float64).reshape(-1)
    frame = max(1, int(round(frame_sec * sample_rate)))
    n_frames = audio.size // frame
    if n_frames < 1:
        return None
    rms = np.sqrt(np.mean(audio[: n_frames * frame].reshape(n_frames, frame) ** 2, axis=1))
    peak = float(rms.max())
    if peak <= 1e-8:
        return None
    threshold = max(10.0 ** (abs_threshold_db / 20.0), peak * (10.0 ** (-relative_db / 20.0)))
    active = rms >= threshold
    padded = np.concatenate((np.array([False]), active, np.array([False])))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    min_frames = max(1, int(round(min_run_sec / frame_sec)))
    kept = [(int(start), int(end)) for start, end in zip(starts, ends) if end - start >= min_frames]
    if not kept:
        return None
    onset = kept[0][0] * frame / float(sample_rate)
    offset = kept[-1][1] * frame / float(sample_rate)
    return round(onset, 3), round(offset, 3)


def shot_local_speech_window(
    onset_sec: float,
    offset_sec: float,
    *,
    mux_delay_sec: float,
    shot_duration_sec: float,
    end_margin_sec: float = 0.04,
) -> tuple[float, float]:
    """Map TTS speech bounds through the mux delay into a shot-local subtitle window.

    The returned edges are the audible speech edges. A clamp that would miss the
    true edge by more than ``SYNC_TOLERANCE_SEC`` is rejected instead of shipped.
    """
    if offset_sec < onset_sec:
        raise ValueError(f"speech offset {offset_sec} precedes onset {onset_sec}")
    if shot_duration_sec <= end_margin_sec:
        raise ValueError(f"shot duration {shot_duration_sec} is shorter than the end margin")
    start = max(0.0, float(mux_delay_sec) + float(onset_sec))
    end = float(mux_delay_sec) + float(offset_sec)
    max_end = float(shot_duration_sec) - float(end_margin_sec)
    if end > max_end + SYNC_TOLERANCE_SEC:
        raise ValueError(
            f"speech end {end:.3f}s exceeds the shot window {max_end:.3f}s by more than {SYNC_TOLERANCE_SEC:.2f}s"
        )
    end = min(end, max_end)
    if start > 0.0 and start < float(mux_delay_sec) + float(onset_sec) - SYNC_TOLERANCE_SEC:
        raise ValueError("subtitle start was clamped outside the speech tolerance")
    if end <= start:
        raise ValueError("empty speech window")
    return round(start, 3), round(end, 3)


def spoken_shot_audio_cuts(has_spoken_line: bool, j_cut_sec: float, l_cut_sec: float) -> tuple[float, float]:
    """Keep a spoken line inside its picture. Silent shots may still carry ambience cuts."""
    if has_spoken_line:
        return 0.0, 0.0
    return float(j_cut_sec), float(l_cut_sec)


def cue_edge_error_sec(
    cue_start: float,
    cue_end: float,
    onset_sec: float,
    offset_sec: float,
    *,
    mux_delay_sec: float,
    playback_delay_sec: float = 0.0,
) -> tuple[float, float]:
    """Absolute error of a cue against delayed TTS speech, in seconds."""
    heard_start = float(mux_delay_sec) + float(onset_sec) + float(playback_delay_sec)
    heard_end = float(mux_delay_sec) + float(offset_sec) + float(playback_delay_sec)
    return (
        abs(float(cue_start) - heard_start),
        abs(float(cue_end) - heard_end),
    )


def decode_mono_f32(path: Path, ffmpeg_bin: str, *, sample_rate: int = 16000) -> np.ndarray:
    proc = subprocess.run(
        [
            ffmpeg_bin, "-v", "error",
            "-i", str(path),
            "-ac", "1", "-ar", str(sample_rate),
            "-f", "f32le", "-",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace")[-500:]
        raise RuntimeError(f"failed to decode {path}: {err}")
    audio = np.frombuffer(proc.stdout, dtype=np.float32).astype(np.float64, copy=True)
    return audio


def measure_media_speech_bounds(
    path: Path,
    ffmpeg_bin: str,
    *,
    sample_rate: int = 16000,
    abs_threshold_db: float = -42.0,
    relative_db: float = 28.0,
) -> tuple[float, float] | None:
    """Measure speech onset/offset in a media file. None means no speech energy."""
    audio = decode_mono_f32(Path(path), ffmpeg_bin, sample_rate=sample_rate)
    return speech_bounds_from_rms(
        audio,
        sample_rate,
        abs_threshold_db=abs_threshold_db,
        relative_db=relative_db,
    )


def assert_spoken_cues_locked(
    records: list[dict[str, Any]],
    *,
    mux_delay_sec: float = DEFAULT_MUX_DELAY_SEC,
    tolerance_sec: float = SYNC_TOLERANCE_SEC,
) -> None:
    """Fail if any spoken cue or cut drifts outside the lock."""
    problems: list[str] = []
    for rec in records:
        sid = str(rec.get("shot_id"))
        if not rec.get("has_spoken_line"):
            continue
        if float(rec.get("j_cut_sec") or 0.0) != 0.0 or float(rec.get("l_cut_sec") or 0.0) != 0.0:
            problems.append(f"{sid}: spoken shot still has a J/L cut")
            continue
        start_err, end_err = cue_edge_error_sec(
            float(rec["local_start"]),
            float(rec["local_end"]),
            float(rec["speech_onset_sec"]),
            float(rec["speech_offset_sec"]),
            mux_delay_sec=float(rec.get("mux_delay_sec", mux_delay_sec)),
            playback_delay_sec=float(rec.get("playback_delay_sec") or 0.0),
        )
        # The assembly end margin may pull the cue end in by at most the tolerance.
        if start_err > tolerance_sec or end_err > tolerance_sec:
            problems.append(
                f"{sid}: cue error start={start_err:.3f}s end={end_err:.3f}s exceeds ±{tolerance_sec:.2f}s"
            )
    if problems:
        raise RuntimeError("dialogue sync lock failed: " + "; ".join(problems))


_VALID_SPEECH_SYNC_MODES = frozenset({"native_i2va_speech", "s2v_lipsync", "latentsync", "musetalk"})


def _shot_has_spoken_text(shot: Any) -> bool:
    for field_name in ("narration", "subtitle"):
        if str(getattr(shot, field_name, "") or "").strip():
            return True
    for line in getattr(shot, "dialogue_lines", None) or []:
        if isinstance(line, dict) and str(line.get("text") or "").strip():
            return True
        if isinstance(line, str) and line.strip():
            return True
    return False


def audit_onscreen_dialogue_lipsync(manifest: Any) -> dict[str, Any]:
    """Ensure every on-screen dialogue shot uses native I2VA speech or explicit lip-sync driving."""
    from .lipsync import classify_shot_speech_delivery

    bible = getattr(manifest, "character_bible", None)
    synced_shots: list[str] = []
    unsynced_shots: list[dict[str, Any]] = []

    for shot in getattr(manifest, "shots", None) or []:
        if not _shot_has_spoken_text(shot):
            continue
        delivery = classify_shot_speech_delivery(shot, bible)
        if delivery != "on_screen_dialogue":
            continue
        sid = str(getattr(shot, "id", "") or "").strip()
        ctx = getattr(shot, "scene_context", None)
        ctx = ctx if isinstance(ctx, dict) else {}
        assets = getattr(shot, "assets", None)
        assets = assets if isinstance(assets, dict) else {}

        sync_mode = str(ctx.get("speech_sync_mode") or "").strip().lower()
        lipsync_applied = bool(ctx.get("lipsync_applied"))
        has_lipsync_asset = bool(assets.get("lipsync_video"))
        if has_lipsync_asset or lipsync_applied or sync_mode in _VALID_SPEECH_SYNC_MODES:
            synced_shots.append(sid)
        else:
            unsynced_shots.append(
                {
                    "shot_id": sid,
                    "speech_sync_mode": sync_mode or "external_tts_unverified",
                    "reason": "on-screen dialogue lacks native_i2va_speech or explicit lip-sync verification",
                }
            )

    checked = len(synced_shots) + len(unsynced_shots)
    return {
        "schema": "dialogue-lipsync-audit/v1",
        "ok": len(unsynced_shots) == 0,
        "checked_count": checked,
        "synced_count": len(synced_shots),
        "unsynced_count": len(unsynced_shots),
        "synced_shots": synced_shots,
        "unsynced_shots": unsynced_shots,
    }


def verify_master_subtitle_sync(
    mp4_path: str | Path,
    global_cues: list[dict[str, Any]],
    *,
    ffmpeg_bin: str | None = None,
    max_median_abs_err_sec: float = 0.15,
    search_pad_sec: float = 0.40,
) -> dict[str, Any]:
    """Verify assembled master audio onset vs burned/global subtitle cue alignment."""
    from .local_media import find_ffmpeg

    ffmpeg = ffmpeg_bin or find_ffmpeg()
    sample_rate = 16000
    pcm = decode_mono_f32(Path(mp4_path), ffmpeg, sample_rate=sample_rate)

    deltas: list[float] = []
    abs_deltas: list[float] = []
    cue_details: list[dict[str, Any]] = []

    for cue in global_cues:
        speaker = str(cue.get("speaker") or "").strip()
        style = str(cue.get("style") or "").strip().lower()
        if speaker in {"字幕", "Caption"} or style == "caption":
            continue
        g0 = float(cue.get("start", cue.get("global_start", 0.0)))
        g1 = float(cue.get("end", cue.get("global_end", g0 + 0.5)))
        i0 = max(0, int(round((g0 - search_pad_sec) * sample_rate)))
        i1 = min(pcm.size, int(round((g1 + search_pad_sec) * sample_rate)))
        if i1 <= i0:
            continue
        bounds = speech_bounds_from_rms(
            pcm[i0:i1],
            sample_rate,
            abs_threshold_db=-34.0,
            relative_db=22.0,
            min_run_sec=0.06,
        )
        if bounds is None:
            continue
        aud_on = (i0 / float(sample_rate)) + bounds[0]
        delta = round(aud_on - g0, 3)
        deltas.append(delta)
        abs_deltas.append(abs(delta))
        cue_details.append(
            {
                "shot_id": str(cue.get("shot_id") or ""),
                "cue_start": round(g0, 3),
                "audio_onset": round(aud_on, 3),
                "delta_sec": delta,
            }
        )

    med_delta = round(float(statistics.median(deltas)), 3) if deltas else 0.0
    med_abs = round(float(statistics.median(abs_deltas)), 3) if abs_deltas else 0.0
    max_abs = round(float(max(abs_deltas)), 3) if abs_deltas else 0.0
    return {
        "schema": "master-subtitle-sync/v1",
        "ok": (len(deltas) == 0) or (med_abs <= max_median_abs_err_sec),
        "checked_count": len(deltas),
        "median_delta_sec": med_delta,
        "median_abs_delta_sec": med_abs,
        "max_abs_delta_sec": max_abs,
        "max_allowed_median_abs_err_sec": max_median_abs_err_sec,
        "cues": cue_details,
    }


_CLOSED_MOUTH_RE = re.compile(
    r"(?:紧闭双唇|双唇紧闭|严禁张嘴|嘴巴紧闭|不要张嘴|mouth\s+closed|lips\s+sealed|without\s+opening\s+mouth|纯环境音效无人声|pure\s+ambient\s+no\s+voice)",
    re.IGNORECASE,
)


def build_h3_native_dialogue_prompt(
    *,
    visual_action: str,
    speaker: str,
    dialogue_text: str,
    voice_style: str = "clear natural Mandarin voice",
    start_sec: float = 0.25,
    end_sec: float | None = None,
    soundscape: str = "",
) -> str:
    """Build a V6-style MiniMax H3 I2VA native Mandarin speech prompt.

    Strips closed-mouth / mute contradictions from ``visual_action`` and embeds
    timed Mandarin speech lines so H3 generates matching lip motion and audio.
    """
    cleaned_action = _CLOSED_MOUTH_RE.sub("", str(visual_action or "")).strip()
    cleaned_action = re.sub(r"\s{2,}", " ", cleaned_action)
    cleaned_action = re.sub(r"[，,；;]{2,}", "，", cleaned_action).strip("，,；; ")
    line = str(dialogue_text or "").strip()
    spk = str(speaker or "").strip() or "Character"
    style = str(voice_style or "").strip() or "clear natural Mandarin voice"
    t0 = max(0.0, float(start_sec))
    t1 = float(end_sec) if end_sec is not None else round(t0 + max(1.6, min(4.2, 0.24 * max(len(line), 4))), 2)
    t1 = max(round(t0 + 0.4, 2), round(t1, 2))
    parts: list[str] = []
    if cleaned_action:
        parts.append(cleaned_action)
    if line:
        parts.append(
            f'From {t0:.2f}s to {t1:.2f}s, {spk}\'s {style} speaks in Mandarin with natural lip movement: "{line}".'
        )
    else:
        parts.append(f"{spk} speaks clearly on screen with natural lip movement.")
    sc = str(soundscape or "").strip()
    if sc:
        parts.append(f"overall_soundscape: {sc}")
    return "\n".join(parts)


def validate_h3_onscreen_dialogue_prompt(
    prompt: str,
    dialogue_text: str,
) -> tuple[bool, list[str]]:
    """Validate that an H3 prompt contains the spoken dialogue and no closed-mouth ban."""
    reasons: list[str] = []
    text = str(prompt or "")
    if _CLOSED_MOUTH_RE.search(text):
        reasons.append("prompt_contains_closed_mouth_contradiction")

    norm_prompt = re.sub(r"[\s，。！？、；：“”\"'《》〈〉（）()【】\[\],.!?;:\-—]+", "", text)
    raw_line = str(dialogue_text or "").strip()
    norm_line = re.sub(r"[\s，。！？、；：“”\"'《》〈〉（）()【】\[\],.!?;:\-—]+", "", raw_line)
    if norm_line:
        if norm_line not in norm_prompt:
            clauses = [
                re.sub(r"[\s，。！？、；：“”\"'《》〈〉（）()【】\[\],.!?;:\-—]+", "", c)
                for c in re.split(r"[，。！？；,.!?;]+", raw_line)
            ]
            clauses = [c for c in clauses if len(c) >= 3]
            if not clauses or not all(c in norm_prompt for c in clauses):
                reasons.append("prompt_missing_spoken_dialogue_text")
    return len(reasons) == 0, reasons
