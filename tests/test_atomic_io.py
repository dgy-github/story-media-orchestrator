"""Regression tests for retry-safe atomic file IO and doctor graceful git degradation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import types

import pytest

from story_media_orchestrator.atomic_io import (
    atomic_replace_with_retry,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
)
from story_media_orchestrator.doctor import run_preflight_doctor


def test_atomic_replace_retries_transient_permission_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "staging.tmp"
    dst = tmp_path / "target.txt"
    src.write_text("updated-content", encoding="utf-8")
    dst.write_text("old-content", encoding="utf-8")

    real_replace = os.replace
    attempts = {"count": 0}

    def flaky_replace(s, d):
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise PermissionError(13, "simulated transient WinError 5 lock")
        return real_replace(s, d)

    monkeypatch.setattr("story_media_orchestrator.atomic_io.os.replace", flaky_replace)
    monkeypatch.setattr("story_media_orchestrator.atomic_io.time.sleep", lambda _s: None)

    out = atomic_replace_with_retry(src, dst, max_attempts=5, base_delay=0.001)
    assert out == dst
    assert attempts["count"] == 3
    assert dst.read_text(encoding="utf-8") == "updated-content"
    assert not src.exists()


def test_atomic_replace_retries_winerror_sharing_violation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "staging.bin"
    dst = tmp_path / "target.bin"
    src.write_bytes(b"new-bytes")

    real_replace = os.replace
    attempts = {"count": 0}

    def flaky_replace(s, d):
        attempts["count"] += 1
        if attempts["count"] <= 2:
            err = OSError("sharing violation")
            err.winerror = 32  # type: ignore[attr-defined]
            raise err
        return real_replace(s, d)

    monkeypatch.setattr("story_media_orchestrator.atomic_io.os.replace", flaky_replace)
    monkeypatch.setattr("story_media_orchestrator.atomic_io.time.sleep", lambda _s: None)

    out = atomic_replace_with_retry(src, dst, max_attempts=4, base_delay=0.001)
    assert out == dst
    assert attempts["count"] == 3
    assert dst.read_bytes() == b"new-bytes"


def test_atomic_replace_exhaustion_reraises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "staging.tmp"
    dst = tmp_path / "target.tmp"
    src.write_text("payload", encoding="utf-8")
    attempts = {"count": 0}

    def always_locked(_s, _d):
        attempts["count"] += 1
        raise PermissionError(5, "permanently locked")

    monkeypatch.setattr("story_media_orchestrator.atomic_io.os.replace", always_locked)
    monkeypatch.setattr("story_media_orchestrator.atomic_io.time.sleep", lambda _s: None)

    with pytest.raises(PermissionError):
        atomic_replace_with_retry(src, dst, max_attempts=3, base_delay=0.001)
    assert attempts["count"] == 3


def test_atomic_replace_non_retryable_oserror_fails_fast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "missing.tmp"
    dst = tmp_path / "target.tmp"
    attempts = {"count": 0}

    def missing_replace(_s, _d):
        attempts["count"] += 1
        raise FileNotFoundError(2, "No such file")

    monkeypatch.setattr("story_media_orchestrator.atomic_io.os.replace", missing_replace)

    with pytest.raises(FileNotFoundError):
        atomic_replace_with_retry(src, dst, max_attempts=5, base_delay=0.001)
    assert attempts["count"] == 1


def test_atomic_write_helpers_cleanup_temp_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text_target = tmp_path / "sub" / "hello.txt"
    atomic_write_text(text_target, "你好世界")
    assert text_target.read_text(encoding="utf-8") == "你好世界"

    bytes_target = tmp_path / "sub" / "data.bin"
    atomic_write_bytes(bytes_target, b"\x00\x01\x02")
    assert bytes_target.read_bytes() == b"\x00\x01\x02"

    json_target = tmp_path / "sub" / "meta.json"
    atomic_write_json(json_target, {"ok": True, "title": "薪火纪"})
    assert json.loads(json_target.read_text(encoding="utf-8")) == {"ok": True, "title": "薪火纪"}

    assert sorted(p.name for p in (tmp_path / "sub").iterdir()) == ["data.bin", "hello.txt", "meta.json"]

    def fail_replace(_s, _d):
        raise PermissionError(5, "locked")

    monkeypatch.setattr("story_media_orchestrator.atomic_io.os.replace", fail_replace)
    monkeypatch.setattr("story_media_orchestrator.atomic_io.time.sleep", lambda _s: None)
    with pytest.raises(PermissionError):
        atomic_write_text(tmp_path / "sub" / "failed.txt", "should-clean", max_attempts=2, base_delay=0.001)

    assert sorted(p.name for p in (tmp_path / "sub").iterdir()) == ["data.bin", "hello.txt", "meta.json"]


def test_doctor_graceful_degradation_when_git_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_repo = tmp_path / "fake_repo"
    (fake_repo / ".git").mkdir(parents=True)

    def missing_git(*_args, **_kwargs):
        raise FileNotFoundError(2, "git executable not found")

    monkeypatch.setattr("story_media_orchestrator.doctor.subprocess.run", missing_git)
    real_which = shutil.which
    fake_shutil = types.SimpleNamespace(which=lambda name, *a, **k: None if name == "git" else real_which(name, *a, **k))
    # Patch only doctor's module-level reference, not the global shutil module.
    monkeypatch.setattr("story_media_orchestrator.doctor.shutil", fake_shutil)

    report = run_preflight_doctor(probe_network=False, repo_roots={"repo": fake_repo})
    assert report["schema"] == "orchestrator-doctor/v1"
    assert report["closed_source_safe"] is False
    git_locks = report["checks"]["closed_source_git_locks"]
    assert git_locks["git_available"] is False
    assert git_locks["repositories"]["repo"]["git_available"] is False
    assert report["checks"]["local_toolchain"]["git_available"] is False
    assert any("git" in w.lower() for w in report["warnings"])
