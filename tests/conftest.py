"""Shared pytest configuration: turn missing *optional* sibling repositories into explicit skips.

Tests that exercise the bridge to sibling repos (``story-video-agent``, ``story-image-agent``) used to
fail with ``ModuleNotFoundError`` on machines where those repos are not checked out, which made real
regressions indistinguishable from a missing environment. Such failures are now reported as skips,
but only when the sibling module is genuinely unavailable *and* its root env var is unset; if the env
var points somewhere, the original error is surfaced so misconfiguration is not hidden.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_local_critic_credentials(monkeypatch):
    """Never resolve live Windows credentials in tests or their subprocesses."""
    monkeypatch.setenv("STORY_CRITIC_PROFILE", "env")


_SIBLING_MODULE_ENV = {
    "story_video_agent": "STORY_VIDEO_AGENT_ROOT",
    "story_image_agent": "STORY_IMAGE_AGENT_ROOT",
}


def _sibling_module_missing(root_module: str) -> bool:
    env_var = _SIBLING_MODULE_ENV.get(root_module)
    env_val = os.environ.get(env_var, "").strip() if env_var else ""
    # cli.py seeds these env vars at import time even when the resolved directory does not exist,
    # so only an env var that points to a real directory counts as "configured".
    if env_val and Path(env_val).is_dir():
        return False
    try:
        return importlib.util.find_spec(root_module) is None
    except (ImportError, ValueError):
        return True


def sibling_repo_dirs_present() -> bool:
    """True when every sibling repository root used by UI defaults / local-stack scripts exists."""
    try:
        from story_media_orchestrator.ui import DEFAULTS
    except Exception:
        return False
    keys = ("STORY_CAMPAIGN_ROOT", "STORY_IMAGE_AGENT_ROOT", "STORY_VIDEO_AGENT_ROOT")
    paths = [os.environ.get(k) or DEFAULTS.get(k) for k in keys]
    return all(p and Path(str(p)).is_dir() for p in paths)


def git_available() -> bool:
    return shutil.which("git") is not None


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "requires_sibling_repos: needs sibling repositories (story-video-agent / story-image-agent / campaign) checked out",
    )
    config.addinivalue_line("markers", "requires_git: needs a git executable on PATH")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    siblings_ok = sibling_repo_dirs_present()
    git_ok = git_available()
    for item in items:
        if item.get_closest_marker("requires_sibling_repos") and not siblings_ok:
            item.add_marker(pytest.mark.skip(reason="sibling repositories not checked out on this machine"))
        if item.get_closest_marker("requires_git") and not git_ok:
            item.add_marker(pytest.mark.skip(reason="git executable not found on PATH"))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item):
    try:
        return (yield)
    except ModuleNotFoundError as exc:
        root = (exc.name or "").split(".")[0]
        if root in _SIBLING_MODULE_ENV and _sibling_module_missing(root):
            pytest.skip(f"requires optional sibling module {root!r} (not installed / {_SIBLING_MODULE_ENV[root]} unset)")
        raise
