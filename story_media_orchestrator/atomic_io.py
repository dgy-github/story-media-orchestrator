"""Retry-safe atomic file replacement and write helpers for Windows/POSIX filesystems."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable
import uuid

_TRANSIENT_WINERRORS = frozenset({5, 32, 33})  # Access Denied, Sharing Violation, Lock Violation


def _is_retryable_replace_error(exc: BaseException) -> bool:
    """Return True for transient permission/sharing-lock errors during atomic replace."""
    return isinstance(exc, PermissionError) or (
        isinstance(exc, OSError) and getattr(exc, "winerror", None) in _TRANSIENT_WINERRORS
    )


def atomic_replace_with_retry(
    src: str | os.PathLike[str],
    dst: str | os.PathLike[str],
    *,
    max_attempts: int = 8,
    base_delay: float = 0.05,
    max_delay: float = 0.5,
) -> Path:
    """Atomically replace ``dst`` with ``src``, retrying transient Windows lock/permission errors."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    src_path = Path(src)
    dst_path = Path(dst)
    for attempt in range(1, max_attempts + 1):
        try:
            os.replace(src_path, dst_path)
            return dst_path
        except OSError as exc:
            if not _is_retryable_replace_error(exc) or attempt >= max_attempts:
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            if delay > 0:
                time.sleep(delay)
    return dst_path


def _unique_temp_path(target: Path, suffix: str) -> Path:
    return target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}{suffix}")


def atomic_write_text(
    target: str | os.PathLike[str],
    text: str,
    *,
    encoding: str = "utf-8",
    suffix: str = ".tmp",
    max_attempts: int = 8,
    base_delay: float = 0.05,
) -> Path:
    """Write text to a unique staging file and atomically replace ``target``."""
    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_temp_path(target_path, suffix)
    try:
        tmp.write_text(text, encoding=encoding)
        return atomic_replace_with_retry(
            tmp,
            target_path,
            max_attempts=max_attempts,
            base_delay=base_delay,
        )
    finally:
        tmp.unlink(missing_ok=True)


def atomic_write_bytes(
    target: str | os.PathLike[str],
    data: bytes,
    *,
    suffix: str = ".tmp",
    max_attempts: int = 8,
    base_delay: float = 0.05,
    fsync: bool = True,
    validate: Callable[[Path], None] | None = None,
) -> Path:
    """Write bytes to a unique staging file, fsync, optionally validate, and atomically replace ``target``."""
    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_temp_path(target_path, suffix)
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            if fsync:
                os.fsync(handle.fileno())
        if validate is not None:
            validate(tmp)
        return atomic_replace_with_retry(
            tmp,
            target_path,
            max_attempts=max_attempts,
            base_delay=base_delay,
        )
    finally:
        tmp.unlink(missing_ok=True)


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_copy_file(
    src: str | os.PathLike[str],
    dst: str | os.PathLike[str],
    *,
    verify_sha256: bool = True,
    fsync: bool = True,
    suffix: str = ".tmp",
    max_attempts: int = 8,
    base_delay: float = 0.05,
) -> Path:
    """Copy ``src`` via unique staging file, fsync, verify SHA-256, and atomically replace ``dst``."""
    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists() and src_path.resolve() == dst_path.resolve():
        return dst_path
    src_sha = _file_sha256(src_path) if verify_sha256 else None
    tmp = _unique_temp_path(dst_path, suffix)
    try:
        with src_path.open("rb") as r_handle, tmp.open("wb") as w_handle:
            shutil.copyfileobj(r_handle, w_handle, length=1024 * 1024)
            w_handle.flush()
            if fsync:
                os.fsync(w_handle.fileno())
        if src_sha is not None and _file_sha256(tmp) != src_sha:
            raise OSError(f"checksum mismatch copying {src_path} to {dst_path}")
        return atomic_replace_with_retry(
            tmp,
            dst_path,
            max_attempts=max_attempts,
            base_delay=base_delay,
        )
    finally:
        tmp.unlink(missing_ok=True)


def atomic_write_json(
    target: str | os.PathLike[str],
    payload: Any,
    *,
    ensure_ascii: bool = False,
    indent: int = 2,
    max_attempts: int = 8,
    base_delay: float = 0.05,
) -> Path:
    """Serialize ``payload`` to JSON and atomically replace ``target``."""
    return atomic_write_text(
        target,
        json.dumps(payload, ensure_ascii=ensure_ascii, indent=indent),
        encoding="utf-8",
        max_attempts=max_attempts,
        base_delay=base_delay,
    )
