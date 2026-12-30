"""Per-minute budget ledger and circuit breaker for cost-aware pipeline rework."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any
from uuid import uuid4

from .manifest import ProjectManifest

_LEDGER_LOCKS_GUARD = threading.Lock()
_LEDGER_LOCKS: dict[str, threading.RLock] = {}


def _root_ledger_lock(root: str | Path) -> threading.RLock:
    """Return a per-project-root reentrant lock serializing ledger/manifest writes."""
    key = str(Path(root).resolve())
    with _LEDGER_LOCKS_GUARD:
        lock = _LEDGER_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _LEDGER_LOCKS[key] = lock
        return lock

DEFAULT_UNIT_COSTS_CNY: dict[str, float] = {
    "image:local": 0.0,
    "image:codex": 0.0,
    "image:dashscope": 0.14,
    "tts:silent": 0.0,
    "tts:windows": 0.0,
    "tts:edge": 0.0,
    "tts:cosyvoice": 0.05,
    "lipsync:off": 0.0,
    "lipsync:http": 0.15,
    "lipsync:comfyui": 0.12,
    "lipsync:command": 0.0,
    "lipsync:musetalk_ssh": 0.0,  # existing rented GPU, no per-request fee
    "video:preview": 0.0,
    "video:comfy_i2v": 0.35,
    "video:comfy_fl2v": 0.45,
    "video:comfy_t2v": 0.35,
    "video:t2v": 0.60,
    "video:i2v_fast": 0.70,
    "video:kf2v": 0.85,
    "video:r2v": 1.80,
    "video:i2v_quality": 2.80,
}

SUBSCRIPTION_RENTED_ZERO_COST_KEYS: frozenset[str] = frozenset(
    {
        "image:codex",
        "video:comfy_i2v",
        "video:comfy_fl2v",
        "video:comfy_t2v",
        "video:comfyui",
        "lipsync:comfyui",
        "tts:edge",
        "tts:windows",
    }
)


def resolve_billing_mode(manifest: ProjectManifest | None = None) -> str:
    """Resolve effective billing mode ('metered' or 'subscription_rented')."""
    raw_mode = ""
    if manifest is not None and isinstance(getattr(manifest, "supervisor_policy", None), dict):
        val = manifest.supervisor_policy.get("billing_mode")
        if val is not None and str(val).strip():
            raw_mode = str(val).strip()
    if not raw_mode:
        raw_mode = os.environ.get("STORY_BILLING_MODE", "").strip()
    if raw_mode.lower() in {"subscription_rented", "rented", "subscription", "flat_rate"}:
        return "subscription_rented"
    return "metered"

_STAGE_DEFAULTS: dict[str, str] = {
    "image": "image:dashscope",
    "tts": "tts:cosyvoice",
    "audio": "tts:cosyvoice",
    "lipsync": "lipsync:http",
    "video": "video:i2v_fast",
}


class BudgetExceededError(RuntimeError):
    """Raised when a planned rework exceeds per-call or project per-minute budget ceiling."""


def _env_unit_costs() -> dict[str, float]:
    rates: dict[str, float] = {}
    raw_json = os.environ.get("STORY_MEDIA_UNIT_COSTS_JSON", "").strip()
    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                for k, v in parsed.items():
                    try:
                        rates[str(k).strip().lower()] = max(0.0, float(v))
                    except (TypeError, ValueError):
                        continue
        except (ValueError, TypeError):
            pass

    known_env_map = {f"STORY_COST_{k.replace(':', '_').upper()}": k for k in DEFAULT_UNIT_COSTS_CNY}
    for env_key, env_val in os.environ.items():
        if not env_key.startswith("STORY_COST_") or not str(env_val).strip():
            continue
        try:
            cost_val = max(0.0, float(env_val))
        except ValueError:
            continue
        if env_key in known_env_map:
            rates[known_env_map[env_key]] = cost_val
        else:
            suffix = env_key[len("STORY_COST_") :].lower()
            if "_" in suffix:
                stage_part, route_part = suffix.split("_", 1)
                rates[f"{stage_part}:{route_part}"] = cost_val
    return rates


def estimate_operation_cost_detail(
    stage: str,
    provider_or_route: str,
    *,
    count: int = 1,
    manifest: ProjectManifest | None = None,
) -> tuple[float | None, str]:
    """Estimate (cost_cny, cost_status) where unpriced metered/external calls explicitly mark 'unknown'."""
    norm_stage = (stage or "").strip().lower()
    norm_route = (provider_or_route or "").strip().lower()
    if norm_route in {"comfyui", "comfy"} and norm_stage in {"video", "candidate_video"}:
        norm_route = "comfy_i2v"
    key = norm_route if ":" in norm_route else f"{norm_stage}:{norm_route}"

    custom_rates = {}
    if manifest is not None and isinstance(manifest.supervisor_policy, dict):
        raw_rates = manifest.supervisor_policy.get("unit_costs_cny")
        if isinstance(raw_rates, dict):
            custom_rates = {str(k).lower(): float(v) for k, v in raw_rates.items()}

    env_rates = _env_unit_costs()
    # Allow matching generic role key e.g. critic:tiebreaker even when route includes model suffix critic:tiebreaker:gpt-6.1-sol
    route_parts = norm_route.split(":")
    short_role_key = ":".join(route_parts[:2]) if len(route_parts) >= 2 else ""

    unit: float | None = None
    if key in custom_rates:
        unit = custom_rates[key]
    elif norm_route in custom_rates:
        unit = custom_rates[norm_route]
    elif short_role_key and short_role_key in custom_rates:
        unit = custom_rates[short_role_key]
    elif key in env_rates:
        unit = env_rates[key]
    elif norm_route in env_rates:
        unit = env_rates[norm_route]
    elif short_role_key and short_role_key in env_rates:
        unit = env_rates[short_role_key]
    elif (
        resolve_billing_mode(manifest) == "subscription_rented"
        and (key in SUBSCRIPTION_RENTED_ZERO_COST_KEYS or norm_route in SUBSCRIPTION_RENTED_ZERO_COST_KEYS)
    ):
        unit = 0.0
    elif key in DEFAULT_UNIT_COSTS_CNY:
        unit = DEFAULT_UNIT_COSTS_CNY[key]
    elif norm_stage.startswith(("critic", "arbitrat", "episode.")) or norm_route.startswith(("critic:", "arbitrat", "episode:")):
        return None, "unknown"
    else:
        fallback_key = _STAGE_DEFAULTS.get(norm_stage, "")
        if fallback_key in DEFAULT_UNIT_COSTS_CNY:
            unit = DEFAULT_UNIT_COSTS_CNY[fallback_key]
        else:
            return None, "unknown"

    return round(max(0.0, float(unit)) * max(1, int(count)), 4), "known"


def estimate_operation_cost(
    stage: str,
    provider_or_route: str,
    *,
    count: int = 1,
    manifest: ProjectManifest | None = None,
) -> float:
    """Estimate CNY cost for generating or reworking a shot artifact."""
    val, _ = estimate_operation_cost_detail(stage, provider_or_route, count=count, manifest=manifest)
    return 0.0 if val is None else val


def effective_project_budget_cny(manifest: ProjectManifest) -> float:
    """Compute effective project spend ceiling in CNY from budget_limit_cny (CNY/min) and duration."""
    policy = manifest.supervisor_policy if isinstance(manifest.supervisor_policy, dict) else {}
    if policy.get("hard_cap_cny") is not None:
        return round(max(0.0, float(policy["hard_cap_cny"])), 4)
    total_sec = sum(max(0.5, float(getattr(s, "duration", 3.0) or 3.0)) for s in manifest.shots)
    if total_sec <= 0.0:
        total_sec = 12.0
    minutes_floor = max(total_sec / 60.0, 0.20)
    limit_per_min = max(0.0, float(getattr(manifest, "budget_limit_cny", 100.0) or 100.0))
    return round(limit_per_min * minutes_floor, 4)


def _ensure_ledger_dict(manifest: ProjectManifest) -> dict[str, Any]:
    ledger = manifest.cost_ledger if isinstance(manifest.cost_ledger, dict) else {}
    if not isinstance(ledger.get("entries"), list):
        ledger["entries"] = []
    if not isinstance(ledger.get("events"), list):
        ledger["events"] = []
    manifest.cost_ledger = ledger
    return ledger


def _sync_ledger_totals(manifest: ProjectManifest) -> dict[str, Any]:
    ledger = _ensure_ledger_dict(manifest)
    summary = summarize_cost_ledger(manifest)
    ledger["spent_cny"] = summary["spent_cny"]
    ledger["known_spent_cny"] = summary["known_spent_cny"]
    ledger["total_cost_cny"] = summary["total_cost_cny"]
    ledger["rework_spent_cny"] = summary["rework_spent_cny"]
    ledger["cny_per_minute"] = summary["cny_per_minute"]
    ledger["effective_ceiling_cny"] = summary["effective_ceiling_cny"]
    ledger["cost_status"] = summary["cost_status"]
    ledger["unknown_cost_calls"] = summary["unknown_cost_calls"]
    ledger["unknown_cost_stages"] = summary["unknown_cost_stages"]
    ledger["by_stage"] = summary["by_stage"]
    return summary


def append_cost_event_log(
    root: str | Path,
    *,
    job_id: str,
    attempt_id: str,
    shot_id: str,
    stage: str,
    provider_or_route: str,
    status: str,
    billing_mode: str = "metered",
    cost_cny: float | None = None,
    cost_status: str = "unknown",
    reason: str = "pipeline",
    round_index: int = 0,
    source_root: str | None = None,
) -> dict[str, Any]:
    """Append an immutable cost/telemetry event directly to .flywheel/cost_events.jsonl without mutating project.json."""
    clean_status = str(status or "uncertain").strip().lower()
    if clean_status not in {"done", "uncertain", "failed"}:
        clean_status = "uncertain"
    clean_cost_status = "unknown" if (cost_status == "unknown" or cost_cny is None) else "known"
    normalized_cost = None if clean_cost_status == "unknown" else round(max(0.0, float(cost_cny)), 4)
    event = {
        "event_id": uuid4().hex,
        "job_id": str(job_id or attempt_id),
        "attempt_id": str(attempt_id),
        "shot_id": str(shot_id),
        "stage": str(stage),
        "provider_or_route": str(provider_or_route),
        "status": clean_status,
        "billing_mode": str(billing_mode or "metered"),
        "cost_cny": normalized_cost,
        "cost_status": clean_cost_status,
        "reason": str(reason or "pipeline"),
        "round_index": max(0, int(round_index)),
        **({"source_root": str(source_root)} if source_root else {}),
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    events_log = Path(root) / ".flywheel" / "cost_events.jsonl"
    with _root_ledger_lock(root):
        events_log.parent.mkdir(parents=True, exist_ok=True)
        with events_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
    return event


def append_ledger_event(
    manifest: ProjectManifest,
    *,
    job_id: str,
    attempt_id: str,
    shot_id: str,
    stage: str,
    provider_or_route: str,
    status: str,
    billing_mode: str | None = None,
    cost_cny: float | None = None,
    cost_status: str = "known",
    reason: str = "pipeline",
    round_index: int = 0,
    source_root: str | None = None,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Append an immutable cost/telemetry event into manifest.cost_ledger['events'] (and optional JSONL log)."""
    ledger = _ensure_ledger_dict(manifest)
    clean_status = str(status or "uncertain").strip().lower()
    if clean_status not in {"done", "uncertain", "failed"}:
        clean_status = "uncertain"
    clean_cost_status = "unknown" if (cost_status == "unknown" or cost_cny is None) else "known"
    normalized_cost = None if clean_cost_status == "unknown" else round(max(0.0, float(cost_cny)), 4)
    event = {
        "event_id": uuid4().hex,
        "job_id": str(job_id or attempt_id),
        "attempt_id": str(attempt_id),
        "shot_id": str(shot_id),
        "stage": str(stage),
        "provider_or_route": str(provider_or_route),
        "status": clean_status,
        "billing_mode": str(billing_mode or resolve_billing_mode(manifest)),
        "cost_cny": normalized_cost,
        "cost_status": clean_cost_status,
        "reason": str(reason or "pipeline"),
        "round_index": max(0, int(round_index)),
        **({"source_root": str(source_root)} if source_root else {}),
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    ledger["events"].append(event)
    _sync_ledger_totals(manifest)
    if root is not None:
        try:
            events_log = Path(root) / ".flywheel" / "cost_events.jsonl"
            events_log.parent.mkdir(parents=True, exist_ok=True)
            with events_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        except OSError:
            pass
    return event


def record_cost_entry(
    manifest: ProjectManifest,
    *,
    shot_id: str,
    stage: str,
    provider_or_route: str,
    cost_cny: float | None,
    reason: str = "pipeline",
    round_index: int = 0,
    cost_status: str = "known",
    job_id: str | None = None,
    billing_mode: str | None = None,
) -> dict[str, Any]:
    """Append a spend record into manifest.cost_ledger and refresh summary totals."""
    ledger = _ensure_ledger_dict(manifest)
    clean_cost_status = "unknown" if (cost_status == "unknown" or cost_cny is None) else "known"
    entry: dict[str, Any] = {
        "shot_id": str(shot_id),
        "stage": str(stage),
        "provider_or_route": str(provider_or_route),
        "cost_cny": None if clean_cost_status == "unknown" else round(max(0.0, float(cost_cny)), 4),
        "cost_status": clean_cost_status,
        "billing_mode": str(billing_mode or resolve_billing_mode(manifest)),
        "reason": str(reason),
        "round_index": max(0, int(round_index)),
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    if job_id is not None:
        entry["job_id"] = str(job_id)
    ledger["entries"].append(entry)
    _sync_ledger_totals(manifest)
    return entry


def _canonical_records_from_ledger(ledger: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    """Derive current attempt states from append-only events when available, else fallback to legacy entries."""
    events = [e for e in (ledger.get("events") or []) if isinstance(e, dict)]
    if events:
        ordered_ids: list[str] = []
        latest_by_attempt: dict[str, dict[str, Any]] = {}
        for ev in events:
            aid = str(ev.get("attempt_id") or ev.get("event_id") or "")
            if aid not in latest_by_attempt:
                ordered_ids.append(aid)
            latest_by_attempt[aid] = ev
        return [latest_by_attempt[aid] for aid in ordered_ids], len(events)
    entries = [e for e in (ledger.get("entries") or []) if isinstance(e, dict)]
    return entries, len(events)


def _is_comfy_route(route: str) -> bool:
    r = str(route or "").strip().lower()
    return r.startswith("video:comfy") or r in {
        "comfyui",
        "comfy",
        "comfy_i2v",
        "comfy_fl2v",
        "comfy_t2v",
        "video:comfyui",
        "lipsync:comfyui",
    }


def _critic_role_from_record(rec: dict[str, Any]) -> str | None:
    st = str(rec.get("stage") or "").strip().lower()
    rt = str(rec.get("provider_or_route") or "").strip().lower()
    if not (
        st == "critic"
        or st.startswith("critic.")
        or st.startswith("episode.")
        or rt.startswith("critic:")
        or rt.startswith("episode:")
    ):
        return None
    for role in ("primary", "tiebreaker", "referee", "director"):
        if role in st or f":{role}" in rt:
            return role
    return "other"


def _is_episode_critic_record(rec: dict[str, Any]) -> bool:
    st = str(rec.get("stage") or "").strip().lower()
    rt = str(rec.get("provider_or_route") or "").strip().lower()
    return st.startswith("episode.") or rt.startswith("episode:")


def _collect_ledger_records(
    manifest: ProjectManifest,
    root: str | Path | None = None,
) -> tuple[list[dict[str, Any]], int, int]:
    """Merge manifest events, sidecar cost_events.jsonl, and read-only SQLite episode.* rows."""
    ledger = manifest.cost_ledger if isinstance(manifest.cost_ledger, dict) else {}
    eff_root_raw = root if root is not None else getattr(manifest, "_project_root", None)
    eff_root = Path(eff_root_raw) if eff_root_raw is not None else None

    merged_events: list[dict[str, Any]] = []
    seen_event_ids: set[str] = set()
    for ev in ledger.get("events") or []:
        if not isinstance(ev, dict):
            continue
        eid = str(ev.get("event_id") or "")
        if eid and eid in seen_event_ids:
            continue
        if eid:
            seen_event_ids.add(eid)
        merged_events.append(ev)

    if eff_root is not None:
        events_log = eff_root / ".flywheel" / "cost_events.jsonl"
        if events_log.is_file():
            try:
                for line in events_log.read_text(encoding="utf-8", errors="ignore").splitlines():
                    text = line.strip()
                    if not text:
                        continue
                    try:
                        ev = json.loads(text)
                    except (ValueError, TypeError):
                        continue
                    if not isinstance(ev, dict):
                        continue
                    eid = str(ev.get("event_id") or "")
                    if eid and eid in seen_event_ids:
                        continue
                    if eid:
                        seen_event_ids.add(eid)
                    merged_events.append(ev)
            except OSError:
                pass

    if merged_events:
        ordered_ids: list[str] = []
        latest_by_attempt: dict[str, dict[str, Any]] = {}
        for ev in merged_events:
            aid = str(ev.get("attempt_id") or ev.get("event_id") or "")
            if aid not in latest_by_attempt:
                ordered_ids.append(aid)
            latest_by_attempt[aid] = ev
        records = [latest_by_attempt[aid] for aid in ordered_ids]
        event_count = len(merged_events)
    else:
        records = [e for e in (ledger.get("entries") or []) if isinstance(e, dict)]
        event_count = 0

    reconciled_episode_calls = 0
    if eff_root is not None:
        db_path = eff_root / ".flywheel" / "production.sqlite3"
        if db_path.is_file():
            existing_job_ids = {str(r.get("job_id") or "") for r in records if r.get("job_id")}
            bmode = resolve_billing_mode(manifest)
            con: sqlite3.Connection | None = None
            try:
                db_uri = db_path.resolve().as_uri() + "?mode=ro"
                con = sqlite3.connect(db_uri, uri=True, timeout=5.0)
                rows = con.execute(
                    "SELECT id, stage, subject, state FROM jobs "
                    "WHERE stage IN ('episode.primary', 'episode.tiebreaker', 'episode.referee', 'episode.director') "
                    "ORDER BY rowid"
                ).fetchall()
                for jid, jstage, jsubj, jstate in rows:
                    jid_s = str(jid or "")
                    if not jid_s or jid_s in existing_job_ids:
                        continue
                    role = str(jstage).split(".", 1)[1] if "." in str(jstage) else "other"
                    model = ""
                    vote_meta = eff_root / ".flywheel" / "episode-votes" / f"{jid_s}.json"
                    if vote_meta.is_file():
                        try:
                            meta_doc = json.loads(vote_meta.read_text(encoding="utf-8-sig"))
                            model = str(meta_doc.get("model") or "").strip()
                        except (OSError, ValueError, TypeError):
                            model = ""
                    route = f"episode:{role}:{model}" if model else f"episode:{role}"
                    norm_state = str(jstate or "").strip().lower()
                    rec_state = "done" if norm_state == "done" else ("failed" if norm_state == "failed" else "uncertain")
                    records.append(
                        {
                            "job_id": jid_s,
                            "attempt_id": jid_s,
                            "shot_id": str(jsubj or "episode"),
                            "stage": str(jstage),
                            "provider_or_route": route,
                            "status": rec_state,
                            "billing_mode": bmode,
                            "cost_cny": None,
                            "cost_status": "unknown",
                            "reason": "episode_review_sqlite_reconcile",
                            "round_index": 0,
                        }
                    )
                    existing_job_ids.add(jid_s)
                    reconciled_episode_calls += 1
            except (sqlite3.Error, OSError, ValueError):
                pass
            finally:
                if con is not None:
                    try:
                        con.close()
                    except sqlite3.Error:
                        pass

    return records, event_count, reconciled_episode_calls


def summarize_cost_ledger(manifest: ProjectManifest, root: str | Path | None = None) -> dict[str, Any]:
    """Aggregate spend and call telemetry from append-only events (with legacy fallback and read-only SQLite reconciliation)."""
    records, event_count, reconciled_episode_calls = _collect_ledger_records(manifest, root)
    by_stage_known: dict[str, float] = {}
    by_shot_known: dict[str, float] = {}
    by_stage_calls: dict[str, int] = {}
    by_stage_cost_status: dict[str, str] = {}
    by_shot_cost_status: dict[str, str] = {}
    by_status: dict[str, int] = {"done": 0, "uncertain": 0, "failed": 0}
    critic_calls_by_role: dict[str, int] = {"primary": 0, "tiebreaker": 0, "referee": 0}
    spent_cny = 0.0
    rework_spent_cny = 0.0
    unknown_cost_calls = 0
    rented_zero_cost_calls = 0
    metered_priced_calls = 0

    for item in records:
        raw_cost = item.get("cost_cny")
        cstatus = str(item.get("cost_status") or ("unknown" if raw_cost is None else "known")).lower()
        cost = 0.0 if (raw_cost is None or cstatus == "unknown") else float(raw_cost)
        stage = str(item.get("stage") or "unknown")
        shot_id = str(item.get("shot_id") or "project")
        reason = str(item.get("reason") or "pipeline")
        rec_bmode = str(item.get("billing_mode") or "metered").lower()
        rec_status = str(item.get("status") or "").strip().lower()
        if not rec_status:
            rec_status = "done" if item.get("receipt") == "returned" else str(item.get("receipt") or "done").lower()
        if rec_status == "returned":
            rec_status = "done"
        by_status[rec_status] = by_status.get(rec_status, 0) + 1
        by_stage_calls[stage] = by_stage_calls.get(stage, 0) + 1
        if cstatus == "unknown":
            unknown_cost_calls += 1
            by_stage_cost_status[stage] = "unknown"
            by_shot_cost_status[shot_id] = "unknown"
        else:
            by_stage_cost_status.setdefault(stage, "known")
            by_shot_cost_status.setdefault(shot_id, "known")
            if rec_bmode == "subscription_rented" and cost == 0.0:
                rented_zero_cost_calls += 1
            elif cost > 0.0:
                metered_priced_calls += 1
        spent_cny += cost
        if reason != "pipeline" or int(item.get("round_index") or 0) > 0:
            rework_spent_cny += cost
        by_stage_known[stage] = round(by_stage_known.get(stage, 0.0) + cost, 4)
        by_shot_known[shot_id] = round(by_shot_known.get(shot_id, 0.0) + cost, 4)
        c_role = _critic_role_from_record(item)
        if c_role is not None:
            critic_calls_by_role[c_role] = critic_calls_by_role.get(c_role, 0) + 1

    by_stage: dict[str, float | str] = {
        st: ("unknown" if by_stage_cost_status.get(st) == "unknown" else val)
        for st, val in by_stage_known.items()
    }
    by_shot: dict[str, float | str] = {
        sid: ("unknown" if by_shot_cost_status.get(sid) == "unknown" else val)
        for sid, val in by_shot_known.items()
    }

    spent_cny = round(spent_cny, 4)
    rework_spent_cny = round(rework_spent_cny, 4)
    total_sec = sum(max(0.5, float(getattr(s, "duration", 3.0) or 3.0)) for s in manifest.shots) or 12.0
    minutes_actual = max(total_sec / 60.0, 1.0 / 60.0)
    cny_per_minute = round(spent_cny / minutes_actual, 2)
    budget_limit = round(float(getattr(manifest, "budget_limit_cny", 100.0) or 100.0), 2)
    ceiling_cny = effective_project_budget_cny(manifest)
    remaining_cny = round(max(0.0, ceiling_cny - spent_cny), 4)

    if remaining_cny >= 2.8:
        recommended_max_tier = "i2v_quality"
    elif remaining_cny >= 0.7:
        recommended_max_tier = "i2v_fast"
    elif remaining_cny >= 0.14:
        recommended_max_tier = "image_only"
    else:
        recommended_max_tier = "preview_25d_only"

    image_calls = sum(1 for item in records if str(item.get("stage") or "").lower() == "image")
    codex_calls = sum(
        1
        for item in records
        if str(item.get("provider_or_route") or "").strip().lower() == "image:codex"
    )
    video_calls = sum(
        1 for item in records if str(item.get("stage") or "").lower() in {"video", "candidate_video"}
    )
    comfy_calls = sum(
        1
        for item in records
        if _is_comfy_route(str(item.get("provider_or_route") or ""))
    )
    critic_calls = sum(1 for item in records if _critic_role_from_record(item) is not None)
    episode_critic_calls = sum(1 for item in records if _is_episode_critic_record(item))
    retake_calls = sum(
        1
        for item in records
        if str(item.get("reason") or "").startswith("candidate_rework")
        or str(item.get("stage") or "").lower() == "candidate_video"
    )
    uncertain_calls = sum(
        1
        for item in records
        if (str(item.get("status") or "").lower() == "uncertain" or item.get("receipt") == "uncertain")
    )
    billing_mode = resolve_billing_mode(manifest)
    cost_status = "unknown" if unknown_cost_calls > 0 else "known"
    unknown_cost_stages = sorted(st for st, cs in by_stage_cost_status.items() if cs == "unknown")
    return {
        "schema": "cost-ledger/v1",
        "spent_cny": spent_cny,
        "known_spent_cny": spent_cny,
        "total_cost_cny": "unknown" if cost_status == "unknown" else spent_cny,
        "cost_status": cost_status,
        "unknown_cost_calls": unknown_cost_calls,
        "unknown_cost_stages": unknown_cost_stages,
        "rework_spent_cny": rework_spent_cny,
        "estimated_duration_seconds": round(total_sec, 2),
        "cny_per_minute": cny_per_minute,
        "known_cny_per_minute": cny_per_minute,
        "total_cny_per_minute": "unknown" if cost_status == "unknown" else cny_per_minute,
        "budget_limit_cny": budget_limit,
        "effective_ceiling_cny": ceiling_cny,
        "remaining_ceiling_cny": remaining_cny,
        "within_target": cny_per_minute <= budget_limit and spent_cny <= ceiling_cny + 1e-6,
        "by_stage": by_stage,
        "by_stage_known_cny": by_stage_known,
        "by_shot": by_shot,
        "by_shot_known_cny": by_shot_known,
        "by_stage_calls": by_stage_calls,
        "by_stage_cost_status": by_stage_cost_status,
        "by_shot_cost_status": by_shot_cost_status,
        "billing_breakdown": {
            "subscription_rented_zero_cost_calls": rented_zero_cost_calls,
            "metered_priced_calls": metered_priced_calls,
            "metered_unknown_cost_calls": unknown_cost_calls,
        },
        "by_status": by_status,
        "entry_count": len(records),
        "event_count": event_count,
        "image_calls": image_calls,
        "video_calls": video_calls,
        "comfyui_calls": comfy_calls,
        "uncertain_calls": uncertain_calls,
        "critic_calls": critic_calls,
        "episode_critic_calls": episode_critic_calls,
        "reconciled_episode_calls": reconciled_episode_calls,
        "critic_calls_by_role": critic_calls_by_role,
        "retake_calls": retake_calls,
        "recommended_max_tier": recommended_max_tier,
        "execution_strategy": getattr(manifest, "execution_strategy", "interleaved"),
        "billing_mode": billing_mode,
        "codex_quota_telemetry": {
            "image_calls": codex_calls,
            "estimated_quota_burn": codex_calls,
        },
        "rented_server_telemetry": {
            "comfyui_calls": comfy_calls,
            "codex_image_calls": codex_calls,
            "total_calls": len(records),
        },
    }


def check_rework_budget(
    manifest: ProjectManifest,
    estimated_cost_cny: float,
    *,
    max_cost_cny: float | None = None,
) -> dict[str, Any]:
    """Fail closed when rework would breach per-call max_cost_cny or project ceiling."""
    cost = round(max(0.0, float(estimated_cost_cny)), 4)
    summary = summarize_cost_ledger(manifest)
    if cost <= 0.0:
        return {
            "allowed": True,
            "estimated_cost_cny": 0.0,
            "remaining_before_cny": summary["remaining_ceiling_cny"],
            "remaining_after_cny": summary["remaining_ceiling_cny"],
        }

    if max_cost_cny is not None and cost > float(max_cost_cny) + 1e-6:
        raise BudgetExceededError(
            f"planned rework cost {cost:.2f} CNY exceeds per-call limit {float(max_cost_cny):.2f} CNY; "
            f"consider fallback_25d_motion (0.00 CNY), rewrite_image_prompt (0.14 CNY), or i2v_fast (0.70 CNY)"
        )

    ceiling = summary["effective_ceiling_cny"]
    spent = summary["spent_cny"]
    if spent + cost > ceiling + 1e-6:
        raise BudgetExceededError(
            f"planned rework cost {cost:.2f} CNY exceeds remaining project budget "
            f"{summary['remaining_ceiling_cny']:.2f} CNY (spent={spent:.2f}, ceiling={ceiling:.2f}); "
            f"use fallback_25d_motion (0.00 CNY) or adjust budget_limit_cny"
        )

    return {
        "allowed": True,
        "estimated_cost_cny": cost,
        "remaining_before_cny": summary["remaining_ceiling_cny"],
        "remaining_after_cny": round(max(0.0, ceiling - (spent + cost)), 4),
    }


def check_and_record_cost(
    manifest: ProjectManifest,
    shot_id: str,
    stage: str,
    model: str,
    round_idx: int = 0,
    *,
    reason: str | None = None,
    max_cost_cny: float | None = None,
    save_path: str | Path | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Verify remaining budget before spending, halt to awaiting_agent_takeover if exceeded, else record entry."""
    cost_val, cost_status = estimate_operation_cost_detail(stage, model, manifest=manifest)
    if cost_val is not None and cost_val > 0:
        try:
            check_rework_budget(manifest, cost_val, max_cost_cny=max_cost_cny)
        except BudgetExceededError:
            manifest.status = "awaiting_agent_takeover"
            if save_path is not None:
                manifest.save(save_path)
            raise
    return record_cost_entry(
        manifest,
        shot_id=shot_id,
        stage=stage,
        provider_or_route=model,
        cost_cny=cost_val,
        cost_status=cost_status,
        reason=reason or ("rework" if round_idx > 0 else "pipeline"),
        round_index=round_idx,
        job_id=job_id,
    )


@contextmanager
def provider_attempt(
    manifest,
    root,
    shot_id,
    stage,
    route,
    *,
    parent=None,
    reason="pipeline",
    job_id=None,
    round_index=0,
):
    """Append immutable pre-dispatch ('uncertain') and terminal ('done'/'failed') ledger events."""
    path = Path(root) / "project.json"
    attempt_id = uuid4().hex
    effective_job_id = str(job_id or attempt_id)
    bmode = resolve_billing_mode(manifest)
    src_root = str(Path(root).resolve())
    owner_path = Path(parent) / "project.json" if parent else None
    with _root_ledger_lock(root):
        latest_pre = ProjectManifest.load(path) if path.is_file() else manifest
        if latest_pre is not manifest:
            latest_pre.budget_limit_cny = manifest.budget_limit_cny
            caller_policy = manifest.supervisor_policy if isinstance(manifest.supervisor_policy, dict) else {}
            if any(k in caller_policy for k in ("unit_costs_cny", "billing_mode", "hard_cap_cny")):
                merged_policy = dict(latest_pre.supervisor_policy) if isinstance(latest_pre.supervisor_policy, dict) else {}
                for k in ("unit_costs_cny", "billing_mode", "hard_cap_cny"):
                    if k in caller_policy:
                        merged_policy[k] = json.loads(json.dumps(caller_policy[k]))
                latest_pre.supervisor_policy = merged_policy
        try:
            entry = check_and_record_cost(
                latest_pre,
                shot_id,
                stage,
                route,
                round_idx=round_index,
                reason=reason,
                save_path=path,
                job_id=effective_job_id,
            )
        except BudgetExceededError:
            manifest.status = latest_pre.status
            raise
        entry.update(receipt="uncertain", status="uncertain", estimated=True, attempt_id=attempt_id, source_root=src_root)
        append_ledger_event(
            latest_pre,
            job_id=effective_job_id,
            attempt_id=attempt_id,
            shot_id=shot_id,
            stage=stage,
            provider_or_route=route,
            status="uncertain",
            billing_mode=bmode,
            cost_cny=entry["cost_cny"],
            cost_status=entry["cost_status"],
            reason=reason,
            round_index=round_index,
            source_root=src_root,
            root=root,
        )
        latest_pre.save(path)
        manifest.cost_ledger = json.loads(json.dumps(latest_pre.cost_ledger))
    if owner_path:
        with _root_ledger_lock(parent):
            owner = ProjectManifest.load(owner_path)
            if entry["cost_cny"] is not None and entry["cost_cny"] > 0:
                check_rework_budget(owner, entry["cost_cny"])
            mirrored = record_cost_entry(
                owner,
                shot_id=shot_id,
                stage=stage,
                provider_or_route=route,
                cost_cny=entry["cost_cny"],
                cost_status=entry["cost_status"],
                reason=reason,
                round_index=round_index,
                job_id=effective_job_id,
                billing_mode=bmode,
            )
            mirrored.update(entry)
            append_ledger_event(
                owner,
                job_id=effective_job_id,
                attempt_id=attempt_id,
                shot_id=shot_id,
                stage=stage,
                provider_or_route=route,
                status="uncertain",
                billing_mode=bmode,
                cost_cny=entry["cost_cny"],
                cost_status=entry["cost_status"],
                reason=reason,
                round_index=round_index,
                source_root=src_root,
                root=parent,
            )
            owner.save(owner_path)

    def _finalize_attempt(term_status: str, legacy_receipt: str) -> None:
        # A long provider call can outlive unrelated edits to the episode.
        for target_root, target in ((root, path), (parent, owner_path)):
            if target is None:
                continue
            with _root_ledger_lock(target_root):
                latest = ProjectManifest.load(target)
                append_ledger_event(
                    latest,
                    job_id=effective_job_id,
                    attempt_id=attempt_id,
                    shot_id=shot_id,
                    stage=stage,
                    provider_or_route=route,
                    status=term_status,
                    billing_mode=bmode,
                    cost_cny=entry["cost_cny"],
                    cost_status=entry["cost_status"],
                    reason=reason,
                    round_index=round_index,
                    source_root=src_root,
                    root=target_root,
                )
                for row in reversed(latest.cost_ledger.get("entries", [])):
                    if isinstance(row, dict) and row.get("attempt_id") == attempt_id:
                        row["receipt"] = legacy_receipt
                        row["status"] = term_status
                        break
                _sync_ledger_totals(latest)
                latest.save(target)
                if target == path:
                    manifest.cost_ledger = json.loads(json.dumps(latest.cost_ledger))
        entry["receipt"] = legacy_receipt
        entry["status"] = term_status

    try:
        from .production_jobs import NotSubmitted
    except ImportError:  # pragma: no cover - public minimal subset
        NotSubmitted = type("_FallbackNotSubmitted", (RuntimeError,), {})  # type: ignore[misc,assignment]

    try:
        yield
    except NotSubmitted:
        _finalize_attempt("failed", "failed")
        raise
    _finalize_attempt("done", "returned")
