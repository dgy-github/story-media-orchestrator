"""Blind whole-episode story review (strips engineering metadata to judge real narrative, motivation, dialogue, and pacing)."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Callable
from urllib import error as urllib_error, request as urllib_request

from .atomic_io import atomic_write_json
from .mandarin_phonetics import scan_tts_pronunciation_risks
from .manifest import ProjectManifest

_DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
_DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"

STORY_BLIND_REVIEW_SCHEMA = "story-blind-review/v1"

STORY_REVIEW_DIMENSIONS: tuple[str, ...] = (
    "hook_strength",
    "motivation_causality",
    "dialogue_naturalness",
    "pacing_and_escalation",
    "episode_arc_and_stinger",
    "show_dont_tell",
)

STORY_FAILURE_CODES: tuple[str, ...] = (
    "NONE",
    "PLOT_HOLE",
    "WEAK_MOTIVATION",
    "EXPOSITION_DUMP",
    "MISSING_HOOK",
    "PACING_COLLAPSE",
    "PASSIVE_PROTAGONIST",
    "STILTED_DIALOGUE",
    "WEAK_ENDING",
    "OTHER",
)

_EXPOSITION_PATTERNS = re.compile(
    r"(?:所谓|自古以来|按照天条|其实真相是|你有所不知|听好了这是|规矩就是|因果便是|本座乃是)"
)
_HOOK_SIGNAL_RE = re.compile(
    r"(危机|血|死|杀|抢|逃|追|断|碎|跪|拦|救|逼|骗|夺|火|警|砸|刺|劈|崩|塌|失踪|敲门|倒计时|哭|惊|！|\?|？)"
)
_CONCRETE_PHYSICAL_RE = re.compile(
    r"(推|拉|握|拔|劈|斩|递|塞|抬|转身|迈步|跪|倒|冲|挡|接|扔|捧|缝|倒水|点亮|挥|落|碎|裂|退|跃|扶|抱|伸手|攥紧|举起|放下|点头|摇头|闭眼|低头|抬眸)"
)


def extract_blind_story_script(manifest: ProjectManifest) -> dict[str, Any]:
    """Strip all engineering prompts/continuity/asset hashes, exposing only pure viewer-facing story beats."""
    bible = manifest.character_bible if isinstance(manifest.character_bible, dict) else {}
    cast_lines: list[str] = []
    for key, val in bible.items():
        if not isinstance(val, dict):
            continue
        name = str(val.get("name") or key).strip()
        role = str(val.get("role") or val.get("age_stage") or "").strip()
        if name:
            cast_lines.append(f"- {name}: {role}" if role else f"- {name}")

    pkg = manifest.story_package if isinstance(manifest.story_package, dict) else {}
    ep_title = str(pkg.get("episode_title") or pkg.get("title") or manifest.project_id or "").strip()
    shot_rows: list[dict[str, Any]] = []
    script_lines: list[str] = [
        f"剧名: {ep_title}",
        f"题材: {manifest.genre or 'general'}",
        f"总镜数: {len(manifest.shots)}",
    ]
    if cast_lines:
        script_lines.append("主要人物:\n" + "\n".join(cast_lines))
    script_lines.append("\n按顺序镜次流水（纯观众视角：仅画面事件 + 声音台词）:")

    total_dur = 0.0
    for idx, shot in enumerate(manifest.shots, start=1):
        ctx = shot.scene_context if isinstance(shot.scene_context, dict) else {}
        dur = float(shot.duration or ((int(ctx.get("frames") or 0)) / 24.0) or 3.5)
        total_dur += dur
        loc = str(ctx.get("location") or "").strip()
        shot_txt = str(shot.text or "").strip()
        vis_txt = str(ctx.get("visual_action") or "").strip()
        if shot_txt and vis_txt and vis_txt != shot_txt and vis_txt not in shot_txt:
            action = f"{shot_txt}（{vis_txt}）" if shot_txt not in vis_txt else vis_txt
        else:
            action = vis_txt or shot_txt
        # Keep pure event description; omit raw prompt engineering notes.
        dlg_parts: list[str] = []
        for item in shot.dialogue_lines or []:
            if isinstance(item, dict) and str(item.get("text") or "").strip():
                spk = str(item.get("speaker") or "角色").strip()
                txt = str(item["text"]).strip()
                dlg_parts.append(f"{spk}：「{txt}」")
        narration = str(shot.narration or "").strip()
        if narration:
            dlg_parts.append(f"旁白：「{narration}」")
        spoken = " / ".join(dlg_parts) if dlg_parts else "（无对白）"
        loc_tag = f" | 场景:{loc}" if loc else ""
        line_str = f"[{idx:02d} | {shot.id} | {dur:.1f}s{loc_tag}] 画面: {action} | 声音: {spoken}"
        script_lines.append(line_str)
        shot_rows.append(
            {
                "index": idx,
                "shot_id": shot.id,
                "duration_sec": round(dur, 2),
                "location": loc,
                "action": action,
                "spoken": dlg_parts,
                "narration": narration,
            }
        )

    blind_text = "\n".join(script_lines)
    story_sha256 = hashlib.sha256(blind_text.encode("utf-8")).hexdigest()
    return {
        "project_id": manifest.project_id,
        "title": ep_title,
        "genre": manifest.genre or "general",
        "shot_count": len(manifest.shots),
        "total_duration_sec": round(total_dur, 2),
        "story_sha256": story_sha256,
        "blind_script": blind_text,
        "shots": shot_rows,
    }


def audit_blind_story_structure(manifest: ProjectManifest) -> dict[str, Any]:
    """Deterministic structural narrative checks that catch talking-head bloat, exposition dumps, and weak hooks."""
    shots = list(manifest.shots or [])
    findings: list[dict[str, Any]] = []

    # 1) Talking-head streak: >= 4 consecutive dialogue shots without physical action/reaction breath
    streak_ids: list[str] = []
    for sh in shots:
        has_spoken = bool(
            [d for d in (sh.dialogue_lines or []) if isinstance(d, dict) and str(d.get("text") or "").strip()]
        )
        ctx = sh.scene_context if isinstance(sh.scene_context, dict) else {}
        vis = f"{sh.text} {ctx.get('visual_action', '')}"
        has_physical = bool(_CONCRETE_PHYSICAL_RE.search(vis))
        if has_spoken and not has_physical:
            streak_ids.append(sh.id)
        else:
            if len(streak_ids) >= 4:
                findings.append(
                    {
                        "severity": "error" if len(streak_ids) >= 6 else "warning",
                        "code": "TALKING_HEAD_STREAK",
                        "shot_id": streak_ids[0],
                        "shot_range": [streak_ids[0], streak_ids[-1]],
                        "message": f"连续 {len(streak_ids)} 镜（{streak_ids[0]}~{streak_ids[-1]}）纯靠站桩对白推进、缺少可见物理动作或反应拍。",
                        "fix_hint": "将其中站桩说辞拆入具体道具动作、位移或插入 1 镜无对白反应/压迫空镜。",
                    }
                )
            streak_ids = []
    if len(streak_ids) >= 4:
        findings.append(
            {
                "severity": "error" if len(streak_ids) >= 6 else "warning",
                "code": "TALKING_HEAD_STREAK",
                "shot_id": streak_ids[0],
                "shot_range": [streak_ids[0], streak_ids[-1]],
                "message": f"连续 {len(streak_ids)} 镜（{streak_ids[0]}~{streak_ids[-1]}）纯靠站桩对白推进、缺少可见物理动作或反应拍。",
                "fix_hint": "将其中站桩说辞拆入具体道具动作、位移或插入 1 镜无对白反应/压迫空镜。",
            }
        )

    # 2) Expository / lecture dialogue overload
    all_lines: list[tuple[str, str]] = []
    expository_hits: list[str] = []
    for sh in shots:
        for d in sh.dialogue_lines or []:
            if isinstance(d, dict) and str(d.get("text") or "").strip():
                txt = str(d["text"]).strip()
                all_lines.append((sh.id, txt))
                cjk_len = len(re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", txt))
                if cjk_len >= 22 or _EXPOSITION_PATTERNS.search(txt):
                    expository_hits.append(sh.id)
                for risk in scan_tts_pronunciation_risks(txt):
                    findings.append(
                        {
                            "severity": "warning",
                            "code": "TTS_POLYPHONE_OR_RARE_WORD_RISK",
                            "shot_id": sh.id,
                            "message": f"{sh.id} 台词含高风险易错读词 `{risk['token']}`（{risk['note']}）",
                            "fix_hint": "生成干声/视频后优先跑 verify-dry-stem 或 speech_audit 核验读音。",
                        }
                    )

    if len(all_lines) >= 6 and (len(expository_hits) / float(len(all_lines))) >= 0.5:
        findings.append(
            {
                "severity": "warning",
                "code": "EXPOSITORY_DIALOGUE_OVERLOAD",
                "shot_id": expository_hits[0],
                "shot_ids": expository_hits[:8],
                "message": f"全集 {len(expository_hits)}/{len(all_lines)} 句对白偏长或呈设定科普/说教腔，缺乏短促冲突交锋。",
                "fix_hint": "删去角色自报设定与长句说理，压缩为 <=16 字带目的与潜台词的对白。",
            }
        )

    # 3) Opening hook presence for episode-length cuts (>= 8 shots)
    if len(shots) >= 8:
        opening_blob = " ".join(
            f"{s.text} {(s.scene_context or {}).get('visual_action', '')} "
            + " ".join(str(d.get("text") or "") for d in (s.dialogue_lines or []) if isinstance(d, dict))
            for s in shots[:3]
        )
        if not _HOOK_SIGNAL_RE.search(opening_blob):
            findings.append(
                {
                    "severity": "warning",
                    "code": "OPENING_HOOK_WEAK",
                    "shot_id": shots[0].id,
                    "shot_range": [shots[0].id, shots[2].id],
                    "message": "前 3 镜缺少明确异常危机、冲突对抗或悬念钩子，冷启动观众前 10 秒难以入戏。",
                    "fix_hint": "在前 3 镜置入具体威胁、受损物证、紧迫倒计时或正面冲突冲突句。",
                }
            )

    errors = [f for f in findings if f["severity"] == "error"]
    warnings = [f for f in findings if f["severity"] == "warning"]
    return {
        "ok": len(errors) == 0,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "findings": findings,
    }


def build_story_review_prompt(blind_payload: dict[str, Any]) -> str:
    """Construct the strict cold-viewer + story-editor blind review prompt."""
    dim_list = ", ".join(STORY_REVIEW_DIMENSIONS)
    code_list = ", ".join(STORY_FAILURE_CODES)
    return (
        "你是毒舌且极其严苛的商业短剧/国漫剧本总监 + 陌生冷启动观众。\n"
        "下面只提供剥离了所有提示词与技术元数据的【纯观众视角逐镜剧本】。\n"
        "请假装你完全不知道幕后设定，只凭这些镜头的画面事件和台词判断：观众看不看得懂、信不信服、好不好看。\n"
        "严禁客套打高分！如果发现以下任意问题必须直接判 failed：\n"
        "- 人物动机不成立（作者按头让角色送死/突然反目/无理由救人）；\n"
        "- 靠台词念设定说明书（角色把背景规则直接用嘴背给观众听）；\n"
        "- 前 3 镜毫无危机钩子或冲突；\n"
        "- 站桩对白流水账、或者核心冲突一笔带过没有代价与余波。\n\n"
        "请只输出严格 JSON 对象：\n"
        "{\n"
        '  "decision": "passed" | "warning" | "failed",\n'
        f'  "failure_code": one of [{code_list}],\n'
        f'  "scores": {{ {dim_list} 各自填 0.0~1.0 小数 }},\n'
        '  "summary": "一句话直击本集剧情成色或最大硬伤",\n'
        '  "blocking_issues": [\n'
        '    {"code": "...", "shot_range": ["shot-01", "shot-03"], "issue": "观众哪里看不懂/觉得假", "fix": "具体怎么改戏"}\n'
        "  ],\n"
        '  "warnings": [\n'
        '    {"code": "...", "shot_range": ["shot-xx"], "issue": "...", "fix": "..."}\n'
        "  ],\n"
        '  "rewrite_targets": ["shot-xx"]\n'
        "}\n\n"
        f"{blind_payload['blind_script']}"
    )


def _normalize_story_verdict(
    raw: dict[str, Any],
    *,
    story_sha256: str,
    reviewer: str,
    structural: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Story review verdict must be a JSON object")

    raw_dec = str(raw.get("decision") or "").strip().lower()
    if raw_dec not in {"passed", "warning", "failed"}:
        raise ValueError(f"Unsupported story review decision: {raw.get('decision')!r}")

    raw_scores = raw.get("scores") if isinstance(raw.get("scores"), dict) else {}
    scores: dict[str, float] = {}
    for dim in STORY_REVIEW_DIMENSIONS:
        val = raw_scores.get(dim)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            scores[dim] = round(max(0.0, min(1.0, float(val))), 3)

    blocking = [x for x in (raw.get("blocking_issues") or []) if isinstance(x, dict)]
    warnings = [x for x in (raw.get("warnings") or []) if isinstance(x, dict)]
    if structural.get("error_count", 0) > 0:
        for sf in structural.get("findings") or []:
            if sf.get("severity") == "error":
                blocking.append(sf)

    min_dim_score = min(scores.values()) if scores else (1.0 if raw_dec == "passed" else 0.5)
    overall = round(sum(scores.values()) / len(scores), 3) if scores else (0.8 if raw_dec == "passed" else 0.45)

    decision = raw_dec
    if blocking or min_dim_score < 0.55:
        decision = "failed"
    elif decision == "passed" and (warnings or min_dim_score < 0.70):
        decision = "warning"

    fcode = str(raw.get("failure_code") or "NONE").strip().upper()
    if fcode not in STORY_FAILURE_CODES:
        fcode = "OTHER"
    if decision == "failed" and fcode == "NONE":
        fcode = str((blocking[0].get("code") if blocking else "") or "OTHER").upper()
        if fcode not in STORY_FAILURE_CODES:
            fcode = "OTHER"

    rewrite_targets = [str(s).strip() for s in (raw.get("rewrite_targets") or []) if str(s).strip()]
    for b in blocking:
        for sid in b.get("shot_range") or []:
            if str(sid).strip() and str(sid).strip() not in rewrite_targets:
                rewrite_targets.append(str(sid).strip())

    return {
        "schema": STORY_BLIND_REVIEW_SCHEMA,
        "story_sha256": story_sha256,
        "decision": decision,
        "ok": decision != "failed",
        "failure_code": fcode,
        "overall_score": overall,
        "scores": scores,
        "summary": str(raw.get("summary") or "").strip(),
        "blocking_issues": blocking,
        "warnings": warnings,
        "structural_audit": structural,
        "rewrite_targets": rewrite_targets,
        "reviewer": str(reviewer or "story-critic").strip(),
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
    }


def _call_story_llm(prompt: str) -> tuple[dict[str, Any], str]:
    """Call configured text LLM (DeepSeek -> Gemini -> OpenAI-compat) to perform blind story critique."""
    from .plot_critic import _parse_json_response

    ds_key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    if ds_key:
        endpoint = (os.environ.get("DEEPSEEK_BASE_URL") or _DEFAULT_DEEPSEEK_BASE_URL).rstrip("/")
        model = (os.environ.get("STORY_DEEPSEEK_MODEL") or _DEFAULT_DEEPSEEK_MODEL).strip()
        req = urllib_request.Request(
            f"{endpoint}/chat/completions",
            data=json.dumps(
                {
                    "model": model,
                    "temperature": 0.2,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": prompt}],
                },
                ensure_ascii=False,
            ).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {ds_key}"},
            method="POST",
        )
        with urllib_request.urlopen(req, timeout=90) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        return _parse_json_response(raw["choices"][0]["message"]["content"]), f"deepseek:{model}"

    g_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if g_key:
        model = (os.environ.get("STORY_GEMINI_CRITIC_MODEL") or "gemini-2.5-pro").strip()
        base = (os.environ.get("STORY_GEMINI_CRITIC_BASE_URL") or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        req = urllib_request.Request(
            f"{base}/models/{model}:generateContent",
            data=json.dumps(
                {
                    "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
                },
                ensure_ascii=False,
            ).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": g_key},
            method="POST",
        )
        with urllib_request.urlopen(req, timeout=90) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        parts = ((raw.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
        txt = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))
        return _parse_json_response(txt), f"gemini:{model}"

    oai_key = (os.environ.get("STORY_PRIMARY_CRITIC_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
    oai_url = (os.environ.get("STORY_PRIMARY_CRITIC_BASE_URL") or "").strip()
    if oai_key and oai_url:
        model = (os.environ.get("STORY_PRIMARY_CRITIC_MODEL") or "gpt-4o").strip()
        req = urllib_request.Request(
            oai_url,
            data=json.dumps(
                {
                    "model": model,
                    "temperature": 0.2,
                    "messages": [{"role": "user", "content": prompt}],
                },
                ensure_ascii=False,
            ).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {oai_key}"},
            method="POST",
        )
        with urllib_request.urlopen(req, timeout=90) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        return _parse_json_response(raw["choices"][0]["message"]["content"]), f"openai_compat:{model}"

    raise RuntimeError("No LLM API key configured for automated blind story review")


def submit_story_review(
    project_dir: str | Path,
    verdict: dict[str, Any],
    *,
    reviewer: str = "antigravity",
) -> dict[str, Any]:
    """Persist an interactive or external blind story verdict bound to current blind script SHA-256."""
    root = Path(project_dir).resolve()
    manifest = ProjectManifest.load(root / "project.json")
    blind = extract_blind_story_script(manifest)
    structural = audit_blind_story_structure(manifest)

    supplied_sha = str(verdict.get("story_sha256") or "").strip()
    if supplied_sha and supplied_sha != blind["story_sha256"]:
        raise ValueError(
            f"Stale story_sha256 {supplied_sha!r}; current blind script hash is {blind['story_sha256']!r}"
        )

    normalized = _normalize_story_verdict(
        verdict,
        story_sha256=blind["story_sha256"],
        reviewer=str(verdict.get("reviewer") or reviewer),
        structural=structural,
    )
    out_path = root / "diagnostics" / "story_review.json"
    atomic_write_json(out_path, normalized)
    return {**normalized, "report_path": str(out_path)}


def load_current_story_review(project_dir: str | Path) -> dict[str, Any]:
    """Check whether diagnostics/story_review.json exists and matches the current blind script hash."""
    root = Path(project_dir).resolve()
    manifest = ProjectManifest.load(root / "project.json")
    blind = extract_blind_story_script(manifest)
    report_path = root / "diagnostics" / "story_review.json"
    if not report_path.is_file():
        return {
            "present": False,
            "fresh": False,
            "ok": True,
            "status": "not_reviewed",
            "story_sha256": blind["story_sha256"],
        }
    try:
        saved = json.loads(report_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {
            "present": True,
            "fresh": False,
            "ok": False,
            "status": "corrupt",
            "story_sha256": blind["story_sha256"],
        }
    fresh = saved.get("story_sha256") == blind["story_sha256"]
    decision = str(saved.get("decision") or "unknown")
    return {
        "present": True,
        "fresh": fresh,
        "ok": bool(fresh and decision != "failed"),
        "status": ("stale" if not fresh else decision),
        "decision": decision,
        "overall_score": saved.get("overall_score"),
        "summary": saved.get("summary"),
        "blocking_issues": saved.get("blocking_issues") or [],
        "story_sha256": blind["story_sha256"],
        "report_path": str(report_path),
    }


def review_episode_story(
    project_dir: str | Path,
    *,
    evaluator_fn: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    persist: bool = True,
    strict: bool = False,
) -> dict[str, Any]:
    """Run whole-episode metadata-stripped blind story critique with structural + LLM checks."""
    root = Path(project_dir).resolve()
    manifest = ProjectManifest.load(root / "project.json")
    blind = extract_blind_story_script(manifest)
    structural = audit_blind_story_structure(manifest)
    prompt = build_story_review_prompt(blind)

    if evaluator_fn is not None:
        raw = evaluator_fn(prompt, blind)
        normalized = _normalize_story_verdict(
            raw,
            story_sha256=blind["story_sha256"],
            reviewer=str(raw.get("reviewer") or "custom-story-critic"),
            structural=structural,
        )
        if persist:
            atomic_write_json(root / "diagnostics" / "story_review.json", normalized)
        return {**normalized, "blind_script": blind["blind_script"], "report_path": str(root / "diagnostics" / "story_review.json")}

    try:
        raw, reviewer_id = _call_story_llm(prompt)
        normalized = _normalize_story_verdict(
            raw,
            story_sha256=blind["story_sha256"],
            reviewer=reviewer_id,
            structural=structural,
        )
        if persist:
            atomic_write_json(root / "diagnostics" / "story_review.json", normalized)
        return {**normalized, "blind_script": blind["blind_script"], "report_path": str(root / "diagnostics" / "story_review.json")}
    except Exception as exc:
        # Fallback cleanly to structural + interactive blind-script mode when no external LLM key is active
        interactive_blocked = bool(strict or structural["error_count"] > 0)
        return {
            "schema": STORY_BLIND_REVIEW_SCHEMA,
            "story_sha256": blind["story_sha256"],
            "decision": "failed" if structural["error_count"] > 0 else "needs_interactive_review",
            "ok": not interactive_blocked,
            "reason": str(exc),
            "structural_audit": structural,
            "blind_script": blind["blind_script"],
            "review_prompt": prompt,
            "next_step": "把 blind_script / review_prompt 交给当前对话的 Antigravity 或 Codex 做盲看剧审，并调用 submit_story_review / review-story --record 落盘。",
        }
