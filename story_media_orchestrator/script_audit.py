"""Pre-production script detail audit gate & video-failure -> upstream script-beat patch loop.

Codifies the 6 core script-level failure modes distilled from serialized drama production:
1. Abstract interior emotion/monologue without visible physical action or prop handoff.
2. Multi-action overload crammed into a single shot instead of one beat per shot.
3. Vague combat/VFX descriptions ("full-screen glow / huge explosion") lacking direction, contact, or displacement.
4. Peak climax pose written as the opening frame instead of pre-action anticipation.
5. Missing scene continuity anchors (framing, location, visual_action, stage continuity).
6. Speech/dialogue duration overload or raw quoted dialogue leaked into visual action.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any

from .manifest import ProjectManifest, Shot
from .supervisor import verify_takeover

SCRIPT_AUDIT_SCHEMA = "script-audit-report/v1"
SCRIPT_REHEARSAL_SCHEMA = "script-rehearsal-report/v1"

GENRE_CONTENT_CHECKLISTS: dict[str, list[dict[str, Any]]] = {
    "honghuang": [
        {
            "id": "era_world_premise",
            "label": "开篇时代背景与天道/秩序矛盾立死",
            "pattern": r"(巫妖|洪荒|上古|太古|天庭|九重天|天条|香火|劫灰|薪火|封神|量劫|人道)",
            "missing_advice": "洪荒/上古题材开篇 20 秒内必须交代清楚时代大背景与压迫/冲突规则（如巫妖余烬、天庭香火收割），切忌无铺垫直接开打，建议在开场插入 1～3 镜序幕因果桥。",
            "recommended_tool": "story_insert_bridge_shot",
        },
        {
            "id": "human_grounding_and_warmth",
            "label": "人间烟火与暖/静镜头留白（避免全程苦大仇深）",
            "pattern": r"(村|井|水|干粮|热粥|缝衣|烤鱼|野莓|篝火|行囊|娘|兄|师姐|百姓|孩童|笑|烟火)",
            "missing_advice": "洪荒大战或悲剧转折前缺少具体人间烟火与暖色日常（全集暖/静镜头建议 >=20%），观众难以共情主角为何反抗，建议用分水/缝衣/围炉等具象细节补 1～2 镜日常扩拍位。",
            "recommended_tool": "story_insert_bridge_shot",
        },
        {
            "id": "character_arc_and_epithet_lock",
            "label": "角色阶段发色/服饰/称呼与兵器归属硬锁",
            "pattern": r"(黑发|白发|雪白|银发|天兵|道袍|断剑|木簪|村印|竹简|阶段|称呼|残破)",
            "missing_advice": "长篇/小说改编极易在生图与视频阶段发生发色、护甲、兵器或称呼串戏，必须在剧本与连续性锁中显式标清转折镜号（如黑发→白发节点）与角色阶段母版。",
            "recommended_tool": "story_patch_script_beat",
        },
        {
            "id": "scroll_and_prop_text_hygiene",
            "label": "经卷/账簿/匾额无字化防乱码约束",
            "pattern": r"(无字|不可读|模糊墨迹|no readable|illegible|无文字)",
            "missing_advice": "洪荒/仙侠常见竹简、经卷、天庭名册与牌坊，若未显式声明「无可读文字/模糊墨迹」，生图与视频模型极易生成乱码伪字，建议在相关镜头的 continuity/visual_action 写死无字约束。",
            "recommended_tool": "story_patch_script_beat",
        },
        {
            "id": "combat_spatial_causality",
            "label": "斗法物理因果链（禁用光污染对波）",
            "pattern": r"(起势|拔剑|劈向|劈碎|击中|挡下|后退|碎裂|尘土|火花|崩塌|划破|震碎|穿透)",
            "missing_advice": "缺少可见的攻防因果链（威胁来源、接触点、位移或材质破损），容易拍成站桩对砍或光污染对波，建议拆成起势/接触/余波三拍。",
            "recommended_tool": "story_patch_script_beat",
        },
        {
            "id": "finale_sky_and_aftermath",
            "label": "终局天象清场与人间余波落点",
            "pattern": r"(晴空|无神|雨后|水渠|万家灯火|鞭炮|余波|守望|油纸伞|新芽|人道)",
            "missing_advice": "洪荒终战后缺少「天象变化 + 凡人视角余波」回响，情绪会突然截断；建议在终幕补 1～2 镜人间晴空/烟雨守望镜并锁定无残留天宫。",
            "recommended_tool": "story_insert_bridge_shot",
        },
    ],
    "xianxia": [
        {
            "id": "human_grounding_or_cost",
            "label": "人间烟火 / 选择与代价",
            "pattern": r"(村|寨|家|灶|灯|水|干粮|行囊|娘|兄|妹|百姓|代价|舍弃|留下|承诺|遗物|护)",
            "missing_advice": "仙侠剧大战前缺少人间线或情感代价铺垫，建议用具体生活细节（如分水、递干粮、交托信物）插 1 镜因果桥，让观众明白为何出手。",
            "recommended_tool": "story_insert_bridge_shot",
        },
        {
            "id": "combat_spatial_causality",
            "label": "斗法起势-接触-受力空间因果",
            "pattern": r"(起势|拔剑|劈向|击中|挡下|后退|碎裂|尘土|火花|涟漪|崩塌|划破|震碎)",
            "missing_advice": "缺少可见的攻防因果链（威胁来源、接触点、位移或材质破损），容易拍成站桩对砍或全屏亮光，建议拆成起势/接触/余波三拍。",
            "recommended_tool": "story_patch_script_beat",
        },
        {
            "id": "stage_identity_and_prop_lock",
            "label": "阶段发色/服饰/法器归属锁定",
            "pattern": r"(发|袍|衣|剑|戟|枪|刀|符|灯|玉|阶段|残破|血迹|白发|黑发)",
            "missing_advice": "剧本未明确标注当前阶段的角色外貌或法器形态，生图阶段极易串戏，建议在 continuity 字段写清阶段母版与持器归属。",
            "recommended_tool": "story_patch_script_beat",
        },
        {
            "id": "aftermath_and_breath",
            "label": "战后余波与情绪落点",
            "pattern": r"(余波|烟尘|风声|静|抬头|望向|转身|远去|微光|新芽|灶火|沉默|喘息)",
            "missing_advice": "高潮后缺少留白与余波反应镜，成片节奏会显得仓促断裂，建议在结尾前插入 1 镜反应或环境余波。",
            "recommended_tool": "story_insert_bridge_shot",
        },
    ],
    "urban_suspense": [
        {
            "id": "opening_hook",
            "label": "开场异常钩子",
            "pattern": r"(血|失踪|敲门|监控|电话|纸条|倒计时|脚步声|暗处|陌生|密码|钥匙|锁)",
            "missing_advice": "悬疑题材前几镜缺少具体异常钩子或物理线索物证，建议在开场加入特写物证或异常声响反应镜。",
            "recommended_tool": "story_insert_bridge_shot",
        },
        {
            "id": "clue_prop_and_reaction",
            "label": "物证交互与微表情信息差",
            "pattern": r"(递|翻开|捏紧|停顿|眼神|瞥|躲闪|屏幕|照片|文件|指纹|录音)",
            "missing_advice": "缺少人物与线索道具的物理交互或微表情停顿，建议把口头交代改成特写查验动作与眼神反应拍。",
            "recommended_tool": "story_patch_script_beat",
        },
    ],
    "romance": [
        {
            "id": "tactile_emotion_beat",
            "label": "克制肢体动作与道具传情",
            "pattern": r"(递|撑伞|披|拉住|松开|指尖|擦|避开视线|停住|回头|微红|轻声)",
            "missing_advice": "情感戏偏抽象说明，缺少具体肢体距离变化或小道具传情（如撑伞倾斜、递热饮、指尖停顿），建议把心理描写具象化。",
            "recommended_tool": "story_patch_script_beat",
        },
        {
            "id": "reaction_pause",
            "label": "反应拍与情绪留白",
            "pattern": r"(沉默|愣住|微顿|垂眸|抬头|笑|叹息|转身)",
            "missing_advice": "对白之间缺少反应拍与情绪留白，剪辑容易显得赶场，建议在关键台词后插入 1 镜近景反应镜。",
            "recommended_tool": "story_insert_bridge_shot",
        },
    ],
    "general": [
        {
            "id": "visible_goal_and_choice",
            "label": "可见目标与行动选择",
            "pattern": r"(推|拉|握|拔|递|塞|抬|转身|迈步|冲|挡|接|举起|放下|走向|打开)",
            "missing_advice": "整体剧本偏静态描述，缺少推动剧情的明确物理选择动作，建议为关键场次补足主动行为。",
            "recommended_tool": "story_patch_script_beat",
        },
        {
            "id": "reaction_and_aftermath",
            "label": "反应拍与结果余波",
            "pattern": r"(愣住|抬头|望向|后退|沉默|转身|碎裂|落地|停下|喘息)",
            "missing_advice": "缺少动作结果后的角色反应或环境余波镜，建议在转折点后插入因果桥/反应镜。",
            "recommended_tool": "story_insert_bridge_shot",
        },
    ],
}

_ABSTRACT_EMOTION_RE = re.compile(
    r"(感到|觉得|内心|心中|心想|暗自|下定决心|悲痛|绝望|震撼|复杂的情绪|百感交集|压迫感|明白了一切|意识到)"
)
_CONCRETE_ACTION_RE = re.compile(
    r"(推|拉|握|拔|劈|斩|递|塞|抬|转身|迈步|跪|倒|冲|挡|接|扔|捧|缝|倒水|点亮|挥|落|碎|裂|退|跃|扶|抱|伸手|攥紧|举起|放下)"
)
_VAGUE_VFX_RE = re.compile(
    r"(全屏亮光|光芒大盛|剧烈爆炸|轰然炸开|耀眼白光|漫天光效|能量爆发|神光冲天|瞬间吞噬)"
)
_SPATIAL_CAUSAL_RE = re.compile(
    r"(从|向|朝|劈向|击中|碎裂|掀翻|后退|尘土|火花|涟漪|倒飞|崩塌|划破|阴影|反光|震碎|穿透)"
)
_PEAK_CLIMAX_RE = re.compile(
    r"(已经倒地|已被击飞|炸成粉碎|化作飞灰|彻底崩塌|剑已刺入|死死抵住|僵持不下)"
)
_PEAK_FIRST_FRAME_CONT_RE = re.compile(
    r"(?:已劈断|已斩断|已刺入|已刺穿|已经断成两截|半空断成两片|剑已插在|枪已穿透|已倒伏在血泊)"
)
_MULTI_ACTION_CONNECTORS_RE = re.compile(r"(然后|接着|随后|紧接着|同时又|最后再|并且又)")
_RAW_QUOTED_DIALOGUE_RE = re.compile(r"[“\"「『][^”\"」』]{4,}[”\"」』]")
_SILENT_SPEECH_TRIGGER_RE = re.compile(
    r"(whisper|murmur|conversation|chatter|mutter|voices|低语|窃窃私语|交谈|人声|私语)",
    re.IGNORECASE,
)
_SCROLL_OR_SIGN_PROP_RE = re.compile(r"(竹简|名册|密卷|账簿|经卷|圣旨|匾额|牌坊|石碑|scroll|ledger)")
_NO_TEXT_GUARD_RE = re.compile(r"(无字|不可读|模糊墨迹|no\s+readable|illegible|blank\s+scroll|无文字)", re.IGNORECASE)


def _estimate_zh_speech_seconds(text: str) -> float:
    clean = re.sub(r"\s+", "", text or "")
    if not clean:
        return 0.0
    # ~4.2 spoken CJK chars/sec comfortable anime pacing
    return round(len(clean) / 4.2, 2)


def audit_shot_script(shot: Shot, *, index: int = 1) -> dict[str, Any]:
    """Audit a single shot's script beat for narrative flesh, visual clarity, and shootability."""
    findings: list[dict[str, Any]] = []
    ctx = shot.scene_context if isinstance(shot.scene_context, dict) else {}
    text = str(shot.text or "").strip()
    visual_action = str(ctx.get("visual_action") or "").strip()
    combined = f"{text} {visual_action}".strip()
    framing = str(ctx.get("framing") or "").strip()
    location = str(ctx.get("location") or "").strip()

    if len(combined) < 8:
        findings.append(
            {
                "severity": "error",
                "code": "EMPTY_OR_THIN_SCRIPT",
                "message": "镜头剧本过于空洞（<8 字），缺少可见主体、动作与结果",
                "fix_hint": "补充具体起势姿态、唯一主动作、可见结果与情绪载体道具。",
            }
        )

    # 1. Abstract emotion without concrete physical action
    if _ABSTRACT_EMOTION_RE.search(combined) and not _CONCRETE_ACTION_RE.search(combined):
        findings.append(
            {
                "severity": "error",
                "code": "ABSTRACT_INTERIOR_WITHOUT_ACTION",
                "message": "出现抽象心理/情绪总结，但缺少镜头可拍的物理行为或道具交接",
                "fix_hint": "把内心独白改成可见动作（如攥紧衣角、递出干粮、抬头避开视线、按住剑柄）。",
            }
        )

    # 2. Multi-action overload in one shot
    clause_count = len([c for c in re.split(r"[，。；、,.;!！?？]+", text) if len(c.strip()) >= 4])
    connector_hits = len(_MULTI_ACTION_CONNECTORS_RE.findall(text))
    if connector_hits >= 2 or clause_count >= 5:
        findings.append(
            {
                "severity": "warning",
                "code": "MULTI_ACTION_OVERLOAD",
                "message": f"单镜塞入过多连续动作（{clause_count} 个分句 / {connector_hits} 个顺序连接词），视频模型极易丢动作或站桩",
                "fix_hint": "按「起势 / 接触 / 受力余波」拆成多镜，使用 insert_bridge_shot 保持一镜一拍。",
            }
        )

    # 3. Vague combat / VFX without spatial causality
    if _VAGUE_VFX_RE.search(combined) and not _SPATIAL_CAUSAL_RE.search(combined):
        findings.append(
            {
                "severity": "error",
                "code": "VAGUE_COMBAT_OR_VFX",
                "message": "战斗/特效依赖全屏亮光或抽象爆炸词，缺少来源、运动方向、接触点与受光/位移结果",
                "fix_hint": "写清威胁从哪来、击中何处、环境材质如何受光与形变，禁止靠全屏白光交代结果。",
            }
        )

    # 4. Peak climax written as opening frame
    if _PEAK_CLIMAX_RE.search(combined):
        findings.append(
            {
                "severity": "warning",
                "code": "PEAK_POSE_AS_START_FRAME",
                "message": "剧本描述了已完成的峰值/僵持态，直接当首帧易导致视频锁死不动",
                "fix_hint": "将首帧前移到动作发生前的起势态，把峰值留作验片对照或独立结果镜。",
            }
        )

    # 5. Missing scene continuity anchors
    missing_anchors = [k for k, v in (("framing", framing), ("location", location)) if not v]
    if missing_anchors:
        findings.append(
            {
                "severity": "warning",
                "code": "MISSING_SCENE_ANCHORS",
                "message": f"scene_context 缺少关键空间锚点：{', '.join(missing_anchors)}",
                "fix_hint": "补齐景别（framing）与场景位置（location），必要时注明左右站位与阶段连续性（continuity）。",
            }
        )

    # 6. Speech pacing / raw dialogue leaked into visual action
    spoken_parts: list[str] = []
    if shot.narration:
        spoken_parts.append(str(shot.narration))
    for dl in shot.dialogue_lines or []:
        if isinstance(dl, dict) and dl.get("text"):
            spoken_parts.append(str(dl["text"]))
        elif isinstance(dl, str) and dl.strip():
            spoken_parts.append(dl.strip())
    spoken_text = "".join(spoken_parts)
    est_sec = _estimate_zh_speech_seconds(spoken_text)
    if est_sec > 0 and shot.duration > 0 and est_sec > float(shot.duration) * 1.15:
        findings.append(
            {
                "severity": "warning",
                "code": "SPEECH_DURATION_MISMATCH",
                "message": f"台词/旁白预计语速需 {est_sec}s，超出当前镜长 {shot.duration}s，易导致抢嘴或尾停",
                "fix_hint": "精简台词、拆分成两镜，或将镜长调整至匹配语音时长。",
            }
        )
    if visual_action and _RAW_QUOTED_DIALOGUE_RE.search(visual_action):
        findings.append(
            {
                "severity": "error",
                "code": "RAW_DIALOGUE_IN_VISUAL_ACTION",
                "message": "visual_action 中包含引号台词原文，极易诱发画面伪字幕或旁白张嘴",
                "fix_hint": "将对白移至 dialogue_lines / narration，visual_action 只保留纯视觉动作与表情。",
            }
        )

    # 7. Silent-shot speech hallucination trigger check (distilled from H3 production)
    soundscape_text = str(ctx.get("soundscape") or ctx.get("overall_soundscape") or "").strip()
    is_silent_shot = not spoken_text.strip()
    if is_silent_shot and soundscape_text and _SILENT_SPEECH_TRIGGER_RE.search(soundscape_text):
        findings.append(
            {
                "severity": "warning",
                "code": "SILENT_SHOT_SPEECH_TRIGGER",
                "message": "无对白/静音镜头的环境声描述包含低语/交谈等语音触发词，H3 极易产生幻听人声或误张嘴",
                "fix_hint": "清洗 whisper/murmur/conversation/低语 等词，改用纯物理环境声（风声、雨滴、柴火、铁器摩擦）。",
            }
        )

    # 8. Scroll / ledger / plaque text hygiene (distilled from Honghuang/Xianxia keyframe drift)
    continuity_text = str(ctx.get("continuity") or "").strip()
    if continuity_text and _PEAK_FIRST_FRAME_CONT_RE.search(continuity_text):
        findings.append(
            {
                "severity": "error",
                "code": "PEAK_RESULT_IN_FIRST_FRAME",
                "message": "首帧 continuity 写成了动作完成后的峰值结果态（如已劈断/已刺入），模型将无动作可走或乱挥砍",
                "fix_hint": "将首帧 continuity 改写为接触前的起势蓄力态，把断刃/命中作为动作中后段发生的结果。",
            }
        )
    full_shot_desc = f"{combined} {continuity_text}"
    if _SCROLL_OR_SIGN_PROP_RE.search(full_shot_desc) and not _NO_TEXT_GUARD_RE.search(full_shot_desc):
        findings.append(
            {
                "severity": "warning",
                "code": "SCROLL_TEXT_WITHOUT_NO_TEXT_LOCK",
                "message": "镜头包含竹简/名册/密卷/匾额等高危文字载体，但未声明无可读文字约束，生图极易出现乱码伪字",
                "fix_hint": "在 continuity 或 visual_action 显式补充「无字/模糊墨迹（NO readable characters）」。",
            }
        )

    error_count = sum(1 for f in findings if f["severity"] == "error")
    warn_count = sum(1 for f in findings if f["severity"] == "warning")
    score = max(0, 100 - error_count * 25 - warn_count * 10)
    return {
        "shot_id": shot.id,
        "index": index,
        "ok": error_count == 0,
        "score": score,
        "error_count": error_count,
        "warning_count": warn_count,
        "findings": findings,
    }


def evaluate_rework_escalation_to_script(shot: Shot) -> dict[str, Any]:
    """Decide whether a failing shot should rewind upstream to script-beat revision instead of another video rerender."""
    qr = shot.quality_report if isinstance(shot.quality_report, dict) else {}
    triage = str(qr.get("triage_category") or "").strip().lower()
    failure_code = str(qr.get("failure_code") or "NONE").strip().upper()
    decision = str(qr.get("decision") or "").strip().lower()
    rework_rounds = len(shot.rework_history or [])

    reasons: list[str] = []
    if triage in {"script_beat", "motion_lock"}:
        reasons.append(f"triage_category={triage}")
    if decision == "failed" and failure_code in {"VIDEO_MOTION_FAIL", "IMAGE_PROMPT_DRIFT"} and rework_rounds >= 2:
        reasons.append(f"repeated_{failure_code.lower()}_after_{rework_rounds}_reworks")

    return {
        "shot_id": shot.id,
        "should_rewind_to_script": bool(reasons),
        "reasons": reasons,
        "recommended_tool": (
            "story_insert_bridge_shot"
            if triage == "script_beat"
            else "story_patch_script_beat"
        ),
        "rework_rounds": rework_rounds,
        "last_failure_code": failure_code,
    }


def audit_project_script(project_dir: str | Path, *, read_only: bool = False) -> dict[str, Any]:
    """Run deterministic pre-production script detail audit across all shots + build LLM review prompt."""
    root = Path(project_dir).resolve()
    manifest_path = root / "project.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"project.json not found in {root}")
    manifest = ProjectManifest.load(manifest_path)

    per_shot: list[dict[str, Any]] = []
    blocking_shots: list[str] = []
    warning_shots: list[str] = []
    rewind_candidates: list[dict[str, Any]] = []

    for idx, shot in enumerate(manifest.shots, 1):
        res = audit_shot_script(shot, index=idx)
        per_shot.append(res)
        if not res["ok"]:
            blocking_shots.append(shot.id)
        elif res["warning_count"] > 0:
            warning_shots.append(shot.id)
        esc = evaluate_rework_escalation_to_script(shot)
        if esc["should_rewind_to_script"]:
            rewind_candidates.append(esc)

    import os
    try:
        from .blind_script_review import blind_prompt, review as blind_script_review, viewer_script
        settings = (manifest.supervisor_policy or {}).get("production_automation") or {}
        story_model = str(settings.get("story_model") or os.getenv("STORY_LOCAL_SCRIPT_MODEL", "")).strip()
        blind = blind_script_review(manifest.shots, story_model, root=root, strict=bool(settings.get("enabled")), read_only=read_only)
        review_prompt = blind_prompt(viewer_script(manifest.shots))
    except (ImportError, TypeError):
        blind = {"status": "not_run", "passed": None, "checks": []}
        review_prompt = ""
    for item in blind.get("checks", []):
        if item.get("severity") == "blocker" and item.get("shot_id") and item["shot_id"] not in blocking_shots:
            blocking_shots.append(item["shot_id"])

    avg_score = round(sum(r["score"] for r in per_shot) / len(per_shot), 1) if per_shot else 0.0
    return {
        "schema": SCRIPT_AUDIT_SCHEMA,
        "project_dir": str(root),
        "project_id": manifest.project_id,
        "ok": len(blocking_shots) == 0 and blind.get("passed") is not False,
        "average_score": avg_score,
        "total_shots": len(manifest.shots),
        "blocking_shots": blocking_shots,
        "warning_shots": warning_shots,
        "video_to_script_rewind_candidates": rewind_candidates,
        "shots": per_shot,
        "blind_review": blind,
        "llm_review_prompt": review_prompt,
    }


try:
    from .production_guard import production_guard
except ImportError:
    def production_guard(fn):
        return fn

try:
    from .review_control import require_write
except ImportError:
    def require_write(*_args, **_kwargs):
        return None


@production_guard
def patch_shot_script_beat(
    project_dir: str | Path,
    shot_id: str,
    *,
    new_text: str | None = None,
    visual_action: str | None = None,
    kinetic_action: str | None = None,
    framing: str | None = None,
    location: str | None = None,
    continuity: str | None = None,
    narration: str | None = None,
    duration: float | None = None,
    starting_pose: str | None = None,
    visible_result: str | None = None,
    handoff_state: str | None = None,
    video_prompt: str | None = None,
    invalidate_audio: bool = False,
    preserve_visual_assets: bool = False,
    reason: str = "",
    supervisor_id: str = "script-supervisor",
    lease_token: str | None = None,
) -> dict[str, Any]:
    """Revise a shot's upstream script beat and surgically invalidate only stale downstream visual assets."""
    require_write(project_dir, [shot_id])
    import copy

    root = Path(project_dir).resolve()
    manifest_path = root / "project.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"project.json not found in {root}")
    verify_takeover(root, lease_token, allowed_roles=("critic",))

    manifest = ProjectManifest.load(manifest_path)
    shot = manifest.shot(shot_id)

    before = {
        "text": shot.text,
        "visual_action": (shot.scene_context or {}).get("visual_action"),
        "framing": (shot.scene_context or {}).get("framing"),
        "location": (shot.scene_context or {}).get("location"),
        "action_contract": copy.deepcopy((shot.scene_context or {}).get("action_contract")),
        "video_prompt": (shot.scene_context or {}).get("video_prompt"),
    }

    if new_text is not None and new_text.strip():
        shot.text = new_text.strip()
    if not isinstance(shot.scene_context, dict):
        shot.scene_context = {}
    if visual_action is not None:
        shot.scene_context["visual_action"] = visual_action.strip()
    if kinetic_action is not None:
        shot.scene_context["kinetic_action"] = kinetic_action.strip()
    if framing is not None:
        shot.scene_context["framing"] = framing.strip()
    if location is not None:
        shot.scene_context["location"] = location.strip()
    if continuity is not None:
        shot.scene_context["continuity"] = continuity.strip()
    if video_prompt is not None:
        shot.scene_context["video_prompt"] = video_prompt.strip()
    if any(x is not None for x in (starting_pose, visible_result, handoff_state)):
        contract = dict(shot.scene_context.get("action_contract") or {})
        if starting_pose is not None:
            contract["starting_pose"] = starting_pose.strip()
        if visual_action is not None:
            contract["primary_action"] = visual_action.strip()
        if visible_result is not None:
            contract["visible_result"] = visible_result.strip()
        if handoff_state is not None:
            contract["handoff_state"] = handoff_state.strip()
        shot.scene_context["action_contract"] = contract
    elif visual_action is not None and isinstance(shot.scene_context.get("action_contract"), dict):
        shot.scene_context["action_contract"]["primary_action"] = visual_action.strip()
    if isinstance(shot.scene_context.get("action_choreography"), dict):
        choreo = dict(shot.scene_context["action_choreography"])
        if starting_pose is not None:
            choreo["setup_start"] = starting_pose.strip()
        if visual_action is not None:
            choreo["motion_arc"] = visual_action.strip()
        if handoff_state is not None:
            choreo["handoff_end"] = handoff_state.strip()
        shot.scene_context["action_choreography"] = choreo
    if narration is not None:
        shot.narration = narration.strip()
        invalidate_audio = True
    if duration is not None and float(duration) > 0:
        shot.duration = float(duration)

    # Surgically invalidate stale downstream visual assets & cache key; keep unaffected shots intact.
    invalidated_assets: list[str] = []
    if not preserve_visual_assets:
        for role in ("image", "last_frame", "video"):
            if role in shot.assets:
                shot.assets.pop(role, None)
                invalidated_assets.append(role)
    if invalidate_audio and "audio" in shot.assets:
        shot.assets.pop("audio", None)
        invalidated_assets.append("audio")

    shot.cache_key = None
    if not preserve_visual_assets:
        shot.image_task.clear()
        shot.status = "pending"
        shot.quality_report = {}
        shot.quality_by_stage = {}
        manifest.output = None
        manifest.approvals.pop("assets", None)

    revision_entry = {
        "strategy": "patch_script_beat",
        "supervisor_id": supervisor_id,
        "reason": reason or "upstream script beat revision",
        "before": before,
        "invalidated_assets": invalidated_assets,
        "preserved_visual_assets": bool(preserve_visual_assets),
        "patched_at": datetime.now(timezone.utc).isoformat(),
    }
    shot.rework_history.append(revision_entry)
    manifest.save(manifest_path)

    post_audit = audit_shot_script(shot)
    return {
        "schema": "script-beat-patch/v1",
        "project_dir": str(root),
        "shot_id": shot.id,
        "patched": True,
        "invalidated_assets": invalidated_assets,
        "post_audit": post_audit,
        "next_steps": [
            "重新生成或通过 story_inject_external_asset 注入该镜 16:9 起手首帧",
            "按需渲染该镜视频并用 story_inspect_shot_multimodal 复核",
        ],
    }


@production_guard
def insert_script_bridge_shot(
    project_dir: str | Path,
    insert_after_shot_id: str,
    *,
    text: str,
    visual_action: str = "",
    framing: str = "中景",
    location: str = "",
    continuity: str = "",
    story_role: str = "causal_bridge",
    duration: float = 3.5,
    new_shot_id: str | None = None,
    supervisor_id: str = "script-supervisor",
    lease_token: str | None = None,
) -> dict[str, Any]:
    """Insert an anchored causal-bridge / reaction / handoff shot without disturbing existing shot IDs or caches."""
    if not (text or "").strip():
        raise ValueError("bridge shot text must not be empty")
    require_write(project_dir, [insert_after_shot_id, new_shot_id])
    root = Path(project_dir).resolve()
    manifest_path = root / "project.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"project.json not found in {root}")
    verify_takeover(root, lease_token, allowed_roles=("critic",))

    manifest = ProjectManifest.load(manifest_path)
    anchor_idx = next((i for i, s in enumerate(manifest.shots) if s.id == insert_after_shot_id), None)
    if anchor_idx is None:
        raise KeyError(f"anchor shot not found: {insert_after_shot_id}")
    anchor_shot = manifest.shots[anchor_idx]

    existing_ids = {s.id for s in manifest.shots}
    if new_shot_id and new_shot_id.strip():
        cand_id = new_shot_id.strip()
        if cand_id in existing_ids:
            raise ValueError(f"shot_id already exists: {cand_id}")
    else:
        suffix_idx = 1
        while True:
            cand_id = f"{insert_after_shot_id}-b{suffix_idx}"
            if cand_id not in existing_ids:
                break
            suffix_idx += 1

    anchor_ctx = anchor_shot.scene_context if isinstance(anchor_shot.scene_context, dict) else {}
    new_ctx: dict[str, Any] = {
        "visual_action": (visual_action or text).strip(),
        "framing": framing.strip() or str(anchor_ctx.get("framing") or "中景"),
        "location": location.strip() or str(anchor_ctx.get("location") or ""),
        "continuity": continuity.strip() or f"紧接 {insert_after_shot_id}",
        "story_role": story_role.strip() or "causal_bridge",
        "insert_after": insert_after_shot_id,
    }
    bridge_shot = Shot(
        id=cand_id,
        text=text.strip(),
        duration=max(1.5, float(duration)),
        scene_id=anchor_shot.scene_id,
        scene_context=new_ctx,
        character_locks=list(anchor_shot.character_locks or []),
    )
    bridge_shot.rework_history.append(
        {
            "strategy": "insert_bridge_shot",
            "insert_after": insert_after_shot_id,
            "story_role": story_role,
            "supervisor_id": supervisor_id,
            "inserted_at": datetime.now(timezone.utc).isoformat(),
        }
    )

    manifest.shots.insert(anchor_idx + 1, bridge_shot)
    manifest.output = None
    manifest.approvals.pop("storyboard", None)
    manifest.approvals.pop("assets", None)
    manifest.save(manifest_path)

    post_audit = audit_shot_script(bridge_shot, index=anchor_idx + 2)
    return {
        "schema": "script-bridge-insert/v1",
        "project_dir": str(root),
        "inserted_shot_id": cand_id,
        "insert_after": insert_after_shot_id,
        "total_shots": len(manifest.shots),
        "post_audit": post_audit,
    }


def _normalize_genre_key(raw_genre: str | None) -> str:
    g = (raw_genre or "").strip().lower()
    if any(k in g for k in ("honghuang", "洪荒", "巫妖", "封神", "上古", "太古", "人道")):
        return "honghuang"
    if any(k in g for k in ("xianxia", "xuanhuan", "wuxia", "仙侠", "玄幻", "修真", "武侠", "古风")):
        return "xianxia"
    if any(k in g for k in ("suspense", "mystery", "thriller", "悬疑", "推理", "惊悚", "刑侦")):
        return "urban_suspense"
    if any(k in g for k in ("romance", "love", "言情", "恋爱", "都市情感", "甜宠")):
        return "romance"
    return "general"


def build_human_signoff_checklist(
    manifest: ProjectManifest,
    *,
    genre_key: str,
    genre_gaps: list[dict[str, Any]],
    shot_audit: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build mandatory human-confirmation checkpoints before batch image/video spend.

    Distilled from serialized novel-adaptation & Honghuang/Xianxia production runs where
    automating past ambiguous creative details causes expensive downstream rework.
    """
    total_shots = len(manifest.shots)
    checkpoints: list[dict[str, Any]] = [
        {
            "gate_id": "human_gate_story_premise_and_tone",
            "stage": "pre_storyboard",
            "title": "世界观主命题与改编取舍定调（需人工拍板）",
            "must_confirm_before": "keyframe_generation",
            "questions": [
                "小说/原著的核心反抗命题、时代压迫规则与主角底线是否已在前 20 秒立死？",
                "哪些原著桥段压缩为一镜、哪些情绪转折必须保留独立扩拍位/因果桥（避免 PPT 硬剪）？",
            ],
            "status": "needs_review" if genre_gaps else "ready_for_signoff",
        },
        {
            "gate_id": "human_gate_character_stage_locks",
            "stage": "pre_keyframe",
            "title": "角色阶段母版、发色/年龄/称呼与兵器硬锁",
            "must_confirm_before": "keyframe_generation",
            "questions": [
                "主角与核心配角在不同集/阶段的发色、年龄、服饰、伤痕、兵器与信物（如木簪/竹简/村印）切换镜号是否全部锁死？",
                "每镜挂接的角色母版路径是否与当前阶段一一对应？",
            ],
            "status": "ready_for_signoff",
        },
        {
            "gate_id": "human_gate_material_clip_and_keyframe_review",
            "stage": "post_keyframe_pre_video",
            "title": "素材片 / 16:9 单首帧人工终审（严禁跳过直接烧视频）",
            "must_confirm_before": "video_render",
            "questions": [
                "九宫格/草图是否仅用于选型，且所有入视频镜已单独出干净 16:9 RGB PNG（无拼贴线、无乱码文字）？",
                "高危漂移元素（竹简/名册无字、终幕晴空无残留天宫、起势首帧非峰值锁死态）是否逐帧人工过目？",
            ],
            "status": "needs_review" if total_shots > 0 else "ready_for_signoff",
        },
        {
            "gate_id": "human_gate_speech_and_silent_hygiene",
            "stage": "pre_video",
            "title": "对白镜长配比与静音镜防幻听审核",
            "must_confirm_before": "video_render",
            "questions": [
                "每镜是否严格单说话人、90f 台词 <=20 字 / 107f <=25 字，且静音镜已彻底清洗 whisper/murmur/低语 等语音触发词？",
            ],
            "status": (
                "needs_review"
                if any(
                    f.get("code") in {"SPEECH_DURATION_MISMATCH", "SILENT_SHOT_SPEECH_TRIGGER", "RAW_DIALOGUE_IN_VISUAL_ACTION"}
                    for s in shot_audit.get("shots", [])
                    for f in s.get("findings", [])
                )
                else "ready_for_signoff"
            ),
        },
        {
            "gate_id": "human_gate_release_packaging",
            "stage": "pre_assembly",
            "title": "成片交付形态、字幕卡文案与母带规格确认",
            "must_confirm_before": "final_assembly",
            "questions": [
                "交付需要纯净无字幕母带、分集带片头/片尾卡硬字幕版，还是全系列合集硬字幕版？",
                "片头集名、副标题、片尾收束台词与双行 SRT（<=18 字/行）文案是否已由人定稿？",
            ],
            "status": "ready_for_signoff",
        },
    ]
    if genre_key in {"honghuang", "xianxia"}:
        checkpoints.insert(
            2,
            {
                "gate_id": "human_gate_honghuang_warmth_and_vfx_restraint",
                "stage": "pre_storyboard",
                "title": "洪荒/仙侠暖冷节奏比例与克制物理斗法审查",
                "must_confirm_before": "keyframe_generation",
                "questions": [
                    "暖色人间日常/静镜占比是否达到 >=20%（避免全程压抑苦大仇深）？",
                    "高潮斗法是否锁定为实感物理碰撞/材质破损/内敛微光，杜绝廉价光污染对波与赛博霓虹网格？",
                ],
                "status": "needs_review" if any(g["gap_id"] in {"human_grounding_and_warmth", "combat_spatial_causality"} for g in genre_gaps) else "ready_for_signoff",
            },
        )
    return checkpoints


def rehearse_project_script(
    project_dir: str | Path,
    *,
    read_only: bool = False,
    genre: str | None = None,
    server_flywheel_dir: str | Path | None = None,
    corpus_dir: str | Path | None = None,
    corpus_embed_backend: str | None = None,
) -> dict[str, Any]:
    """Pre-production quality rehearsal combining script detail audit, genre content gaps, and historical demo flywheel lessons."""
    from .flywheel import load_active_playbook

    root = Path(project_dir).resolve()
    manifest_path = root / "project.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"project.json not found in {root}")
    manifest = ProjectManifest.load(manifest_path)

    # 1) Deterministic per-shot shootability audit & causal knowledge graph audit
    shot_audit = audit_project_script(root, read_only=read_only)
    from .causal_graph import audit_story_causal_graph
    from .story_critic import audit_blind_story_structure, load_current_story_review

    causal_audit = audit_story_causal_graph(root, require_explicit_graph=False)
    beat_sheet_audit = audit_full_drama_beat_sheet(manifest)
    story_structure = audit_blind_story_structure(manifest)
    story_review = load_current_story_review(root)

    # 2) Resolve genre & analyze episode-level missing content elements
    effective_genre_raw = genre or getattr(manifest, "genre", None) or "general"
    genre_key = _normalize_genre_key(effective_genre_raw)
    checklist = GENRE_CONTENT_CHECKLISTS.get(genre_key, GENRE_CONTENT_CHECKLISTS["general"])

    full_script_blob = "\n".join(
        f"{s.text} {(s.scene_context or {}).get('visual_action', '')} {(s.scene_context or {}).get('continuity', '')}"
        for s in manifest.shots
    )
    genre_gaps: list[dict[str, Any]] = []
    genre_hits: list[str] = []
    for item in checklist:
        if re.search(item["pattern"], full_script_blob):
            genre_hits.append(item["id"])
        else:
            genre_gaps.append(
                {
                    "gap_id": item["id"],
                    "label": item["label"],
                    "severity": "warning",
                    "advice": item["missing_advice"],
                    "recommended_tool": item["recommended_tool"],
                }
            )

    # 3) Distill lessons from past rendered demos in Quality Flywheel (.flywheel/playbook.json)
    playbook = load_active_playbook(manifest=manifest, project_root=root, explicit_dir=server_flywheel_dir) or {}
    demo_lessons: list[dict[str, Any]] = []
    for rule in (playbook.get("rules") or [])[:6]:
        if not isinstance(rule, dict):
            continue
        demo_lessons.append(
            {
                "source": "flywheel_rule",
                "failure_code": rule.get("failure_code", "OTHER"),
                "pattern": rule.get("title") or rule.get("rule") or rule.get("advice") or "",
                "action": rule.get("action") or rule.get("negative_addition") or "",
            }
        )
    for ex in (playbook.get("exemplars") or [])[:4]:
        if not isinstance(ex, dict):
            continue
        demo_lessons.append(
            {
                "source": "verified_demo_exemplar",
                "failure_code": ex.get("failure_code", "OTHER"),
                "pattern": ex.get("defect") or ex.get("reason") or "",
                "action": ex.get("fix") or ex.get("strategy") or "",
            }
        )

    # 4) Build prioritized repair suggestions (executable via MCP / CLI)
    repair_suggestions: list[dict[str, Any]] = []
    for s_res in shot_audit["shots"]:
        for finding in s_res["findings"]:
            tool = (
                "story_insert_bridge_shot"
                if finding["code"] == "MULTI_ACTION_OVERLOAD"
                else "story_patch_script_beat"
            )
            repair_suggestions.append(
                {
                    "priority": "P0" if finding["severity"] == "error" else "P1",
                    "scope": "shot",
                    "shot_id": s_res["shot_id"],
                    "code": finding["code"],
                    "issue": finding["message"],
                    "suggested_fix": finding["fix_hint"],
                    "recommended_tool": tool,
                }
            )
    blind = shot_audit.get("blind_review") or {}
    if blind.get("status") != "reviewed" and blind.get("passed") is False:
        repair_suggestions.append(
            {
                "priority": "P0",
                "scope": "episode",
                "shot_id": None,
                "code": "BLIND_REVIEW_UNAVAILABLE",
                "issue": str(blind.get("reason") or "Blind script review unavailable"),
                "suggested_fix": "恢复本地剧审后复查，不修改素材",
                "recommended_tool": "story_audit_script",
            }
        )
    for item in blind.get("checks") or []:
        if item.get("severity") != "pass":
            repair_suggestions.append(
                {
                    "priority": "P0" if item.get("severity") == "blocker" else "P1",
                    "scope": "shot",
                    "shot_id": item.get("shot_id"),
                    "code": "STORY_" + str(item.get("axis") or "GENERAL").upper(),
                    "issue": str(item.get("reason") or ""),
                    "suggested_fix": str(item.get("fix") or ""),
                    "recommended_tool": "story_patch_script_beat",
                }
            )
    for gap in genre_gaps:
        anchor_shot = manifest.shots[0].id if manifest.shots else "shot-01"
        if gap["gap_id"] in {"aftermath_and_breath", "reaction_and_aftermath"} and manifest.shots:
            anchor_shot = manifest.shots[-1].id
        repair_suggestions.append(
            {
                "priority": "P1",
                "scope": "episode_genre",
                "shot_id": anchor_shot,
                "code": f"GENRE_GAP_{gap['gap_id'].upper()}",
                "issue": f"题材({genre_key})缺少「{gap['label']}」",
                "suggested_fix": gap["advice"],
                "recommended_tool": gap["recommended_tool"],
            }
        )

    for cfind in causal_audit.get("findings") or []:
        repair_suggestions.append(
            {
                "priority": "P0" if cfind.get("severity") == "error" else "P1",
                "scope": "causal_graph",
                "shot_id": str(cfind.get("shot_id") or (manifest.shots[0].id if manifest.shots else "shot-01")),
                "code": str(cfind.get("code") or "CAUSAL_GAP"),
                "issue": str(cfind.get("message") or ""),
                "suggested_fix": str(cfind.get("fix_hint") or ""),
                "recommended_tool": "story_insert_bridge_shot",
            }
        )

    if beat_sheet_audit.get("enforced"):
        for bfind in beat_sheet_audit.get("errors") or []:
            repair_suggestions.append(
                {
                    "priority": "P0",
                    "scope": "beat_sheet_drama",
                    "shot_id": str(bfind.get("shot_id") or (manifest.shots[0].id if manifest.shots else "shot-01")),
                    "code": str(bfind.get("code") or "BEAT_SHEET_ERROR"),
                    "issue": str(bfind.get("message") or ""),
                    "suggested_fix": str(bfind.get("fix_hint") or ""),
                    "recommended_tool": "story_insert_bridge_shot",
                }
            )

    for sfind in story_structure.get("findings") or []:
        scode = str(sfind.get("code") or "STORY_STRUCTURE_RISK")
        repair_suggestions.append(
            {
                "priority": "P0" if sfind.get("severity") == "error" else "P1",
                "scope": "story_structure",
                "shot_id": str(sfind.get("shot_id") or (manifest.shots[0].id if manifest.shots else "shot-01")),
                "code": scode,
                "issue": str(sfind.get("message") or ""),
                "suggested_fix": str(sfind.get("fix_hint") or ""),
                "recommended_tool": (
                    "story_insert_bridge_shot"
                    if scode in {"TALKING_HEAD_STREAK", "OPENING_HOOK_WEAK"}
                    else "story_patch_script_beat"
                ),
            }
        )

    story_review_failed = bool(
        story_review.get("present")
        and story_review.get("fresh")
        and story_review.get("decision") == "failed"
    )
    if story_review_failed:
        first_sid = manifest.shots[0].id if manifest.shots else "shot-01"
        blocking_list = story_review.get("blocking_issues") or []
        summary_msg = str(story_review.get("summary") or "整集盲审剧本不通过")
        repair_suggestions.append(
            {
                "priority": "P0",
                "scope": "blind_story_review",
                "shot_id": first_sid,
                "code": "BLIND_STORY_REVIEW_FAILED",
                "issue": summary_msg,
                "suggested_fix": f"根据 diagnostics/story_review.json 的 {len(blocking_list)} 条阻断问题修订剧本后再重审。",
                "recommended_tool": "story_review_story",
            }
        )

    p0_count = sum(1 for r in repair_suggestions if r["priority"] == "P0")
    genre_coverage = round(len(genre_hits) / len(checklist), 2) if checklist else 1.0
    readiness_score = max(
        0,
        min(
            100,
            int(round(shot_audit["average_score"] * 0.7 + genre_coverage * 100 * 0.3))
            - int(causal_audit.get("error_count") or 0) * 10
            - int(story_structure.get("error_count") or 0) * 10,
        ),
    )
    human_checkpoints = build_human_signoff_checklist(
        manifest,
        genre_key=genre_key,
        genre_gaps=genre_gaps,
        shot_audit=shot_audit,
    )
    human_checkpoints.insert(
        0,
        {
            "gate_id": "human_gate_blind_story_review",
            "stage": "pre_storyboard",
            "title": "剥离技术字段的整集纯故事与对白盲审",
            "must_confirm_before": "keyframe_generation",
            "questions": [
                "陌生观众不看机位和英文提示词，能否在前 3 镜看懂冲突钩子、认同人物动机，且没有连续站桩念设定？",
            ],
            "status": (
                "blocked"
                if story_review_failed
                else (
                    "ready_for_signoff"
                    if (story_review.get("fresh") and story_review.get("decision") == "passed")
                    else "needs_review"
                )
            ),
        },
    )

    # 5) Auto-recall relevant Craft Cards from local ChromaDB vector corpus if present
    corpus_references: list[dict[str, Any]] = []
    resolved_corpus_dir = (
        Path(corpus_dir)
        if corpus_dir
        else (Path(server_flywheel_dir) / "chroma_corpus" if server_flywheel_dir else Path(".flywheel/chroma_corpus"))
    )
    if resolved_corpus_dir.is_dir():
        try:
            from .corpus_store import ScriptCorpusStore

            store = ScriptCorpusStore(persist_dir=resolved_corpus_dir, embed_backend=corpus_embed_backend)
            if store.stats().get("total_cards", 0) > 0:
                query_seeds: list[tuple[str, str | None]] = []
                for g in genre_gaps[:3]:
                    gid = g.get("gap_id", "")
                    ctype = (
                        "warmth_beat" if "warmth" in gid or "grounding" in gid
                        else ("combat_causality" if "combat" in gid else ("world_hook" if "premise" in gid else "dialogue_duel"))
                    )
                    query_seeds.append((f"{g.get('label', '')} {g.get('advice', '')}", ctype))
                if not query_seeds:
                    query_seeds.append((full_script_blob[:200] or manifest.story or manifest.project_id, "dialogue_duel"))
                seen_cids: set[str] = set()
                for q_txt, ctype in query_seeds:
                    hits = store.search(q_txt, genre=genre_key, card_type=ctype, top_k=2).get("matches") or []
                    if not hits:
                        hits = store.search(q_txt, genre=None, card_type=None, top_k=2).get("matches") or []
                    for h in hits:
                        cid = str(h.get("card_id") or "")
                        if cid and cid not in seen_cids:
                            seen_cids.add(cid)
                            corpus_references.append(h)
        except Exception:
            corpus_references = []

    rehearsal_brief_prompt = (
        f"请对工程 {manifest.project_id}（题材：{genre_key}，共 {len(manifest.shots)} 镜）执行「成片质量剧本预演」。\n"
        f"当前预演就绪分：{readiness_score}/100（P0 阻断项 {p0_count} 个，题材要素覆盖率 {int(genre_coverage * 100)}%）。\n"
        f"历史成片 Demo 教训（来自质量飞轮）：{demo_lessons[:5]}\n"
        f"题材缺失项：{genre_gaps}\n"
        f"单镜硬伤与预警：{repair_suggestions[:8]}\n"
        f"向量库召回参考戏剧卡片（{len(corpus_references)} 张）：{[r.get('card', {}).get('title') for r in corpus_references[:5]]}\n"
        f"开拍前必须由人确认的审查节点（{len(human_checkpoints)} 项）：{[c['title'] for c in human_checkpoints]}\n"
        "请按 P0 -> P1 顺序给出具体剧本修改方案，并直接调用 story_patch_script_beat 或 story_insert_bridge_shot 补齐漏洞；涉及世界观定调、角色阶段锁定与素材片选型的节点必须先交人工确认后再批量生图与渲染。"
    )

    return {
        "schema": SCRIPT_REHEARSAL_SCHEMA,
        "project_dir": str(root),
        "project_id": manifest.project_id,
        "genre": genre_key,
        "ready_for_production": (
            p0_count == 0
            and len(genre_gaps) == 0
            and bool(causal_audit.get("ok"))
            and bool(beat_sheet_audit.get("ok", True))
            and bool(story_structure.get("ok", True))
            and not story_review_failed
        ),
        "readiness_score": readiness_score,
        "genre_coverage": genre_coverage,
        "genre_hits": genre_hits,
        "genre_gaps": genre_gaps,
        "human_review_checkpoints": human_checkpoints,
        "corpus_references_count": len(corpus_references),
        "corpus_references": corpus_references,
        "demo_lessons_count": len(demo_lessons),
        "demo_lessons": demo_lessons,
        "p0_blocking_count": p0_count,
        "repair_suggestions": repair_suggestions,
        "causal_graph_audit": causal_audit,
        "beat_sheet_audit": beat_sheet_audit,
        "blind_story_structure": story_structure,
        "story_review": story_review,
        "shot_audit": shot_audit,
        "rehearsal_brief_prompt": rehearsal_brief_prompt,
    }


def audit_full_drama_beat_sheet(manifest: ProjectManifest) -> dict[str, Any]:
    """Audit full-length episode (2-3 min) structure, 4-phase beat sheet, cold-viewer show-before-tell, and strict isolation."""
    pkg = manifest.story_package if isinstance(manifest.story_package, dict) else {}
    shots = list(manifest.shots or [])
    fmt = str(pkg.get("drama_format") or "").strip().lower()
    has_rendered_videos = any(bool((getattr(s, "assets", None) or {}).get("video")) for s in shots)
    implicit_full_episode = (
        fmt not in {"short_clip", "micro", "teaser"}
        and (bool(pkg.get("episode_id")) or len(shots) >= 24)
        and not has_rendered_videos
    )
    if fmt != "full_episode" and not implicit_full_episode:
        return {"enforced": False, "ok": True, "errors": [], "warnings": []}

    from .cinematic_rules import audit_chapter_continuity_and_dialogue

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    shot_ids = {s.id: idx for idx, s in enumerate(shots)}
    total_dur = sum(float(s.duration or ((s.scene_context or {}).get("frames", 0) / 24.0)) for s in shots)

    if len(shots) < 28 or total_dur < 120.0:
        errors.append(
            {
                "code": "EPISODE_TOO_BRIEF_TRAILER_SYNDROME",
                "shot_id": shots[0].id if shots else "shot-01",
                "message": f"正式漫剧单集仅有 {len(shots)} 镜 / {total_dur:.1f}s，未达到 >=28 镜与 >=120s 完整演透门槛，易成预告片碎剪。",
                "fix_hint": "按分场节拍表补齐日常铺垫、冲突导火索、1v1三拍交锋与战后余波至 30-40 镜。",
            }
        )

    beat_sheet = pkg.get("beat_sheet")
    required_phases = ("setup_equilibrium", "inciting_conflict", "escalation_clash", "cost_and_aftermath")
    if not isinstance(beat_sheet, dict):
        errors.append(
            {
                "code": "MISSING_FOUR_PHASE_BEAT_SHEET",
                "shot_id": shots[0].id if shots else "shot-01",
                "message": "story_package 缺少 4 阶段分场节拍表 beat_sheet。",
                "fix_hint": "在 story_package.beat_sheet 中写入 setup_equilibrium / inciting_conflict / escalation_clash / cost_and_aftermath。",
            }
        )
    else:
        for phase in required_phases:
            pobj = beat_sheet.get(phase)
            if not isinstance(pobj, dict):
                errors.append(
                    {
                        "code": "MISSING_BEAT_SHEET_PHASE",
                        "shot_id": shots[0].id if shots else "shot-01",
                        "message": f"beat_sheet 缺少阶段 `{phase}`。",
                        "fix_hint": f"补充 `{phase}` 的 objective / obstacle / visual_proof / shots。",
                    }
                )
                continue
            pshots = pobj.get("shots") or []
            if len(pshots) < 4:
                errors.append(
                    {
                        "code": "THIN_BEAT_SHEET_PHASE",
                        "shot_id": str(pshots[0]) if pshots else "shot-01",
                        "message": f"阶段 `{phase}` 仅安排 {len(pshots)} 镜 (<4 镜)，难以演透局部因果。",
                        "fix_hint": f"将 `{phase}` 扩展至至少 4 镜。",
                    }
                )
            for req_field in ("objective", "obstacle", "visual_proof"):
                if not str(pobj.get(req_field) or "").strip():
                    errors.append(
                        {
                            "code": "INCOMPLETE_BEAT_SHEET_PHASE_METADATA",
                            "shot_id": str(pshots[0]) if pshots else "shot-01",
                            "message": f"阶段 `{phase}` 缺少 `{req_field}` 说明。",
                            "fix_hint": f"写清该场戏的 `{req_field}`。",
                        }
                    )

    for entry in pkg.get("cold_viewer_terms") or []:
        if isinstance(entry, dict):
            term = str(entry.get("term") or "").strip()
            shown_sid = str(entry.get("shown_by_shot") or "").strip()
        else:
            term = str(entry or "").strip()
            shown_sid = ""
        if not term:
            continue
        first_spoken_idx: int | None = None
        for idx, sh in enumerate(shots):
            dlg_blob = " ".join(
                str(d.get("text") or "") for d in (sh.dialogue_lines or []) if isinstance(d, dict)
            ) + " " + str(sh.narration or "")
            if term in dlg_blob:
                first_spoken_idx = idx
                break
        shown_idx = shot_ids.get(shown_sid) if shown_sid in shot_ids else None
        if shown_idx is None:
            for idx, sh in enumerate(shots):
                ctx = sh.scene_context if isinstance(sh.scene_context, dict) else {}
                vis = f"{sh.text} {ctx.get('visual_action', '')} {ctx.get('continuity', '')}"
                if term in vis and _CONCRETE_ACTION_RE.search(vis):
                    shown_idx = idx
                    break
        if shown_idx is None:
            errors.append(
                {
                    "code": "COLD_VIEWER_UNSHOWN_PREMISE",
                    "shot_id": shots[first_spoken_idx].id if first_spoken_idx is not None else "shot-01",
                    "message": f"核心世界观词汇 `{term}` 从未通过可见动作画面演示，仅靠台词强行说出，陌生观众看不懂。",
                    "fix_hint": f"在对白提及 `{term}` 前补入具象视觉演示镜头并在 cold_viewer_terms 标明 shown_by_shot。",
                }
            )
        else:
            shown_sh = shots[shown_idx]
            s_ctx = shown_sh.scene_context if isinstance(shown_sh.scene_context, dict) else {}
            s_vis = f"{shown_sh.text} {s_ctx.get('visual_action', '')} {s_ctx.get('continuity', '')}"
            if not _CONCRETE_ACTION_RE.search(s_vis):
                errors.append(
                    {
                        "code": "COLD_VIEWER_UNSHOWN_PREMISE",
                        "shot_id": shown_sh.id,
                        "message": f"词汇 `{term}` 的演示镜 {shown_sh.id} 缺少具体物理动作（_CONCRETE_ACTION_RE）。",
                        "fix_hint": f"在 {shown_sh.id} 中写出具体可见物理动作展示 `{term}`。",
                    }
                )
            elif first_spoken_idx is not None and shown_idx > first_spoken_idx:
                errors.append(
                    {
                        "code": "COLD_VIEWER_UNSHOWN_PREMISE",
                        "shot_id": shots[first_spoken_idx].id,
                        "message": f"词汇 `{term}` 在 {shots[first_spoken_idx].id} 先被嘴上说出，直到 {shown_sh.id} 才首次视觉展示（违反先演后说）。",
                        "fix_hint": f"将 `{term}` 的视觉演示镜调到 {shots[first_spoken_idx].id} 之前或同镜优先展示。",
                    }
                )

    strict_issues = audit_chapter_continuity_and_dialogue(
        shots,
        character_bible=manifest.character_bible,
        strict_single_speaker=True,
    )
    for ci in strict_issues:
        errors.append(
            {
                "code": ci["code"],
                "shot_id": str(ci.get("shot_id") or "shot-01"),
                "message": str(ci.get("detail") or ci["code"]),
                "fix_hint": "改为单人主讲/过肩单面隔离或1v1原子三拍动作分切。",
            }
        )

    return {
        "enforced": True,
        "ok": len(errors) == 0,
        "total_shots": len(shots),
        "total_duration_sec": round(total_dur, 2),
        "error_count": len(errors),
        "errors": errors,
        "warnings": warnings,
    }


def _collect_bible_names(character_bible: Any) -> set[str]:
    names: set[str] = set()
    if not isinstance(character_bible, dict):
        return names
    for k, v in character_bible.items():
        ks = str(k).strip()
        if ks:
            names.add(ks)
        if isinstance(v, dict):
            n = str(v.get("name") or "").strip()
            if n:
                names.add(n)
            for alias in v.get("aliases") or []:
                al = str(alias).strip()
                if al:
                    names.add(al)
    return names


def audit_keyframe_story_readiness(manifest: Any) -> dict[str, Any]:
    """Verify every shot has an on-disk, visually approved keyframe and coherent speaker framing."""
    from .lipsync import classify_shot_speech_delivery

    shots = list(getattr(manifest, "shots", None) or [])
    bible = getattr(manifest, "character_bible", None)
    bible_names = _collect_bible_names(bible)
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    for shot in shots:
        sid = str(getattr(shot, "id", "") or "").strip()
        assets = getattr(shot, "assets", None)
        assets = assets if isinstance(assets, dict) else {}
        ctx = getattr(shot, "scene_context", None)
        ctx = ctx if isinstance(ctx, dict) else {}

        img_raw = str(assets.get("image") or "").strip()
        if not img_raw or not Path(img_raw).is_file():
            errors.append(
                {
                    "shot_id": sid,
                    "code": "MISSING_KEYFRAME",
                    "message": f"镜头 {sid} 缺少可读的首帧静帧文件",
                }
            )
        if ctx.get("keyframe_visual_approved") is not True:
            errors.append(
                {
                    "shot_id": sid,
                    "code": "KEYFRAME_UNAPPROVED",
                    "message": f"镜头 {sid} 尚未完成静帧故事与细节人工/视觉确认 (keyframe_visual_approved != True)",
                }
            )

        delivery = classify_shot_speech_delivery(shot, bible)
        if delivery == "on_screen_dialogue":
            speaker = str(getattr(shot, "speaker", "") or "").strip()
            if not speaker:
                for line in getattr(shot, "dialogue_lines", None) or []:
                    if isinstance(line, dict):
                        speaker = str(line.get("speaker") or "").strip()
                        if not speaker and "：" in str(line.get("text") or ""):
                            speaker = str(line["text"]).split("：", 1)[0].strip()
                        if speaker:
                            break
            if speaker:
                if bible_names and speaker not in bible_names:
                    warnings.append(
                        {
                            "shot_id": sid,
                            "code": "SPEAKER_NOT_IN_CHARACTER_BIBLE",
                            "speaker": speaker,
                            "message": f"露脸对白说话人 {speaker!r} 未登记在 character_bible 中",
                        }
                    )
                scene_blob = " ".join(
                    str(part or "")
                    for part in (
                        getattr(shot, "text", ""),
                        ctx.get("visual_action"),
                        ctx.get("continuity"),
                        ctx.get("location"),
                        ctx.get("characters"),
                    )
                )
                if speaker not in scene_blob:
                    warnings.append(
                        {
                            "shot_id": sid,
                            "code": "SPEAKER_MISSING_FROM_SCENE_CONTEXT",
                            "speaker": speaker,
                            "message": f"露脸对白说话人 {speaker!r} 未在镜头描述/scene_context 中体现，易发生说话人缺失",
                        }
                    )

    return {
        "schema": "keyframe-story-readiness/v1",
        "ok": len(errors) == 0,
        "total_shots": len(shots),
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
    }
