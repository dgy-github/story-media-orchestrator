"""Pre-production story causal knowledge graph builder and fail-closed video gate.

Enforces the screenplay-first engineering discipline:
    Write script -> Build & inspect causal Knowledge Graph -> Pass "cause before effect" gate -> Allow video rendering.
"""
from __future__ import annotations

from datetime import datetime, timezone
import html
import json
from pathlib import Path
import re
from typing import Any

from .atomic_io import atomic_write_json, atomic_write_text
from .manifest import ProjectManifest, Shot

STORY_CAUSAL_GRAPH_SCHEMA = "story-causal-graph/v1"
CAUSAL_GRAPH_FILENAME = "causal_graph.json"
CAUSAL_GRAPH_HTML_REL = Path("diagnostics") / "causal_graph.html"


class CausalGateBlocked(RuntimeError):
    """Raised when pre-video causal knowledge-graph validation fails."""


_PROP_FAMILIES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("flatbread", "粗粮饼/干粮", re.compile(r"(?:粗粮硬饼|粗粮麦饼|麦饼|硬饼|粗饼|干粮|烧饼|馒头|饼)")),
    ("village_seal", "旧铜村印", re.compile(r"(?:无字旧铜村印|旧铜村印|无字铜村印|无字铜印|铜村印|铜印|村印)")),
    ("charred_wood", "暗金纹焦木", re.compile(r"(?:焦黑碎木|焦黑残木|暗金纹焦木|金纹焦木|焦木金纹|焦木)")),
    ("bamboo_scroll", "竹简/残简", re.compile(r"(?:无字古竹简|无字竹简|残简|竹简|黄庭)")),
    ("crowbar", "粗铁撬棍", re.compile(r"(?:粗铁撬棍|铁撬棍|撬棍)")),
    ("ancient_sword", "古剑", re.compile(r"(?:壁上古剑|古铁剑|古剑|佩剑)")),
    ("medicine_bowl", "药碗", re.compile(r"(?:粗陶药碗|苦药碗|药碗)")),
    ("wooden_ladle", "木瓢", re.compile(r"(?:磨白木瓢|磨旧木瓢|木瓢)")),
)

# Props explicitly introduced in shot text (showing where/how the character got them).
_PROP_INTRO_VERBS_RE = re.compile(
    r"(?:摸出|掏出|取出|扯出|抽出|捡出|掘出|刨出|递来|递给|塞进|塞入|塞给|捧着|抱来|送上|锁住|盯住|"
    r"挂着|佩戴|带着|拿着|端起|端着|按着|按住|放在|拍在|置着)"
)
# Callback/return phrasing implying the prop must already have been shown in an earlier shot.
_PROP_CALLBACK_RE = re.compile(
    r"(?:别塞回|塞回来|按回|还回|还给|拿回|交回|拍回|再拿出|掏出先前|把.{0,14}(?:饼|铜印|村印|焦木|撬棍).{0,10}(?:按回|塞回|递回))"
)

_GATE_BLOCKED_RE = re.compile(r"(?:不得入城|铁门.{0,6}栓死|城门.{0,6}栓死|闭门拒|逼退|挡在门外)")
_INTERIOR_VENUE_RE = re.compile(r"(?:县衙|城内|府内|府衙|大殿内|官衙)")
_ENTRY_BRIDGE_RE = re.compile(
    r"(?:潜入|钻入|钻进|溜进|混进|翻墙|运粮偏门|运粮小门|侧门.{0,12}(?:溜|钻|滑)|打开城门|放行)"
)

_LEFT_BEHIND_RE = re.compile(
    r"(?:拦在原处|留在(?:村|原处|家里|老家)|守着村里|你守着|只剩(?P<who>[\u4e00-\u9fff]{2,4})(?:立在|留在|守在))"
)
_ARRIVAL_EXPLAIN_RE = re.compile(
    r"(?:追来|赶来|连夜|一路追|逃出|翻过.{0,10}赶|闪回|回忆|昨夜.{0,12}(?:掘|跑|追))"
)

_QUOTE_SPAN_RE = re.compile(r'[“"「][^”"」]*[”"」]')
_DAY_TIME_RE = re.compile(r"(?:清晨|晨光|白雾|惨白雾|曙光|冷晨光|早风|白日|正午|烈日|晒场|茶棚)")
_NIGHT_TIME_RE = re.compile(r"(?:深夜|黑夜|夜雨|夜色浓|浓如墨汁|荒山夜|夜间|月夜)")
_TIME_TRANSITION_RE = re.compile(
    r"(?:入夜|天黑|黄昏|暮色|暮雨|熬到|直到夜|次日|天明|天亮|两天两夜|日夜兼程|苏醒|醒来|闪回|昨晚|昨夜|一夜|将灭油灯|黑下来|天色.{0,6}(?:沉|暗|黑))"
)


def _strip_quotes(text: str) -> str:
    return _QUOTE_SPAN_RE.sub("", text or "")


def _shot_blobs(shot: Shot) -> tuple[str, str, str, str]:
    ctx = shot.scene_context if isinstance(shot.scene_context, dict) else {}
    location = str(ctx.get("location") or "").strip()
    visual_action = str(ctx.get("visual_action") or "").strip()
    prop_anchor = str(ctx.get("prop_anchor") or "").strip()
    continuity = str(ctx.get("continuity") or "").strip()
    dial_texts = []
    speakers: list[str] = []
    for item in shot.dialogue_lines or []:
        if isinstance(item, dict):
            sp = str(item.get("speaker") or "").strip()
            tx = str(item.get("text") or "").strip()
            if sp and sp not in speakers:
                speakers.append(sp)
            if tx:
                dial_texts.append(tx)
        elif isinstance(item, str) and item.strip():
            dial_texts.append(item.strip())
    nar = str(shot.narration or "").strip()
    choreo = ctx.get("action_choreography") if isinstance(ctx.get("action_choreography"), dict) else {}
    motion_arc = str(choreo.get("motion_arc") or "").strip()
    handoff_end = str(choreo.get("handoff_end") or "").strip()
    all_text = " ".join(
        p for p in (shot.text, visual_action, motion_arc, handoff_end, prop_anchor, nar, " ".join(dial_texts)) if p
    )
    scene_desc = " ".join(
        p
        for p in (
            location,
            continuity,
            _strip_quotes(shot.text),
            _strip_quotes(visual_action),
            _strip_quotes(motion_arc),
            _strip_quotes(handoff_end),
            _strip_quotes(nar),
        )
        if p
    )
    return all_text, scene_desc, location, "、".join(speakers)


def _location_zone(location: str, act: str) -> str:
    blob = f"{location} {act}"
    if any(k in blob for k in ("陆家村", "晒场", "老槐树", "土屋", "枯杨", "村口", "枯井")):
        return "陆家村"
    if any(k in blob for k in ("青石关", "县衙", "流民棚", "流民窝棚")):
        return "青石关"
    if any(k in blob for k in ("仙宗", "白玉", "茶棚")):
        return "三爬仙宗"
    if any(k in blob for k in ("北山", "矿炉", "采气", "石闸")):
        return "北山采气炉"
    if any(k in blob for k in ("道观", "破观", "荒山")):
        return "荒山破道观"
    return location or act or "主线场景"


def _extract_props_in_shot(text: str) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for pid, label, pat in _PROP_FAMILIES:
        if pat.search(text):
            found.append((pid, label))
    return found


def _known_character_names(manifest: ProjectManifest) -> list[str]:
    names: list[str] = []
    bible = manifest.character_bible if isinstance(manifest.character_bible, dict) else {}
    for k, v in bible.items():
        ks = str(k).strip()
        if ks and ks not in names and ks not in {"旁白", "村民"}:
            names.append(ks)
        if isinstance(v, dict):
            nm = str(v.get("name") or "").strip()
            if nm and nm not in names and nm not in {"旁白", "村民"}:
                names.append(nm)
    for shot in manifest.shots:
        for item in shot.dialogue_lines or []:
            if isinstance(item, dict):
                sp = str(item.get("speaker") or "").strip()
                if sp and sp not in names and sp not in {"旁白", "画外音", "角色", "村民"}:
                    names.append(sp)
    return names


_THEME_MOTIFS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("heaven_harvest_truth", "暗线伏笔：九重天抽气炼丹真相（香火韭菜→禁纹→采气炉）", re.compile(r"(?:九重天|金气|禁纹|采气炉|炼丹)")),
    ("kneel_vs_self_spark", "精神主线：凡人不跪自修（这口气→跪求无效→黄庭真神）", re.compile(r"(?:胸口这口气|胸口热气|守住胸口|别磕头|跪着等死|磕进黄土|黄庭)")),
    ("village_seal_arc", "信物主线：无字旧铜村印（托孤→血攥→并押立命）", re.compile(r"(?:无字旧铜村印|旧铜村印|无字铜村印|无字铜印|铜村印|铜印|村印)")),
    ("charred_wood_arc", "悬疑伏笔：暗金纹焦木（塌井拾木→散修点破→炉壁同源）", re.compile(r"(?:焦黑碎木|焦黑残木|暗金纹焦木|金纹焦木|焦木金纹|焦木)")),
    ("furnace_slip_arc", "跨集伏笔：《炉狱引气残简》（夺简→空村发誓→留待下集）", re.compile(r"(?:炉狱引气残简|残简)")),
)


def _extract_throughlines_and_foreshadowing(
    shots: list[Shot],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract through-lines, setup->payoff foreshadowing arcs, and unresolved hook errors."""
    n = len(shots)
    half_idx = max(1, n // 2)
    findings: list[dict[str, Any]] = []
    arcs: list[dict[str, Any]] = []

    # 1) Explicit setup / payoff / carry-forward declarations
    planted: dict[str, int] = {}
    paid_off: dict[str, list[int]] = {}
    carried: set[str] = set()
    for idx, shot in enumerate(shots):
        ctx = shot.scene_context if isinstance(shot.scene_context, dict) else {}
        causal = ctx.get("causal") if isinstance(ctx.get("causal"), dict) else {}
        for key in _to_list(causal.get("foreshadows")):
            planted.setdefault(key, idx)
        for key in _to_list(causal.get("pays_off")):
            paid_off.setdefault(key, []).append(idx)
        for key in _to_list(causal.get("carried_to_next_episode")):
            carried.add(key)

    for hook_id, plant_idx in planted.items():
        later_payoffs = [p for p in paid_off.get(hook_id, []) if p > plant_idx]
        if later_payoffs:
            arcs.append(
                {
                    "id": hook_id,
                    "title": f"显式伏笔：{hook_id}",
                    "kind": "explicit_foreshadowing",
                    "status": "closed_in_episode",
                    "setup_shot": shots[plant_idx].id,
                    "payoff_shot": shots[later_payoffs[-1]].id,
                    "shot_ids": [shots[plant_idx].id] + [shots[p].id for p in later_payoffs],
                }
            )
        elif hook_id in carried:
            arcs.append(
                {
                    "id": hook_id,
                    "title": f"跨集伏笔：{hook_id}",
                    "kind": "cross_episode_hook",
                    "status": "carried_to_next_episode",
                    "setup_shot": shots[plant_idx].id,
                    "payoff_shot": None,
                    "shot_ids": [shots[plant_idx].id],
                }
            )
        else:
            findings.append(
                {
                    "severity": "error",
                    "code": "UNRESOLVED_FORESHADOWING",
                    "shot_id": shots[plant_idx].id,
                    "after_shot_id": shots[plant_idx].id,
                    "hook_id": hook_id,
                    "message": f"{shots[plant_idx].id} 埋下伏笔 `{hook_id}`，但后续镜头既未回收（pays_off）也未标明留待下集（carried_to_next_episode）",
                    "fix_hint": "在后半程插入/标注回收该伏笔的镜头（scene_context.causal.pays_off），或显式标为跨集伏笔。",
                }
            )

    # 2) Auto-detected recurring main through-lines across acts
    for tid, title, pat in _THEME_MOTIFS:
        hit_indices: list[int] = []
        hit_acts: set[str] = set()
        for idx, shot in enumerate(shots):
            ctx = shot.scene_context if isinstance(shot.scene_context, dict) else {}
            all_text, _sc, _loc, _sp = _shot_blobs(shot)
            if pat.search(all_text):
                hit_indices.append(idx)
                hit_acts.add(str(ctx.get("act") or shot.scene_id or ""))
        if not hit_indices:
            continue
        span = hit_indices[-1] - hit_indices[0]
        if tid == "furnace_slip_arc":
            arcs.append(
                {
                    "id": tid,
                    "title": title,
                    "kind": "cross_episode_hook",
                    "status": "carried_to_next_episode",
                    "setup_shot": shots[hit_indices[0]].id,
                    "payoff_shot": None,
                    "shot_ids": [shots[i].id for i in hit_indices],
                }
            )
        elif len(hit_indices) >= 2 and (len(hit_acts) >= 2 or span >= max(3, n // 3)):
            arcs.append(
                {
                    "id": tid,
                    "title": title,
                    "kind": "main_throughline",
                    "status": "closed_in_episode",
                    "setup_shot": shots[hit_indices[0]].id,
                    "payoff_shot": shots[hit_indices[-1]].id,
                    "shot_ids": [shots[i].id for i in hit_indices],
                }
            )

    closed_count = sum(1 for a in arcs if a["status"] == "closed_in_episode")
    if n >= 10 and closed_count == 0 and any(True for s in shots):
        # Require at least one narrative spine / setup->payoff thread on multi-act episodes
        findings.append(
            {
                "severity": "error",
                "code": "MISSING_MAIN_THROUGHLINE",
                "shot_id": shots[half_idx].id if shots else None,
                "after_shot_id": None,
                "message": f"剧本共 {n} 镜但缺少贯穿前后半程的主线信物或伏笔回收线（0 条闭环贯穿线）",
                "fix_hint": "请让至少 1 个核心信物/谜团/母题在前中后期呼应回收，或在 causal.foreshadows / pays_off 标注伏笔闭环。",
            }
        )

    return arcs, findings


def _to_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return []


def _parse_knowledge_claims(raw: Any, fallback_actor: str = "*") -> list[tuple[str, str]]:
    """Normalize `causal.learns` / `causal.uses_knowledge` into `(actor, fact_id)` pairs."""
    pairs: list[tuple[str, str]] = []
    if isinstance(raw, dict):
        for actor, facts in raw.items():
            act = str(actor).strip() or fallback_actor
            for fact in _to_list(facts):
                pairs.append((act, fact))
    else:
        for item in _to_list(raw):
            if ":" in item:
                act, fact = item.split(":", 1)
                pairs.append((act.strip() or fallback_actor, fact.strip()))
            elif "：" in item:
                act, fact = item.split("：", 1)
                pairs.append((act.strip() or fallback_actor, fact.strip()))
            else:
                pairs.append((fallback_actor, item))
    return [(a, f) for a, f in pairs if f]


_DESTROY_PROP_HEURISTICS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("crowbar", "粗铁撬棍", re.compile(r"(?:粗铁撬棍|铁撬棍|撬棍).{0,10}(?:齐中崩断|崩断|折断|断成两截)")),
    ("ancient_sword", "古剑", re.compile(r"(?:壁上古剑|古铁剑|古剑|佩剑).{0,10}(?:崩断|折断|碎裂|断成两截)")),
    ("wooden_ladle", "木瓢", re.compile(r"(?:磨白木瓢|磨旧木瓢|木瓢).{0,10}(?:摔碎|崩断|裂开|碎裂)")),
)
_REUSE_DESTROYED_ACTION_RE = re.compile(r"(?:挥|用|抡|握|拿|撬|扛|持)")


def _detect_time_polarity(scene_desc: str, explicit_tod: str = "") -> str | None:
    if explicit_tod:
        low = explicit_tod.strip().lower()
        if low in {"day", "dawn", "morning", "afternoon", "daylight"}:
            return "day_dawn"
        if low in {"night", "midnight", "rain_night"}:
            return "night"
        if low in {"transition", "dusk", "flashback"}:
            return "transition"
    has_night = bool(_NIGHT_TIME_RE.search(scene_desc))
    has_day = bool(_DAY_TIME_RE.search(scene_desc))
    if has_night and not has_day:
        return "night"
    if has_day and not has_night:
        return "day_dawn"
    return None


def build_story_causal_graph(project_dir: str | Path) -> dict[str, Any]:
    """Extract entities, directed causal edges, and timeline transitions from `project.json`."""
    root = Path(project_dir).resolve()
    manifest_path = root / "project.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"project.json not found in {root}")
    manifest = ProjectManifest.load(manifest_path)

    char_names = _known_character_names(manifest)
    nodes: list[dict[str, Any]] = []
    node_ids: set[str] = set()
    edges: list[dict[str, Any]] = []

    def _add_node(nid: str, category: str, label: str, **extra: Any) -> None:
        if nid in node_ids:
            return
        node_ids.add(nid)
        nodes.append({"id": nid, "category": category, "label": label, **extra})

    for idx, shot in enumerate(manifest.shots):
        ctx = shot.scene_context if isinstance(shot.scene_context, dict) else {}
        act = str(ctx.get("act") or "").strip()
        all_text, scene_desc, raw_loc, speakers = _shot_blobs(shot)
        zone = _location_zone(raw_loc, act)
        causal = ctx.get("causal") if isinstance(ctx.get("causal"), dict) else {}

        _add_node(
            f"event:{shot.id}",
            "event",
            f"{shot.id}: {shot.text[:22]}",
            shot_id=shot.id,
            act=act,
            zone=zone,
            speakers=speakers,
        )
        if zone:
            loc_id = f"place:{zone}"
            _add_node(loc_id, "place", zone)
            edges.append({"source": f"event:{shot.id}", "target": loc_id, "relation": "发生于", "shot_id": shot.id})

        if idx > 0:
            prev = manifest.shots[idx - 1]
            cause_from = causal.get("cause_from")
            rel = str(causal.get("relation") or "因果推进")
            src_shot = str(cause_from[0] if isinstance(cause_from, list) and cause_from else (cause_from or prev.id))
            if src_shot != "opening":
                edges.append(
                    {
                        "source": f"event:{src_shot}",
                        "target": f"event:{shot.id}",
                        "relation": rel,
                        "shot_id": shot.id,
                    }
                )

        # Characters active on screen
        explicit_chars = causal.get("present_characters")
        active_chars: list[str] = []
        if isinstance(explicit_chars, list) and explicit_chars:
            active_chars = [str(c).strip() for c in explicit_chars if str(c).strip()]
        else:
            non_quote = _strip_quotes(all_text)
            for cname in char_names:
                if cname in speakers or cname in non_quote:
                    active_chars.append(cname)
        for cname in active_chars:
            cid = f"person:{cname}"
            _add_node(cid, "person", cname)
            edges.append({"source": cid, "target": f"event:{shot.id}", "relation": "出场参与", "shot_id": shot.id})

        # Props mentioned / handed off
        for pid, plabel in _extract_props_in_shot(all_text):
            prop_nid = f"prop:{pid}"
            _add_node(prop_nid, "prop", plabel)
            edges.append({"source": f"event:{shot.id}", "target": prop_nid, "relation": "涉及道具", "shot_id": shot.id})

    return {
        "schema": STORY_CAUSAL_GRAPH_SCHEMA,
        "project_dir": str(root),
        "project_id": manifest.project_id,
        "shot_ids": [s.id for s in manifest.shots],
        "nodes": nodes,
        "edges": edges,
    }


def audit_story_causal_graph(
    project_dir: str | Path,
    *,
    require_explicit_graph: bool = False,
) -> dict[str, Any]:
    """Run deterministic 'cause before effect' causal-chain verification across all shots."""
    root = Path(project_dir).resolve()
    graph = build_story_causal_graph(root)
    manifest = ProjectManifest.load(root / "project.json")
    shots = list(manifest.shots)
    shot_index = {s.id: i for i, s in enumerate(shots)}
    char_names = _known_character_names(manifest)

    findings: list[dict[str, Any]] = []
    seen_props: set[str] = set()
    destroyed_props: dict[str, dict[str, str]] = {}
    known_facts: set[tuple[str, str]] = set()
    left_behind: dict[str, dict[str, Any]] = {}
    active_time: str | None = None
    active_zone: str = ""
    blocked_gate_at: dict[str, Any] | None = None
    distinct_zones: list[str] = []
    zone_transitions = 0
    prev_nonempty_zone = ""
    total_duration_sec = 0.0

    for idx, shot in enumerate(shots):
        ctx = shot.scene_context if isinstance(shot.scene_context, dict) else {}
        act = str(ctx.get("act") or "").strip()
        all_text, scene_desc, raw_loc, speakers = _shot_blobs(shot)
        zone = _location_zone(raw_loc, act)
        causal = ctx.get("causal") if isinstance(ctx.get("causal"), dict) else {}

        # 1) Explicit causal.cause_from validation (no orphan or forward references)
        cause_from = causal.get("cause_from")
        if cause_from is not None:
            refs = cause_from if isinstance(cause_from, list) else [cause_from]
            for ref in refs:
                ref_id = str(ref).strip()
                if not ref_id or ref_id == "opening":
                    continue
                if ref_id not in shot_index or shot_index[ref_id] >= idx:
                    findings.append(
                        {
                            "severity": "error",
                            "code": "ORPHAN_EFFECT_NO_CAUSE",
                            "shot_id": shot.id,
                            "after_shot_id": shots[idx - 1].id if idx > 0 else None,
                            "message": f"{shot.id} 声明的前因节点 `{ref_id}` 不存在或发生在当前镜头之后，违反先因后果原则",
                            "fix_hint": "改为引用前置已发生镜头 ID 或先补充因果桥镜头。",
                        }
                    )

        # 2) Explicit causal.props_used, destroyed-prop reuse (STATUS), & heuristic callback-prop validation
        explicit_intro = {str(x).strip() for x in (causal.get("props_introduced") or []) if str(x).strip()}
        explicit_used = [str(x).strip() for x in (causal.get("props_used") or []) if str(x).strip()]
        is_flashback = bool(re.search(r"(?:闪回|回忆)", scene_desc))
        for p in explicit_used:
            if p in destroyed_props and p not in explicit_intro and not is_flashback:
                dinfo = destroyed_props[p]
                findings.append(
                    {
                        "severity": "error",
                        "code": "DESTROYED_PROP_REUSE",
                        "shot_id": shot.id,
                        "after_shot_id": shots[idx - 1].id if idx > 0 else None,
                        "prop": p,
                        "message": f"{shot.id} 再次使用了已在 {dinfo['shot_id']} 损毁/崩断的道具 `{p}`（状态机冲突）",
                        "fix_hint": f"改为更换新道具、先补充修复镜头，或标为闪回视角。",
                    }
                )
            elif p not in seen_props and p not in explicit_intro:
                findings.append(
                    {
                        "severity": "error",
                        "code": "UNINTRODUCED_PROP_EFFECT",
                        "shot_id": shot.id,
                        "after_shot_id": shots[idx - 1].id if idx > 0 else None,
                        "prop": p,
                        "message": f"{shot.id} 直接使用了前置镜头从未出现/交接的道具 `{p}`",
                        "fix_hint": f"在 {shots[idx - 1].id if idx > 0 else shot.id} 之后插入道具交代/塞给动作的因果桥镜头。",
                    }
                )

        props_here = _extract_props_in_shot(all_text)
        if not is_flashback:
            for pid, plabel in props_here:
                if pid in destroyed_props and pid not in explicit_intro and _REUSE_DESTROYED_ACTION_RE.search(_strip_quotes(all_text)):
                    dinfo = destroyed_props[pid]
                    findings.append(
                        {
                            "severity": "error",
                            "code": "DESTROYED_PROP_REUSE",
                            "shot_id": shot.id,
                            "after_shot_id": shots[idx - 1].id if idx > 0 else None,
                            "prop": plabel,
                            "message": f"{shot.id} 仍在挥用/持用已在 {dinfo['shot_id']} 损毁的道具【{plabel}】",
                            "fix_hint": f"在 {shot.id} 改为使用其他完好道具或先补充修复桥。",
                        }
                    )

        has_callback_phrase = bool(_PROP_CALLBACK_RE.search(all_text))
        has_intro_phrase = bool(_PROP_INTRO_VERBS_RE.search(_strip_quotes(all_text)))
        if has_callback_phrase and not has_intro_phrase:
            for pid, plabel in props_here:
                if pid not in seen_props:
                    findings.append(
                        {
                            "severity": "error",
                            "code": "UNINTRODUCED_PROP_EFFECT",
                            "shot_id": shot.id,
                            "after_shot_id": shots[idx - 1].id if idx > 0 else None,
                            "prop": plabel,
                            "message": f"{shot.id} 出现道具回交/追述动作/台词（涉及【{plabel}】），但前面镜头从未交代该道具从何而来",
                            "fix_hint": f"请在 {shots[idx - 1].id if idx > 0 else shot.id} 后补插一镜交待主角如何拿到/被人塞入【{plabel}】。",
                        }
                    )

        seen_props.update(pid for pid, _ in props_here)
        seen_props.update(explicit_intro)
        for p in explicit_intro:
            destroyed_props.pop(p, None)
        for p in _to_list(causal.get("destroys_props")):
            destroyed_props[p] = {"shot_id": shot.id, "label": p}
        for pid, plabel, dpat in _DESTROY_PROP_HEURISTICS:
            if dpat.search(_strip_quotes(all_text)):
                destroyed_props[pid] = {"shot_id": shot.id, "label": plabel}

        # 2b) Character knowledge continuity (KNOWS edge: no premature secret leaks)
        fallback_actor = (speakers.split("、")[0].strip() if speakers else "") or "*"
        for actor, fact in _parse_knowledge_claims(causal.get("learns"), fallback_actor=fallback_actor):
            known_facts.add((actor, fact))
        for actor, fact in _parse_knowledge_claims(causal.get("uses_knowledge"), fallback_actor=fallback_actor):
            if (actor, fact) not in known_facts and ("*", fact) not in known_facts:
                findings.append(
                    {
                        "severity": "error",
                        "code": "PREMATURE_KNOWLEDGE_LEAK",
                        "shot_id": shot.id,
                        "after_shot_id": shots[idx - 1].id if idx > 0 else None,
                        "character": actor,
                        "fact": fact,
                        "message": f"{shot.id} 中角色【{actor}】提前知晓/使用了尚未得知的情报 `{fact}`（信息差穿帮）",
                        "fix_hint": f"在前置镜头补充 `{actor}` 如何得知 `{fact}`（causal.learns），或推迟该台词。",
                    }
                )

        # 3) Blocked gate -> interior venue teleport check
        is_entry_bridge = bool(_ENTRY_BRIDGE_RE.search(f"{raw_loc} {shot.text} {ctx.get('visual_action', '')}"))
        if blocked_gate_at is not None:
            if is_entry_bridge and not _INTERIOR_VENUE_RE.search(raw_loc):
                blocked_gate_at = None
            elif _INTERIOR_VENUE_RE.search(f"{raw_loc} {shot.text}") and zone == blocked_gate_at["zone"]:
                findings.append(
                    {
                        "severity": "error",
                        "code": "BLOCKED_LOCATION_TELEPORT",
                        "shot_id": shot.id,
                        "after_shot_id": shots[idx - 1].id if idx > 0 else None,
                        "message": (
                            f"{blocked_gate_at['shot_id']} 刚刚描写城门栓死/放箭逼退，{shot.id} 却直接切到已进入【{raw_loc or '城内'}】，"
                            "中间缺少混入/潜入城内的空间过渡镜"
                        ),
                        "fix_hint": f"在 {blocked_gate_at['shot_id']} 与 {shot.id} 之间插入一镜趁夜/趁运粮侧门钻入关内的因果桥。",
                    }
                )
                blocked_gate_at = None
            elif zone != blocked_gate_at["zone"]:
                blocked_gate_at = None

        if _GATE_BLOCKED_RE.search(all_text):
            blocked_gate_at = {"shot_id": shot.id, "zone": zone}

        # 4) Left-behind character teleport check
        non_quote_all = _strip_quotes(all_text)
        active_chars_here: list[str] = []
        for cname in char_names:
            if cname in speakers or cname in non_quote_all:
                active_chars_here.append(cname)

        for cname in active_chars_here:
            lb = left_behind.get(cname)
            if lb is not None and zone and lb["zone"] and zone != lb["zone"]:
                window_text = f"{_strip_quotes(shots[idx - 1].text) if idx > 0 else ''} {all_text}"
                if not _ARRIVAL_EXPLAIN_RE.search(window_text):
                    findings.append(
                        {
                            "severity": "error",
                            "code": "TELEPORTING_CHARACTER",
                            "shot_id": shot.id,
                            "after_shot_id": shots[idx - 1].id if idx > 0 else None,
                            "character": cname,
                            "message": (
                                f"角色【{cname}】在 {lb['shot_id']} 已被明确留守在【{lb['zone']}】，"
                                f"{shot.id} 却未交待出发或赶路原因便直接现身【{zone}】"
                            ),
                            "fix_hint": f"在 {shot.id} 之前补充【{cname}】为什么离开【{lb['zone']}】以及连夜赶往【{zone}】的过渡镜。",
                        }
                    )
                left_behind.pop(cname, None)

        if _LEFT_BEHIND_RE.search(all_text):
            for cname in char_names:
                if cname not in non_quote_all:
                    continue
                if re.search(rf"{re.escape(cname)}(?:转身|迈开|大步|独自|头也不回)", all_text):
                    continue
                if re.search(
                    rf"(?:拦住|留下|只剩|把)\s*{re.escape(cname)}|{re.escape(cname)}(?:抱棍|立在|留在|守着|留守)",
                    all_text,
                ):
                    left_behind[cname] = {"shot_id": shot.id, "zone": zone}

        # 5) Day <-> Night unbridged hard cut check
        has_transition = bool(_TIME_TRANSITION_RE.search(scene_desc)) or bool(
            idx > 0 and _TIME_TRANSITION_RE.search(_strip_quotes(shots[idx - 1].text))
        )
        polarity = _detect_time_polarity(scene_desc, str(causal.get("time_of_day") or ""))
        if polarity == "transition" or has_transition:
            active_time = "night" if polarity == "night" else ("day_dawn" if polarity == "day_dawn" else None)
        elif polarity is not None:
            if active_time is not None and polarity != active_time:
                findings.append(
                    {
                        "severity": "error",
                        "code": "DAY_NIGHT_TIME_JUMP",
                        "shot_id": shot.id,
                        "after_shot_id": shots[idx - 1].id if idx > 0 else None,
                        "message": (
                            f"{shots[idx - 1].id} 处于「{'清晨/白日' if active_time == 'day_dawn' else '黑夜'}」，"
                            f"{shot.id} 却在无昼夜/行路过渡下突切为「{'黑夜' if polarity == 'night' else '清晨/白日'}」"
                        ),
                        "fix_hint": f"在 {shots[idx - 1].id} 与 {shot.id} 之间补充入夜/天黑或熬过长夜的过渡镜。",
                    }
                )
            active_time = polarity
        elif zone != active_zone and zone:
            # Keep active_time through continuous exterior travel if no reset happened
            pass
        if zone:
            active_zone = zone
            if zone not in distinct_zones:
                distinct_zones.append(zone)
            if prev_nonempty_zone and zone != prev_nonempty_zone:
                zone_transitions += 1
            prev_nonempty_zone = zone
        frames_val = int(ctx.get("frames") or 0)
        total_duration_sec += (frames_val / 24.0) if frames_val > 0 else float(shot.duration or 4.0)

    # 6) Episode scope & pacing check (block packing too many locations/events into 1 short episode)
    avg_shots_per_zone = round(len(shots) / max(1, len(distinct_zones)), 2)
    pacing_summary = {
        "distinct_zones": distinct_zones,
        "distinct_zone_count": len(distinct_zones),
        "zone_transitions": zone_transitions,
        "avg_shots_per_zone": avg_shots_per_zone,
        "estimated_duration_sec": round(total_duration_sec, 2),
    }
    if len(shots) >= 15 and total_duration_sec <= 240.0 and (
        len(distinct_zones) > 4
        or (len(distinct_zones) >= 3 and avg_shots_per_zone < 6.0)
        or zone_transitions > max(4, len(shots) // 6)
    ):
        findings.append(
            {
                "severity": "error",
                "code": "EPISODE_SCOPE_OVERLOAD",
                "shot_id": None,
                "after_shot_id": None,
                "message": (
                    f"单集（{len(shots)} 镜 / 约 {round(total_duration_sec, 1)}s）硬塞了 {len(distinct_zones)} 个大场景、"
                    f"发生 {zone_transitions} 次跨场景跳切（平均每场景仅 {avg_shots_per_zone} 镜），必然像预告片快进跳跃"
                ),
                "fix_hint": "按「1 集约 2.5–3 分钟 = 只讲透 1 个核心事件、1–2 个连续场景、每场景 >= 6 镜」拆分为多集后再出片。",
            }
        )

    # 7) Main through-lines & foreshadowing setup->payoff gate
    throughlines, throughline_findings = _extract_throughlines_and_foreshadowing(shots)
    findings.extend(throughline_findings)

    # 7) Stale or missing causal_graph.json when strict pre-video gate is enabled
    try:
        from .continuity import prop_continuity
        continuity = prop_continuity(shots)
    except ImportError:
        continuity = {"events": [], "findings": [], "issues": [], "props": {}}
    contracts = [e for e in continuity["events"] if e["evidence"] == "contract"]
    graph_file = root / CAUSAL_GRAPH_FILENAME
    if require_explicit_graph:
        if not graph_file.is_file():
            findings.append(
                {
                    "severity": "error",
                    "code": "MISSING_OR_STALE_CAUSAL_GRAPH",
                    "shot_id": None,
                    "after_shot_id": None,
                    "message": f"缺少已验收落盘的因果知识图谱 {CAUSAL_GRAPH_FILENAME}，严禁直接生成视频",
                    "fix_hint": "先运行 audit-causal-graph --save（或 story_audit_causal_graph）生成并通过因果检查。",
                }
            )
        else:
            try:
                saved = json.loads(graph_file.read_text(encoding="utf-8"))
                old_contracts = [e for e in saved.get("prop_events", []) if e.get("evidence") == "contract"]
                if (saved.get("shot_ids") != graph["shot_ids"] or saved.get("ok") is not True
                        or old_contracts != contracts):
                    findings.append(
                        {
                            "severity": "error",
                            "code": "MISSING_OR_STALE_CAUSAL_GRAPH",
                            "shot_id": None,
                            "after_shot_id": None,
                            "message": f"{CAUSAL_GRAPH_FILENAME} 已过期或未通过（ok={saved.get('ok')}），剧本改动后必须重新通过因果检查",
                            "fix_hint": "重新运行 audit-causal-graph --save 使图谱与当前剧本同步并通过。",
                        }
                    )
            except Exception as exc:
                findings.append(
                    {
                        "severity": "error",
                        "code": "MISSING_OR_STALE_CAUSAL_GRAPH",
                        "shot_id": None,
                        "after_shot_id": None,
                        "message": f"{CAUSAL_GRAPH_FILENAME} 读取失败：{exc}",
                        "fix_hint": "重新运行 audit-causal-graph --save。",
                    }
                )

    findings.extend(continuity["findings"])
    err_count = sum(1 for f in findings if f["severity"] == "error")
    warn_count = sum(1 for f in findings if f["severity"] == "warning")
    return {
        "schema": STORY_CAUSAL_GRAPH_SCHEMA,
        "project_dir": str(root),
        "project_id": manifest.project_id,
        "ok": err_count == 0,
        "error_count": err_count,
        "warning_count": warn_count,
        "shot_count": len(shots),
        "shot_ids": graph["shot_ids"],
        "node_count": len(graph["nodes"]),
        "edge_count": len(graph["edges"]),
        "throughline_count": len(throughlines),
        "throughlines": throughlines,
        "pacing_summary": pacing_summary,
        "prop_events": continuity["events"],
        "findings": findings,
        "nodes": graph["nodes"],
        "edges": graph["edges"],
    }


def render_causal_graph_html(report: dict[str, Any]) -> str:
    """Render a self-contained interactive Knowledge Graph HTML report from an audit result."""
    payload_json = json.dumps(
        {
            "project_id": report.get("project_id", ""),
            "ok": report.get("ok", False),
            "error_count": report.get("error_count", 0),
            "nodes": report.get("nodes", []),
            "edges": report.get("edges", []),
            "findings": report.get("findings", []),
            "throughlines": report.get("throughlines", []),
            "pacing_summary": report.get("pacing_summary", {}),
        },
        ensure_ascii=False,
    )
    title = html.escape(f"{report.get('project_id', 'story')} - Causal Knowledge Graph")
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }}
    .bar {{ padding: 12px 16px; border-bottom: 1px solid #334155; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }}
    .badge {{ padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
    .ok {{ background: #14532d; color: #86efac; }}
    .bad {{ background: #7f1d1d; color: #fca5a5; }}
    .wrap {{ display: grid; grid-template-columns: 2fr 1fr; gap: 12px; padding: 12px; }}
    svg {{ width: 100%; height: 640px; background: #020617; border: 1px solid #334155; border-radius: 8px; }}
    .panel {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 12px; overflow-y: auto; max-height: 640px; font-size: 13px; }}
    .card {{ background: #0f172a; border: 1px solid #475569; border-radius: 6px; padding: 8px; margin-bottom: 8px; }}
    .err {{ border-color: #ef4444; }}
    @media (max-width: 900px) {{ .wrap {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <div class="bar">
    <strong>{title}</strong>
    <span id="status" class="badge"></span>
  </div>
  <div class="wrap">
    <svg id="svg" viewBox="0 0 1200 700"></svg>
    <div class="panel" id="panel"></div>
  </div>
  <script>
    const DATA = {payload_json};
    const st = document.getElementById("status");
    const pace = DATA.pacing_summary || {{}};
    const paceText = pace.distinct_zone_count ? ` | ${{pace.distinct_zone_count}} 场景 · ${{pace.zone_transitions || 0}} 次跨区 · 约 ${{pace.estimated_duration_sec || 0}}s` : "";
    st.textContent = (DATA.ok ? "因果门禁通过 (0 阻断)" : ("因果门禁拦截: " + DATA.error_count + " 处断链")) + paceText;
    st.className = "badge " + (DATA.ok ? "ok" : "bad");

    const svg = document.getElementById("svg");
    const panel = document.getElementById("panel");
    const events = DATA.nodes.filter(n => n.category === "event");
    const others = DATA.nodes.filter(n => n.category !== "event");
    const pos = {{}};
    events.forEach((n, i) => {{
      const col = i % 6;
      const row = Math.floor(i / 6);
      pos[n.id] = {{ x: 110 + col * 185, y: 120 + row * 125 }};
    }});
    others.forEach((n, i) => {{
      pos[n.id] = {{ x: 100 + (i % 8) * 140, y: 580 + Math.floor(i / 8) * 55 }};
    }});

    const brokenShots = new Set(DATA.findings.map(f => "event:" + f.shot_id));
    let htmlOut = "";
    DATA.edges.forEach(e => {{
      const p1 = pos[e.source], p2 = pos[e.target];
      if (!p1 || !p2) return;
      const isBad = brokenShots.has(e.target) && e.source.startsWith("event:");
      htmlOut += `<line x1="${{p1.x}}" y1="${{p1.y}}" x2="${{p2.x}}" y2="${{p2.y}}" stroke="${{isBad ? "#ef4444" : "#475569"}}" stroke-width="${{isBad ? 2.5 : 1.2}}" stroke-dasharray="${{isBad ? "6 4" : ""}}" />`;
    }});
    const colors = {{ event: "#38bdf8", person: "#f59e0b", prop: "#10b981", place: "#a78bfa" }};
    DATA.nodes.forEach(n => {{
      const p = pos[n.id];
      const c = brokenShots.has(n.id) ? "#ef4444" : (colors[n.category] || "#94a3b8");
      htmlOut += `<circle cx="${{p.x}}" cy="${{p.y}}" r="14" fill="#0f172a" stroke="${{c}}" stroke-width="2.5"></circle>`;
      htmlOut += `<text x="${{p.x}}" y="${{p.y + 26}}" text-anchor="middle" fill="#e2e8f0" font-size="12">${{(n.label || n.id).slice(0, 12)}}</text>`;
    }});
    svg.innerHTML = htmlOut;

    const tlHtml = (DATA.throughlines || []).length
      ? ("<h3>贯穿线与伏笔回收 (" + DATA.throughlines.length + ")</h3>" + DATA.throughlines.map(t =>
          `<div class="card"><strong>${{t.title}}</strong><p>${{t.setup_shot}} → ${{t.payoff_shot || "留待下集"}}（${{t.shot_ids.length}} 镜呼应）</p></div>`
        ).join(""))
      : "";
    panel.innerHTML = tlHtml + "<h3>因果检查结果 (" + DATA.findings.length + ")</h3>" + (
      DATA.findings.length
        ? DATA.findings.map(f => `<div class="card err"><strong>[${{f.code}}] ${{f.shot_id || "ALL"}}</strong><p>${{f.message}}</p><small>${{f.fix_hint}}</small></div>`).join("")
        : "<div class='card'>未检测到断链或未回收伏笔，可以放行生图与视频生成。</div>"
    );
  </script>
</body>
</html>
"""


def save_story_causal_graph(
    project_dir: str | Path,
    *,
    export_html: bool = True,
    html_out: str | Path | None = None,
) -> dict[str, Any]:
    """Audit and persist `<project_dir>/causal_graph.json` plus optional HTML graph view."""
    root = Path(project_dir).resolve()
    report = audit_story_causal_graph(root, require_explicit_graph=False)
    report["generated_at"] = datetime.now(timezone.utc).isoformat()
    out_json = root / CAUSAL_GRAPH_FILENAME
    atomic_write_json(out_json, report)
    report["causal_graph_path"] = str(out_json)
    if export_html:
        target_html = Path(html_out).resolve() if html_out else (root / CAUSAL_GRAPH_HTML_REL)
        target_html.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(target_html, render_causal_graph_html(report), encoding="utf-8")
        report["causal_graph_html_path"] = str(target_html)
    return report


def assert_causal_gate_before_video(project_dir: str | Path) -> dict[str, Any]:
    """Fail-closed hard gate called before video generation."""
    report = audit_story_causal_graph(project_dir, require_explicit_graph=True)
    if not report["ok"]:
        summary = "; ".join(
            f"[{f['code']}] {f.get('shot_id') or 'PROJECT'}: {f['message']}"
            for f in report["findings"][:5]
        )
        raise CausalGateBlocked(
            f"因果知识图谱门禁拦截（共 {report['error_count']} 处断链），禁止进入生视频阶段：{summary}"
        )
    return report
