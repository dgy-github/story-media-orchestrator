from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from story_media_orchestrator.causal_graph import (
    CausalGateBlocked,
    assert_causal_gate_before_video,
    audit_story_causal_graph,
    save_story_causal_graph,
)
from story_media_orchestrator.cli import main as cli_main
from story_media_orchestrator.manifest import ProjectManifest, Shot
from story_media_orchestrator.mcp_server import create_mcp_server
from story_media_orchestrator.script_audit import rehearse_project_script


def _make_manifest(shots: list[Shot], title: str = "causal_test") -> ProjectManifest:
    m = ProjectManifest.create(title, shots[0].text)
    m.shots = shots
    m.character_bible = {
        "陆南": {"name": "陆南"},
        "阿石": {"name": "阿石"},
        "守军": {"name": "守军"},
        "衙役": {"name": "衙役"},
    }
    return m


def _shot(
    sid: str,
    text: str,
    *,
    location: str,
    visual_action: str = "",
    speaker: str = "",
    line: str = "",
    causal: dict | None = None,
) -> Shot:
    dls = [{"speaker": speaker, "text": line}] if line else []
    ctx = {
        "act": "Act1",
        "location": location,
        "framing": "中景",
        "visual_action": visual_action or text,
        "continuity": "黑发麻衣",
    }
    if causal is not None:
        ctx["causal"] = causal
    return Shot(
        id=sid,
        text=text,
        dialogue_lines=dls,
        subtitle=line or None,
        scene_context=ctx,
    )


def test_unintroduced_prop_and_bridge_fix(tmp_path: Path) -> None:
    proj = tmp_path / "flatbread_case"
    proj.mkdir(parents=True, exist_ok=True)
    m = _make_manifest(
        [
            _shot("S01", "阿石抢过木瓢调侃陆南。", location="陆家村老井旁", speaker="阿石", line="嘴裂成这样还当善人？"),
            _shot("S02", "陆南把半块硬麦饼按回阿石掌心。", location="陆家村老井旁", speaker="陆南", line="你娘还咳着，这饼别塞回来。"),
        ]
    )
    m.save(proj / "project.json")

    rep = audit_story_causal_graph(proj)
    assert rep["ok"] is False
    assert any(f["code"] == "UNINTRODUCED_PROP_EFFECT" and f["shot_id"] == "S02" for f in rep["findings"])

    # Insert bridge shot explaining where the half flatbread came from
    bridge = _shot(
        "S01B",
        "阿石从内襟掏出最后半块粗粮硬饼一把塞进陆南手心。",
        location="陆家村老井旁",
        speaker="阿石",
        line="先垫一口！",
    )
    m.shots.insert(1, bridge)
    m.save(proj / "project.json")

    rep_ok = audit_story_causal_graph(proj)
    assert rep_ok["ok"] is True
    assert rep_ok["error_count"] == 0


def test_blocked_gate_teleport_and_entry_bridge(tmp_path: Path) -> None:
    proj = tmp_path / "gate_case"
    proj.mkdir(parents=True, exist_ok=True)
    m = _make_manifest(
        [
            _shot("S01", "青石关包铁城门栓死，玄甲守军拉弓把饥民逼退。", location="青石关城门外", speaker="守军", line="不得入城！"),
            _shot("S02", "陆南跪在县衙朱门前求粮，遭衙役棍打。", location="青石关县衙朱门", speaker="衙役", line="滚出去！"),
        ]
    )
    m.save(proj / "project.json")

    rep = audit_story_causal_graph(proj)
    assert rep["ok"] is False
    assert any(f["code"] == "BLOCKED_LOCATION_TELEPORT" and f["shot_id"] == "S02" for f in rep["findings"])

    # Insert grain-cart side gate infiltration bridge
    m.shots.insert(
        1,
        _shot("S01B", "夜开运粮偏门放车，陆南伏身贴车轮阴影溜进关内。", location="青石关运粮偏门"),
    )
    m.save(proj / "project.json")
    assert audit_story_causal_graph(proj)["ok"] is True


def test_teleporting_character_and_arrival_bridge(tmp_path: Path) -> None:
    proj = tmp_path / "ashi_case"
    proj.mkdir(parents=True, exist_ok=True)
    m = _make_manifest(
        [
            _shot("S01", "村口岔路陆南反手拦住阿石，只剩阿石抱棍立在土路上。陆南独自大步离开。", location="陆家村口"),
            _shot("S02", "两天两夜后陆南独自走到青石关前。", location="青石关外"),
            _shot("S03", "流民棚旁阿石满脸黑灰冲出来抓住陆南。", location="青石关外流民棚", speaker="阿石", line="村井塌了！"),
        ]
    )
    m.save(proj / "project.json")

    rep = audit_story_causal_graph(proj)
    assert rep["ok"] is False
    assert any(f["code"] == "TELEPORTING_CHARACTER" and f["shot_id"] == "S03" for f in rep["findings"])

    m.shots.insert(
        2,
        _shot("S02B", "闪回昨夜村井崩塌，阿石刨出焦木后连夜翻山追来青石关。", location="陆家村井废墟与山道"),
    )
    m.save(proj / "project.json")
    assert audit_story_causal_graph(proj)["ok"] is True


def test_day_night_jump_and_strict_pre_video_gate(tmp_path: Path, capsys) -> None:
    proj = tmp_path / "daynight_case"
    proj.mkdir(parents=True, exist_ok=True)
    m = _make_manifest(
        [
            _shot("S01", "清晨白雾里陆南走出焦黑村口发誓。", location="陆家村口"),
            _shot("S02", "荒山深夜暴雨里陆南栽倒泥潭昏迷。", location="荒山泥坡"),
        ]
    )
    m.save(proj / "project.json")

    rep = audit_story_causal_graph(proj)
    assert rep["ok"] is False
    assert any(f["code"] == "DAY_NIGHT_TIME_JUMP" and f["shot_id"] == "S02" for f in rep["findings"])

    # Also check rehearse_project_script exposes P0 causal blocking
    reh = rehearse_project_script(proj, genre="xianxia")
    assert reh["ready_for_production"] is False
    assert reh["causal_graph_audit"]["ok"] is False

    # Missing causal_graph.json strictly blocks video gate
    with pytest.raises(CausalGateBlocked):
        assert_causal_gate_before_video(proj)

    # Fix with dusk transition bridge shot
    m.shots.insert(
        1,
        _shot("S01B", "陆南带伤翻山寻仇，天色沉黑入夜后暴雨倾盆砸落。", location="荒山林道"),
    )
    m.save(proj / "project.json")

    # Even with clean script, missing causal_graph.json still blocks strict gate
    with pytest.raises(CausalGateBlocked):
        assert_causal_gate_before_video(proj)

    saved = save_story_causal_graph(proj, export_html=True)
    assert saved["ok"] is True
    assert Path(saved["causal_graph_path"]).is_file()
    assert Path(saved["causal_graph_html_path"]).is_file()

    # Now strict gate passes
    gated = assert_causal_gate_before_video(proj)
    assert gated["ok"] is True

    # Editing shots invalidates saved causal_graph.json until re-saved
    m.shots.append(_shot("S03", "破观里醒来。", location="荒山破观"))
    m.save(proj / "project.json")
    with pytest.raises(CausalGateBlocked):
        assert_causal_gate_before_video(proj)

    # CLI & MCP integration check
    rc = cli_main(["audit-causal-graph", str(proj), "--save"])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["ok"] is True

    core_tools = {t.name for t in asyncio.run(create_mcp_server(profile="core").list_tools())}
    critic_tools = {t.name for t in asyncio.run(create_mcp_server(profile="critic").list_tools())}
    assert "story_audit_causal_graph" in core_tools
    assert "story_audit_causal_graph" in critic_tools


def test_foreshadowing_setup_payoff_and_throughline_gate(tmp_path: Path) -> None:
    proj = tmp_path / "foreshadow_case"
    proj.mkdir(parents=True, exist_ok=True)
    m = _make_manifest(
        [
            _shot(
                "S01",
                "老人把一枚冷青碎玉塞进陆南袖口。",
                location="村口",
                causal={"foreshadows": ["mystery_jade"], "props_introduced": ["mystery_jade"]},
            ),
            _shot("S02", "陆南起身走上山道。", location="山道"),
        ]
    )
    m.save(proj / "project.json")

    rep = audit_story_causal_graph(proj)
    assert rep["ok"] is False
    assert any(f["code"] == "UNRESOLVED_FORESHADOWING" and f["shot_id"] == "S01" for f in rep["findings"])

    # Resolve the hook cleanly via a payoff shot
    m.shots.append(
        _shot(
            "S03",
            "破观壁灯照亮碎玉纹路，沈清微认出这正是仙炉玉符。",
            location="荒山破道观",
            causal={"pays_off": ["mystery_jade"]},
        )
    )
    m.save(proj / "project.json")

    rep_ok = audit_story_causal_graph(proj)
    assert rep_ok["ok"] is True
    assert any(t["id"] == "mystery_jade" and t["status"] == "closed_in_episode" for t in rep_ok["throughlines"])

    # A 10-shot disconnected sketch without any through-line fails MISSING_MAIN_THROUGHLINE
    flat_proj = tmp_path / "no_spine_case"
    flat_proj.mkdir(parents=True, exist_ok=True)
    flat_shots = [_shot(f"F{i:02d}", f"路人甲乙喝了一碗清水，风吹过篱笆。镜头{i}", location=f"地点{i}") for i in range(1, 11)]
    _make_manifest(flat_shots, title="no_spine").save(flat_proj / "project.json")
    flat_rep = audit_story_causal_graph(flat_proj)
    assert flat_rep["ok"] is False
    assert any(f["code"] == "MISSING_MAIN_THROUGHLINE" for f in flat_rep["findings"])


def test_knowledge_leak_and_destroyed_prop_reuse_gate(tmp_path: Path) -> None:
    proj = tmp_path / "knows_status_case"
    proj.mkdir(parents=True, exist_ok=True)
    m = _make_manifest(
        [
            _shot(
                "K01",
                "阿石在山坡上喊住陆南。",
                location="青石关外",
                speaker="阿石",
                line="那是九重天禁纹！",
                causal={"uses_knowledge": {"阿石": ["heaven_rune_secret"]}},
            ),
            _shot("K02", "老散修偷偷告诉陆南与阿石真相。", location="山脚茶棚", causal={"learns": {"阿石": ["heaven_rune_secret"]}}),
            _shot("K03", "粗铁撬棍在重闸下齐中崩断！", location="矿炉左闸", causal={"props_introduced": ["crowbar"]}),
            _shot("K04", "陆南抡起撬棍砸向大门。", location="矿炉通道", causal={"props_used": ["crowbar"]}),
        ]
    )
    m.save(proj / "project.json")

    rep = audit_story_causal_graph(proj)
    assert rep["ok"] is False
    codes = {(f["code"], f["shot_id"]) for f in rep["findings"]}
    assert ("PREMATURE_KNOWLEDGE_LEAK", "K01") in codes
    assert ("DESTROYED_PROP_REUSE", "K04") in codes

    # Fix K01 by planting earlier discovery, and replace broken crowbar in K04 with seized steel blade
    m.shots[0].scene_context["causal"] = {"learns": {"阿石": ["heaven_rune_secret"]}}
    m.shots.append(
        _shot("K05", "茶棚内阿石复述所知禁纹。", location="茶棚", causal={"uses_knowledge": {"阿石": ["heaven_rune_secret"]}})
    )
    m.shots[3] = _shot("K04", "陆南夺过狱卒钢刀劈开木栓。", location="矿炉通道", causal={"props_introduced": ["steel_blade"]})
    m.save(proj / "project.json")

    rep_ok = audit_story_causal_graph(proj)
    assert rep_ok["ok"] is True


def test_episode_scope_overload_blocks_rushed_montage(tmp_path: Path) -> None:
    rushed_dir = tmp_path / "rushed_case"
    rushed_dir.mkdir(parents=True, exist_ok=True)
    rushed_shots = []
    zones = ["陆家村老井", "南山官道", "青石关口", "山腰茶棚", "黑雾密林", "绝巅石台"]
    for idx in range(20):
        loc = zones[idx % len(zones)]
        causal = {"foreshadows": ["seal_arc"]} if idx == 0 else ({"pays_off": ["seal_arc"]} if idx == 19 else {})
        rushed_shots.append(
            _shot(
                f"R{idx+1:02d}",
                f"白发陆南握着无字旧铜村印走过{loc}准备查账（过渡{idx+1}）。",
                location=loc,
                causal=causal,
            )
        )
    _make_manifest(rushed_shots, title="rushed").save(rushed_dir / "project.json")
    rep_rushed = audit_story_causal_graph(rushed_dir)
    assert rep_rushed["ok"] is False
    assert any(f["code"] == "EPISODE_SCOPE_OVERLOAD" for f in rep_rushed["findings"])
    assert rep_rushed["pacing_summary"]["distinct_zone_count"] == 6

    focused_dir = tmp_path / "focused_case"
    focused_dir.mkdir(parents=True, exist_ok=True)
    focused_shots = []
    for idx in range(20):
        loc = "荒山破道观内室" if idx < 15 else "荒山破道观门外石阶"
        causal = {"foreshadows": ["seal_arc"]} if idx == 0 else ({"pays_off": ["seal_arc"]} if idx == 19 else {})
        focused_shots.append(
            _shot(
                f"F{idx+1:02d}",
                f"黑发陆南拿着无字旧铜村印在破观内与沈清微商讨（镜头{idx+1}）。",
                location=loc,
                causal=causal,
            )
        )
    _make_manifest(focused_shots, title="focused").save(focused_dir / "project.json")
    rep_focused = audit_story_causal_graph(focused_dir)
    assert not any(f["code"] == "EPISODE_SCOPE_OVERLOAD" for f in rep_focused["findings"])
    assert rep_focused["pacing_summary"]["distinct_zone_count"] == 1
    assert rep_focused["ok"] is True
