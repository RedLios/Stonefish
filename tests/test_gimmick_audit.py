"""Unit tests for the SSOT 2-tier (Solid / Soft) gimmick & enemy trait auditor."""

from __future__ import annotations

from typing import Any

from src.sim.gimmick_audit import audit_stage_gimmicks, format_stage_audit_cli
from src.sim.stage import (
    StagePredefinedDevice,
    StageEnemyEntry,
    StageEnemySummary,
    StageProfile,
    StageTileCell,
    StageTileSummary,
    _resolve_stage_enemy_entry,
)


def _make_stage(
    *,
    tile_keys: list[str] = ("tile_road",),
    devices: list[StagePredefinedDevice] = (),
    enemies: list[StageEnemyEntry] = (),
) -> StageProfile:
    cells = [
        StageTileCell(
            row=0,
            col=i,
            tile_key=tk,
            buildable_type="MELEE",
            height_type="LOWLAND",
            passable_mask="ALL",
        )
        for i, tk in enumerate(tile_keys)
    ]
    return StageProfile(
        stage_id="test_stage_01",
        level_id="test/level_01",
        code="T-1",
        name="Test Stage",
        tiles=StageTileSummary(rows=1, cols=max(1, len(cells)), total_tiles=max(1, len(cells))),
        tile_grid=[cells],
        enemies=StageEnemySummary(total_enemies=len(enemies), entries=list(enemies)),
        predefined_devices=list(devices),
    )


def test_device_ssot_solid_vs_soft() -> None:
    # Already-implemented devices in native_bridge must NOT trigger any warning
    clean_stage = _make_stage(
        devices=[
            StagePredefinedDevice(device_id="trap_121_gractrl", row=0, col=0),
            StagePredefinedDevice(device_id="trap_267_xdmac1", row=0, col=0),
            StagePredefinedDevice(device_id="trap_042_tidectrl", row=0, col=0),
        ]
    )
    res_clean = audit_stage_gimmicks(clean_stage, None)
    assert res_clean.is_clean is True
    assert not res_clean.solid_warnings
    assert not res_clean.soft_warnings

    # Hidden unimplemented device -> soft warn only (GUI clean, CLI visible)
    hidden_stage = _make_stage(
        devices=[StagePredefinedDevice(device_id="trap_999_future", row=0, col=0, hidden=True)]
    )
    res_hidden = audit_stage_gimmicks(hidden_stage, None)
    assert res_hidden.is_clean is True
    assert not res_hidden.unsupported_devices
    assert any("trap_999_future" in d for d in res_hidden.soft_devices)

    # Active unimplemented device -> solid warn (GUI + CLI)
    active_stage = _make_stage(
        devices=[StagePredefinedDevice(device_id="trap_999_future", row=0, col=0, hidden=False)]
    )
    res_active = audit_stage_gimmicks(active_stage, None)
    assert res_active.is_clean is False
    assert "trap_999_future" in res_active.unsupported_devices


def test_tile_ssot_solid_vs_soft() -> None:
    # Implemented event tiles + cosmetic marker tile -> clean for GUI, soft warn for CLI
    st_soft = _make_stage(tile_keys=["tile_road", "tile_woodrd", "tile_quicksand", "tile_grvtybtn", "tile_rcm_operator"])
    res_soft = audit_stage_gimmicks(st_soft, None)
    assert res_soft.is_clean is True
    assert not res_soft.unsupported_tiles
    assert res_soft.soft_tiles == ["tile_rcm_operator"]

    # Unimplemented combat tile -> solid warn
    st_solid = _make_stage(tile_keys=["tile_road", "tile_future_unimplemented"])
    res_solid = audit_stage_gimmicks(st_solid, None)
    assert res_solid.is_clean is False
    assert res_solid.unsupported_tiles == ["tile_future_unimplemented"]


def test_rune_ssot_normal_vs_cm_and_cosmetic() -> None:
    level_json: dict[str, Any] = {
        "runes": [
            {"key": "enemy_attribute_mul", "difficultyMask": "ALL", "blackboard": [{"key": "atk", "value": 1.2}]},
            {"key": "level_bgm_change", "difficultyMask": "ALL", "blackboard": []},
            {"key": "env_future_cm_gimmick", "difficultyMask": "FOUR_STAR", "blackboard": []},
        ],
        "globalBuffs": [],
    }
    st = _make_stage()

    # Normal mode: cosmetic rune & CM-only unimplemented rune are soft warnings only
    res_normal = audit_stage_gimmicks(st, level_json, challenge_mode=False)
    assert res_normal.is_clean is True
    assert "level_bgm_change" in res_normal.soft_runes
    assert "env_future_cm_gimmick(CM)" in res_normal.soft_runes

    # Challenge Mode: FOUR_STAR unimplemented rune becomes a solid warning!
    res_cm = audit_stage_gimmicks(st, level_json, challenge_mode=True)
    assert res_cm.is_clean is False
    assert "env_future_cm_gimmick" in res_cm.unsupported_runes
    assert "level_bgm_change" in res_cm.soft_runes


def test_enemy_skill_and_talent_ssot_tracking() -> None:
    enemy_db = {
        "enemy_test_boss": [
            {
                "level": 0,
                "enemyData": {
                    "name": {"m_defined": True, "m_value": "테스트 보스"},
                    "levelType": {"m_defined": True, "m_value": "BOSS"},
                    "attributes": {"maxHp": {"m_defined": True, "m_value": 50000}},
                    "talentBlackboard": [
                        {"key": "evade.prob", "value": 0.3},  # handled by parser
                        {"key": "mystery_aura.radius", "value": 2.5},  # unhandled -> soft
                    ],
                    "skills": [
                        {"prefabKey": "blink", "cooldown": 15.0, "blackboard": [{"key": "dist", "value": 2.0}]},
                        {"prefabKey": "unmodeled_ultimate", "cooldown": 25.0, "blackboard": [{"key": "x", "value": 1.0}]},
                    ],
                },
            }
        ],
        "enemy_test_mob": [
            {
                "level": 0,
                "enemyData": {
                    "name": {"m_defined": True, "m_value": "테스트 일반몹"},
                    "levelType": {"m_defined": True, "m_value": "NORMAL"},
                    "attributes": {"maxHp": {"m_defined": True, "m_value": 3000}},
                    "talentBlackboard": [{"key": "minor_flag.val", "value": 1.0}],
                    "skills": [],
                },
            }
        ],
    }

    boss = _resolve_stage_enemy_entry("enemy_test_boss", 1, 0, None, enemy_db, {}, {})
    assert "unmodeled_ultimate" in boss.unhandled_skills
    assert "blink" not in boss.unhandled_skills
    assert "mystery_aura" in boss.unhandled_talents
    assert "evade" not in boss.unhandled_talents

    mob = _resolve_stage_enemy_entry("enemy_test_mob", 1, 0, None, enemy_db, {}, {})
    assert not mob.unhandled_skills
    assert "minor_flag" in mob.unhandled_talents

    # Mob-only stage: clean for GUI, soft warn for CLI
    res_mob = audit_stage_gimmicks(_make_stage(enemies=[mob]), None)
    assert res_mob.is_clean is True
    assert len(res_mob.soft_warnings) == 1

    # Boss stage: unhandled active skill -> solid warn (GUI + CLI), unparsed talent -> soft warn (CLI)
    res_boss = audit_stage_gimmicks(_make_stage(enemies=[boss]), None)
    assert res_boss.is_clean is False
    assert any(w.category == "enemy" and w.code == "enemy_test_boss" for w in res_boss.solid_warnings)
    assert any(w.category == "enemy" and w.code == "enemy_test_boss" for w in res_boss.soft_warnings)

    # CLI formatter & API payload shape
    cli_txt = format_stage_audit_cli(res_boss)
    assert "[SOLID -" in cli_txt
    assert "[SOFT -" in cli_txt
    api_d = res_boss.to_api_dict()
    assert api_d["is_clean"] is False
    assert len(api_d["solid_warnings"]) >= 1
    assert api_d["soft_warning_count"] >= 1
