"""Tests for isolated Custom Benchmark Stage Builder backend, store, catalog, and API."""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.request
from pathlib import Path

import pytest

from src.api.api_http import create_api_server
from src.api.api_server import StonefishApiService
from src.core.config import PROJECT_ROOT
from src.sim.battle_sim import extract_battle_schedule
from src.sim.custom_stage import (
    CUSTOM_TILE_CATALOG,
    CustomStageStore,
    build_enemy_catalog_index,
    get_custom_stage_presets,
    normalize_custom_level_json,
    sanitize_custom_stage_id,
    search_enemy_catalog,
    validate_custom_stage_id,
)
from src.sim.stage import parse_stage_from_level_json

EDB_PATH = PROJECT_ROOT / "data/kr/gamedata/levels/enemydata/enemy_database.json"
EHB_PATH = PROJECT_ROOT / "data/kr/gamedata/excel/enemy_handbook_table.json"


def test_gitignore_ignores_custom_stages_dir() -> None:
    proc = subprocess.run(
        ["git", "check-ignore", "-q", "custom_stages/custom_bench.json"],
        cwd=PROJECT_ROOT,
        check=False,
    )
    assert proc.returncode == 0, "custom_stages/ must be ignored by .gitignore"


def test_custom_stage_id_validation_blocks_traversal() -> None:
    assert sanitize_custom_stage_id("My Test 01") == "custom_my_test_01"
    assert validate_custom_stage_id("custom_bench_01") == "custom_bench_01"
    for bad in ("../escape", "custom_../evil", "main_01-07", "custom_", ""):
        with pytest.raises(ValueError):
            validate_custom_stage_id(bad)


def test_custom_stage_store_crud_and_isolation(tmp_path: Path) -> None:
    store = CustomStageStore(root_dir=tmp_path)
    presets = get_custom_stage_presets()
    assert len(presets) >= 4
    assert len(CUSTOM_TILE_CATALOG) >= 15

    meta, level = store.save_stage(
        stage_id="custom_smoke_test",
        code="BENCH-SMK",
        name="스모크 테스트",
        description="격리 저장 테스트",
        level_json=presets[0]["level_json"],
    )
    assert meta["stage_id"] == "custom_smoke_test"
    assert (tmp_path / "custom_smoke_test.json").is_file()

    listed = store.list_stages()
    assert len(listed) == 1
    assert listed[0]["stage_id"] == "custom_smoke_test"
    assert listed[0]["rows"] == 6
    assert listed[0]["cols"] == 10
    assert listed[0]["total_enemies"] == 5

    loaded_meta, loaded_level = store.load_stage("custom_smoke_test")
    assert loaded_meta["code"] == "BENCH-SMK"
    assert loaded_level["mapData"]["map"] == level["mapData"]["map"]

    assert store.delete_stage("custom_smoke_test") is True
    assert store.list_stages() == []


def test_all_presets_parse_and_extract_schedules() -> None:
    if not EDB_PATH.is_file():
        pytest.skip("local enemy_database.json not present")
    edb = json.loads(EDB_PATH.read_text(encoding="utf-8"))
    ehb = json.loads(EHB_PATH.read_text(encoding="utf-8")) if EHB_PATH.is_file() else {}

    for preset in get_custom_stage_presets():
        norm = normalize_custom_level_json(preset["level_json"])
        stage = parse_stage_from_level_json(
            {"stageId": f"custom_{preset['preset_id']}", "code": preset["code"], "name": preset["name"]},
            norm,
            edb,
            enemy_handbook=ehb,
        )
        sched = extract_battle_schedule(stage, norm)
        assert len(sched.routes) >= 1
        assert len(sched.spawns) >= 1

        if preset["preset_id"] == "yinyang_boom_test":
            by_id = {e.enemy_id: e for e in stage.enemies.entries}
            assert "enemy_2122_dybgzd" in by_id
            assert "enemy_2122_dybgzd_b" in by_id
            assert by_id["enemy_2122_dybgzd"].boom_aura is not None
            assert by_id["enemy_2122_dybgzd"].boom_aura.yin_yang == 1
            assert by_id["enemy_2122_dybgzd"].takes_one_damage_per_hit is True
            assert by_id["enemy_2122_dybgzd_b"].boom_aura is not None
            assert by_id["enemy_2122_dybgzd_b"].boom_aura.yin_yang == 0
            assert by_id["enemy_2122_dybgzd_b"].takes_one_damage_per_hit is True


def test_enemy_catalog_search_finds_dybgzd_and_filters() -> None:
    if not EDB_PATH.is_file():
        pytest.skip("local enemy_database.json not present")
    edb = json.loads(EDB_PATH.read_text(encoding="utf-8"))
    ehb = json.loads(EHB_PATH.read_text(encoding="utf-8")) if EHB_PATH.is_file() else {}
    idx = build_enemy_catalog_index(edb, ehb)
    assert len(idx) > 100

    res = search_enemy_catalog(idx, q="dybgzd", gimmick="BOOM_AURA")
    assert res["total"] >= 1
    assert any(it["enemy_id"] == "enemy_2122_dybgzd" and it["takes_one_damage_per_hit"] for it in res["items"])

    fly_res = search_enemy_catalog(idx, motion="FLY", limit=20)
    assert fly_res["total"] >= 1
    assert all(it["motion"] == "FLY" for it in fly_res["items"])


def test_custom_stage_http_api_isolation_and_engine_parity(tmp_path: Path) -> None:
    if not EDB_PATH.is_file():
        pytest.skip("local enemy_database.json not present")
    svc = StonefishApiService(custom_stage_store=CustomStageStore(root_dir=tmp_path))
    srv = create_api_server(host="127.0.0.1", port=0, service=svc)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()

    base = f"http://127.0.0.1:{port}"

    def _req(method: str, path: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            f"{base}{path}",
            data=data,
            method=method,
            headers={"Content-Type": "application/json"} if data is not None else {},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        cat = _req("GET", "/api/custom-stages/catalog")
        assert len(cat["tiles"]) >= 15
        yy_preset = next(p for p in cat["presets"] if p["preset_id"] == "yinyang_boom_test")

        # Save custom stage via isolated endpoint
        saved = _req(
            "POST",
            "/api/custom-stages",
            {
                "stage_id": "custom_yy_bench",
                "code": "BENCH-YY",
                "name": "량 벤치마크",
                "level_json": yy_preset["level_json"],
            },
        )
        assert saved["meta"]["stage_id"] == "custom_yy_bench"
        assert saved["detail"]["rows"] == 5
        assert saved["detail"]["cols"] == 9

        # Confirm strict isolation: official /api/stages must NOT include custom_yy_bench
        official = _req("GET", "/api/stages?q=BENCH-YY&limit=50")
        assert not any(it["stage_id"] == "custom_yy_bench" for it in official["items"])

        # Confirm custom list contains it
        custom_list = _req("GET", "/api/custom-stages")
        assert [it["stage_id"] for it in custom_list["items"]] == ["custom_yy_bench"]

        # Run benchmark simulation with Rust vs Python parity check on the Yin/Yang Liang stage
        sim = _req(
            "POST",
            "/api/custom-stages/sim",
            {
                "stage_id": "custom_yy_bench",
                "placements": [],
                "compare_engines": True,
                "dt": 0.1,
            },
        )
        assert sim["total_enemies"] == 2
        assert sim["enemies_killed"] == 2  # Yin & Yang Liang collide and detonate each other!
        assert sim["engine_comparison"]["parity_ok"] is True

        # Delete custom stage cleanly
        deleted = _req("DELETE", "/api/custom-stages/custom_yy_bench")
        assert deleted["ok"] is True
        assert _req("GET", "/api/custom-stages")["total"] == 0
    finally:
        srv.shutdown()
        srv.server_close()
