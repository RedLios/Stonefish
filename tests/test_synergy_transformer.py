"""Unit & integration tests for Directional/Distance & Talent Synergy Transformer (`src/synergy_transformer.py`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.ml.clear_records import ClearPlacement, ClearRecord, ClearSquadMember
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.map_patterns import get_or_build_pattern_codebook
from src.core.roster import UserRoster
from src.ml.squad_transformer import compute_loadout_stage_capabilities
from src.core.roster import resolve_operator_spec
from src.sim.stage import StageRepository
from src.ml.synergy_transformer import (
    PAIR_REL_DIM,
    SynergyModelManager,
    compute_directed_pair_relation,
    extract_synergy_profile,
)


def test_faction_and_talent_synergy_profiles_on_real_operators():
    """Verify real parsed faction IDs and talent/trait provider-receiver extraction."""
    engine = LoadoutSimilarityEngine.from_artifacts()

    _, gladiia = engine.resolve_loadout("글래디아", skill_slot=1)
    _, specter2 = engine.resolve_loadout("스펙터 디 언체인드", skill_slot=2)
    _, bagpipe = engine.resolve_loadout("백파이프", skill_slot=3)
    _, myrtle = engine.resolve_loadout("머틀", skill_slot=1)
    _, mudrock = engine.resolve_loadout("머드락", skill_slot=2)
    _, skadi2 = engine.resolve_loadout("스카디 더 커럽팅 하트", skill_slot=2)
    _, ptilopsis = engine.resolve_loadout("프틸롭시스", skill_slot=2)
    _, saria = engine.resolve_loadout("사리아", skill_slot=3)
    _, ifrit = engine.resolve_loadout("이프리트", skill_slot=2)

    p_glad = extract_synergy_profile(gladiia)
    p_sp2 = extract_synergy_profile(specter2)
    p_bp = extract_synergy_profile(bagpipe)
    p_myr = extract_synergy_profile(myrtle)
    p_mud = extract_synergy_profile(mudrock)
    p_sk2 = extract_synergy_profile(skadi2)
    p_pti = extract_synergy_profile(ptilopsis)
    p_sar = extract_synergy_profile(saria)
    p_ifr = extract_synergy_profile(ifrit)

    # Factions parsed from character_table.json
    assert "abyssal" in p_glad.factions
    assert "abyssal" in p_sp2.factions
    assert "abyssal" in p_glad.buff_factions
    assert "abyssal" in p_sp2.buff_factions

    # Profession & SP talents
    assert "PIONEER" in p_bp.buff_professions
    assert p_bp.sp_init_vanguard >= 0.9
    assert p_myr.profession == "PIONEER"
    assert p_pti.sp_auto_aura >= 0.9

    # Unhealable + Bard passive regen
    assert p_mud.cannot_be_healed >= 0.9
    assert p_sk2.passive_regen_unhealable >= 0.9

    # Arts RES shred / Fragile
    assert p_ifr.arts_res_shred >= 0.9
    assert p_sar.sp_targeted_battery >= 0.9


def test_directional_and_distance_spatial_relation_vector():
    """Relative bearing (ahead vs behind) and range overlap change directional/distance features."""
    engine = LoadoutSimilarityEngine.from_artifacts()
    repo = StageRepository()
    stage = repo.load_stage("1-7")
    roster = UserRoster()

    _, skadi2 = engine.resolve_loadout("스카디 더 커럽팅 하트", skill_slot=2)
    _, mudrock = engine.resolve_loadout("머드락", skill_slot=2)
    cap_a = compute_loadout_stage_capabilities(skadi2, stage, resolve_operator_spec(skadi2.operator, roster))
    cap_b = compute_loadout_stage_capabilities(mudrock, stage, resolve_operator_spec(mudrock.operator, roster))
    prof_a = extract_synergy_profile(skadi2)
    prof_b = extract_synergy_profile(mudrock)

    # Mudrock placed 1 tile ahead (Right=0) of Skadi2 vs 5 tiles behind (Left)
    rel_near, reasons_near = compute_directed_pair_relation(
        skadi2,
        mudrock,
        cap_a,
        cap_b,
        prof_a,
        prof_b,
        src_place=(2, 3, 0),
        dst_place=(2, 4, 0),
        stage=stage,
    )
    rel_far, _ = compute_directed_pair_relation(
        skadi2,
        mudrock,
        cap_a,
        cap_b,
        prof_a,
        prof_b,
        src_place=(2, 6, 0),
        dst_place=(2, 1, 2),
        stage=stage,
    )
    assert rel_near.shape == (PAIR_REL_DIM,)
    assert rel_near[4] == 1.0  # has_spatial
    assert rel_near[5] < rel_far[5]  # nearer spatial distance
    assert rel_near[6] > 0.9  # directly ahead of facing direction (cos ~ +1)
    assert rel_far[6] < -0.9  # directly behind facing direction (cos ~ -1)
    assert rel_near[9] > rel_far[9]  # range overlap / ally support coverage higher when adjacent
    assert rel_near[13] >= 0.9  # unhealable + passive regen synergy
    assert any("치료 불가" in r for r in reasons_near)


def test_next_operator_cold_start_synergy_inference(tmp_path: Path):
    """Cold-start next-op inference surfaces authentic Arknights faction & profession synergies."""
    engine = LoadoutSimilarityEngine.from_artifacts()
    repo = StageRepository()
    stage = repo.load_stage("1-7")
    cb = get_or_build_pattern_codebook(repo, force_rebuild=False)
    mgr = SynergyModelManager(engine, model_path=tmp_path / "cold_synergy.pt")

    # 1. Seed Gladiia -> Abyssal Hunters teammates must appear in Top-5!
    _, gladiia = engine.resolve_loadout("글래디아", skill_slot=1)
    sugg_abyssal = mgr.suggest_next_operators(stage, [gladiia], codebook=cb, top_k=8)
    assert len(sugg_abyssal) == 8
    top5_groups = [s.loadout.operator.group_id for s in sugg_abyssal[:5]]
    assert "abyssal" in top5_groups
    assert any(
        any("어비설" in r for r in s.synergy_reasons) for s in sugg_abyssal[:5]
    )

    # 2. Seed Bagpipe -> Vanguard partner must appear in Top-5!
    _, bagpipe = engine.resolve_loadout("백파이프", skill_slot=3)
    sugg_vg = mgr.suggest_next_operators(stage, [bagpipe], codebook=cb, top_k=8)
    assert any(s.loadout.operator.profession == "PIONEER" for s in sugg_vg[:5])
    assert any(any("뱅가드" in r for r in s.synergy_reasons) for s in sugg_vg[:5])


def test_masked_set_training_checkpoint_and_cli(tmp_path: Path):
    """Masked Set Completion training improves/persists checkpoint and `next-op` CLI runs cleanly."""
    from src.main import main as cli_main

    engine = LoadoutSimilarityEngine.from_artifacts()
    repo = StageRepository()
    stage = repo.load_stage("1-7")
    cb = get_or_build_pattern_codebook(repo, force_rebuild=False)

    _, gladiia = engine.resolve_loadout("글래디아", skill_slot=1)
    _, specter2 = engine.resolve_loadout("스펙터 디 언체인드", skill_slot=2)
    _, bagpipe = engine.resolve_loadout("백파이프", skill_slot=3)
    _, myrtle = engine.resolve_loadout("머틀", skill_slot=1)

    rec = ClearRecord(
        stage_id=stage.stage_id,
        stage_code=stage.code,
        squad=[
            ClearSquadMember(char_id=gladiia.operator.char_id, skill_slot=1, phase=2, level=90),
            ClearSquadMember(char_id=specter2.operator.char_id, skill_slot=2, phase=2, level=90),
            ClearSquadMember(char_id=bagpipe.operator.char_id, skill_slot=3, phase=2, level=90),
            ClearSquadMember(char_id=myrtle.operator.char_id, skill_slot=1, phase=2, level=70),
        ],
        cleared=True,
        stars=3,
        placements=[
            ClearPlacement(char_id=myrtle.operator.char_id, row=2, col=4, direction=0, order=0),
            ClearPlacement(char_id=bagpipe.operator.char_id, row=3, col=4, direction=0, order=1),
            ClearPlacement(char_id=gladiia.operator.char_id, row=2, col=5, direction=2, order=2),
            ClearPlacement(char_id=specter2.operator.char_id, row=3, col=5, direction=2, order=3),
        ],
    )

    ckpt = tmp_path / "synergy_test.pt"
    mgr = SynergyModelManager(engine, model_path=ckpt)
    summary = mgr.train_from_records(
        [rec],
        {stage.stage_id: stage},
        codebook=cb,
        epochs=10,
        max_negatives=16,
        save=True,
    )
    assert summary.records_used == 1
    assert summary.masked_samples == 4
    assert ckpt.exists()
    assert summary.top5_recall >= 0.5

    # Reload checkpoint and verify CLI `next-op`
    mgr2 = SynergyModelManager(engine, model_path=ckpt)
    assert mgr2.trained_samples == 4

    rc = cli_main(["next-op", "1-7", "--seed", "글래디아#S1", "-k", "5", "--model", str(ckpt)])
    assert rc == 0
