"""Integrity and regression tests for gamedata lock, parsing, vectorization, and similarity."""

from __future__ import annotations

import re

import numpy as np
import pytest
from pydantic import ValidationError

from src.config import ARTIFACTS_DIR, LOCK_FILE
from src.models import OperatorStats
from src.parser import is_playable_operator, parse_operators_from_tables, parse_rarity
from src.similarity import OperatorLookupError, SimilarityEngine
from src.surface import SurfaceEngine
from src.sync import load_lock
from src.vectorizer import load_artifacts, vectorize_operators

SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")


def _sample_raw_operator(
    char_id: str = "char_999_test",
    *,
    name: str = "테스트오퍼",
    appellation: str = "TestOp",
    rarity: object = "TIER_6",
    profession: str = "WARRIOR",
    sub_profession_id: str = "lord",
    position: str = "MELEE",
    max_hp: int = 2500,
    atk: int = 750,
    defense: int = 400,
    magic_resistance: float = 10.0,
    cost: int = 20,
    block_cnt: int = 2,
    attack_speed: float = 100.0,
    base_attack_time: float = 1.3,
    respawn_time: int = 70,
    is_not_obtainable: bool = False,
) -> dict:
    return {
        "name": name,
        "appellation": appellation,
        "rarity": rarity,
        "profession": profession,
        "subProfessionId": sub_profession_id,
        "position": position,
        "isNotObtainable": is_not_obtainable,
        "tagList": ["딜러"],
        "phases": [
            {
                "rangeId": "3-1",
                "maxLevel": 90,
                "attributesKeyFrames": [
                    {
                        "level": 90,
                        "data": {
                            "maxHp": max_hp,
                            "atk": atk,
                            "def": defense,
                            "magicResistance": magic_resistance,
                            "cost": cost,
                            "blockCnt": block_cnt,
                            "attackSpeed": attack_speed,
                            "baseAttackTime": base_attack_time,
                            "respawnTime": respawn_time,
                        },
                    }
                ],
            }
        ],
        "favorKeyFrames": [
            {"level": 50, "data": {"maxHp": 0, "atk": 60, "def": 30, "magicResistance": 0.0}}
        ],
    }


class TestSchemaAndParserUnit:
    def test_parse_rarity_supports_tier_strings_and_legacy_ints(self) -> None:
        assert parse_rarity("TIER_1") == 1
        assert parse_rarity("TIER_6") == 6
        assert parse_rarity(0) == 1
        assert parse_rarity(5) == 6
        with pytest.raises(ValueError):
            parse_rarity("INVALID")

    def test_filters_out_tokens_traps_and_unobtainable_entries(self) -> None:
        assert not is_playable_operator("token_10001_kalts_mon3tr", _sample_raw_operator())
        assert not is_playable_operator("trap_001_crate", _sample_raw_operator())
        assert not is_playable_operator(
            "char_998_npc", _sample_raw_operator(is_not_obtainable=True)
        )
        assert not is_playable_operator(
            "char_997_tok", _sample_raw_operator(profession="TOKEN")
        )
        assert is_playable_operator("char_999_test", _sample_raw_operator())

    def test_pydantic_rejects_corrupt_upstream_stats(self) -> None:
        bad_table = {
            "char_999_bad": _sample_raw_operator(max_hp=-10, base_attack_time=0.0)
        }
        with pytest.raises(ValidationError):
            parse_operators_from_tables(bad_table)

    def test_vectorizer_handles_zero_variance_features_without_nans(self) -> None:
        table = {
            "char_001_a": _sample_raw_operator(
                "char_001_a", name="오퍼A", appellation="OpA", atk=800, max_hp=2600
            ),
            "char_002_b": _sample_raw_operator(
                "char_002_b",
                name="오퍼B",
                appellation="OpB",
                profession="CASTER",
                sub_profession_id="corecaster",
                position="RANGED",
                atk=650,
                max_hp=1500,
                defense=120,
                magic_resistance=20.0,
                block_cnt=1,
            ),
        }
        ops = parse_operators_from_tables(
            table,
            range_table={"3-1": {"grids": [{"row": 0, "col": 0}, {"row": 0, "col": 1}]}},
        )
        bundle = vectorize_operators(ops)

        assert np.all(np.isfinite(bundle.vectors_full))
        assert np.all(np.isfinite(bundle.vectors_stats_only))
        # Every vector row should have unit L2 norm
        norms_full = np.linalg.norm(bundle.vectors_full, axis=1)
        norms_stats = np.linalg.norm(bundle.vectors_stats_only, axis=1)
        assert np.allclose(norms_full, 1.0, atol=1e-6)
        assert np.allclose(norms_stats, 1.0, atol=1e-6)


class TestLockAndArtifactIntegrity:
    def test_lockfile_is_well_formed(self) -> None:
        lock = load_lock(LOCK_FILE)
        assert lock["repo"] == "ArknightsAssets/ArknightsGamedata"
        assert lock["server"] in ("kr", "cn", "en", "jp", "tw")
        assert SHA_PATTERN.match(lock["commit_sha"]), "commit_sha must be a 40-char git SHA"
        assert len(lock["files"]) >= 1
        for rel_path in lock["files"]:
            assert rel_path.startswith(f"{lock['server']}/gamedata/excel/")

    def test_artifacts_match_lockfile_and_pass_integrity_checks(self) -> None:
        lock = load_lock(LOCK_FILE)
        bundle, metadata = load_artifacts(ARTIFACTS_DIR)

        assert metadata.commit_sha == lock["commit_sha"]
        assert metadata.server == lock["server"]
        assert metadata.operator_count == len(bundle.operators)
        assert metadata.operator_count >= 300, "Expected at least 300 playable operators"
        assert len(set(bundle.char_ids)) == len(bundle.char_ids), "Duplicate char_id found"

        # Validate vector array shapes and numerical health
        n = len(bundle.operators)
        pure_stat_dims = sum(
            len(metadata.stat_groups[g]) for g in ("offense", "survivability", "utility")
        )
        assert bundle.vectors_full.shape == (n, metadata.total_dimensions)
        assert bundle.vectors_stats_only.shape == (n, pure_stat_dims)
        assert np.all(np.isfinite(bundle.vectors_full))
        assert np.all(np.isfinite(bundle.vectors_stats_only))
        assert np.allclose(np.linalg.norm(bundle.vectors_full, axis=1), 1.0, atol=1e-5)
        assert np.allclose(
            np.linalg.norm(bundle.vectors_stats_only, axis=1), 1.0, atol=1e-5
        )

        # Every tactical sub-vector group must be finite and unit-normalized
        for g_name in ("offense", "survivability", "utility", "kit", "role"):
            g_mat = bundle.group_vectors[g_name]
            assert g_mat.shape[0] == n
            assert np.all(np.isfinite(g_mat))
            assert np.allclose(np.linalg.norm(g_mat, axis=1), 1.0, atol=1e-5)

        # Every operator record must re-validate cleanly against OperatorStats
        for op in bundle.operators:
            assert isinstance(op, OperatorStats)
            assert op.effective_hp > 0
            assert op.base_attack_time > 0
            assert 1 <= op.rarity <= 6

    def test_similarity_invariants_on_real_artifacts(self) -> None:
        engine = SimilarityEngine.from_artifacts(ARTIFACTS_DIR)

        # Exact char_id lookup (SilverAsh & Amiya)
        comp_self = engine.compare("char_172_svrash", "char_172_svrash")
        assert comp_self.cosine_similarity_full == pytest.approx(1.0, abs=1e-5)
        assert comp_self.cosine_similarity_stats == pytest.approx(1.0, abs=1e-5)

        # Symmetry check
        comp_ab = engine.compare("char_172_svrash", "char_002_amiya")
        comp_ba = engine.compare("char_002_amiya", "char_172_svrash")
        assert comp_ab.cosine_similarity_full == pytest.approx(
            comp_ba.cosine_similarity_full, abs=1e-6
        )
        assert comp_ab.cosine_similarity_stats == pytest.approx(
            comp_ba.cosine_similarity_stats, abs=1e-6
        )

        # Exact weighted-average decomposition invariant across groups
        gw = engine.bundle.group_weights
        num_groups = ("offense", "survivability", "utility")
        expected_stats_sim = sum(
            gw[g] * comp_ab.group_similarities[g] for g in num_groups
        ) / sum(gw[g] for g in num_groups)
        assert comp_ab.cosine_similarity_stats == pytest.approx(
            expected_stats_sim, abs=1e-5
        )

        all_groups = (*num_groups, "kit", "role")
        expected_full_sim = sum(
            gw[g] * comp_ab.group_similarities[g] for g in all_groups
        ) / sum(gw[g] for g in all_groups)
        assert comp_ab.cosine_similarity_full == pytest.approx(
            expected_full_sim, abs=1e-5
        )

        # Querying individual tactical axes works cleanly (including kit)
        for axis in ("offense", "survivability", "utility", "kit"):
            _, axis_matches = engine.find_similar("char_172_svrash", top_k=3, mode=axis)
            assert len(axis_matches) == 3
            axis_scores = [m.cosine_similarity for m in axis_matches]
            assert axis_scores == sorted(axis_scores, reverse=True)

        # Verify parsed skills, blackboard rendering, talents, and kit flags on SilverAsh
        _, svrash = engine.resolve_operator("char_172_svrash")
        assert len(svrash.skills) == 3
        s3 = svrash.skills[2]
        assert s3.name == "진은참"
        assert "200%" in s3.description and "70%" in s3.description
        assert len(svrash.talents) == 2
        assert len(svrash.potentials) == 5
        assert svrash.kit.cap_stealth_reveal == 1.0
        assert svrash.kit.cap_aoe == 1.0
        assert svrash.kit.skill_range_expansion > 0.0

        # Custom group weights matching a single axis reproduce that axis's scores
        _, off_matches = engine.find_similar("char_350_surtr", top_k=3, mode="offense")
        _, custom_matches = engine.find_similar(
            "char_350_surtr",
            top_k=3,
            mode="custom",
            custom_weights={"offense": 2.0, "survivability": 0.0, "utility": 0.0, "role": 0.0},
        )
        assert [m.operator.char_id for m in custom_matches] == [
            m.operator.char_id for m in off_matches
        ]
        assert custom_matches[0].cosine_similarity == pytest.approx(
            off_matches[0].cosine_similarity, abs=1e-5
        )

        # Top-K search returns strictly ordered scores and excludes self
        src, matches = engine.find_similar("char_172_svrash", top_k=5, mode="full")
        assert src.char_id == "char_172_svrash"
        assert len(matches) == 5
        assert all(m.operator.char_id != src.char_id for m in matches)
        scores = [m.cosine_similarity for m in matches]
        assert scores == sorted(scores, reverse=True)

        # Korean name lookup resolves cleanly; ambiguous partial query raises OperatorLookupError
        _, amiya = engine.resolve_operator("아미야")
        assert amiya.char_id == "char_002_amiya"

        with pytest.raises(OperatorLookupError) as exc_info:
            engine.resolve_operator("char_")
        assert len(exc_info.value.candidates) >= 2

    def test_duplicate_exact_name_raises_ambiguity_error(self) -> None:
        table = {
            "char_002_amiya": _sample_raw_operator(
                "char_002_amiya", name="아미야", appellation="Amiya", profession="CASTER", position="RANGED"
            ),
            "char_1001_amiya2": _sample_raw_operator(
                "char_1001_amiya2", name="아미야", appellation="Amiya", profession="WARRIOR", position="MELEE"
            ),
        }
        ops = parse_operators_from_tables(table)
        engine = SimilarityEngine(vectorize_operators(ops))
        with pytest.raises(OperatorLookupError) as exc_info:
            engine.resolve_operator("아미야")
        assert len(exc_info.value.candidates) == 2
        _, guard_amiya = engine.resolve_operator("char_1001_amiya2")
        assert guard_amiya.profession == "WARRIOR"


class TestSurfaceModes:
    def test_multi_phase_parsing_and_exact_interpolation(self) -> None:
        engine = SurfaceEngine.from_artifacts(ARTIFACTS_DIR)
        _, svrash = engine.resolve_operator("char_172_svrash")

        assert len(svrash.phases) == 3  # E0, E1, E2
        max_stats = svrash.stats_at(svrash.max_phase, svrash.max_level, 100)
        assert max_stats["hp"] == pytest.approx(svrash.effective_hp, abs=1e-2)
        assert max_stats["atk"] == pytest.approx(svrash.effective_atk, abs=1e-2)
        assert max_stats["defense"] == pytest.approx(svrash.effective_def, abs=1e-2)
        assert max_stats["magic_resistance"] == pytest.approx(
            svrash.effective_magic_resistance, abs=1e-2
        )

        # Lower level must have strictly smaller HP and ATK than max level within E2
        e2_lv1 = svrash.stats_at(2, 1, 0)
        assert e2_lv1["hp"] < max_stats["hp"]
        assert e2_lv1["atk"] < max_stats["atk"]

    def test_point_to_surface_recovers_exact_point_and_is_bounded_by_surface_distance(
        self,
    ) -> None:
        engine = SurfaceEngine.from_artifacts(ARTIFACTS_DIR)

        # Advanced mode: point vs surfaces (SilverAsh E1 Lv.50, Trust 50%)
        src_pt, pt_matches = engine.match_point_to_surfaces(
            "char_172_svrash", phase=1, level=50, trust=50, top_k=10
        )
        assert src_pt.phase == 1
        assert src_pt.level == 50
        assert src_pt.trust == 50
        assert len(pt_matches) == 10
        dists = [m.distance for m in pt_matches]
        assert dists == sorted(dists)
        for m in pt_matches:
            assert 0.0 < m.closeness <= 1.0
            assert 0 <= m.target.trust <= 100
            spec = m.target.operator.get_phase_spec(m.target.phase)
            assert 1 <= m.target.level <= spec.max_level

        # Normal mode: surface vs surfaces for SilverAsh
        _, surf_matches = engine.find_closest_surfaces("char_172_svrash", top_k=20)
        assert len(surf_matches) == 20
        surf_dists = [m.distance for m in surf_matches]
        assert surf_dists == sorted(surf_dists)

        # Surface-to-surface continuous distance must be <= any fixed point-to-surface distance
        top_pt_target = pt_matches[0].target.operator.char_id
        _, all_surf = engine.find_closest_surfaces("char_172_svrash", top_k=417)
        surf_for_target = next(m for m in all_surf if m.target.operator.char_id == top_pt_target)
        assert surf_for_target.continuous_distance <= pt_matches[0].continuous_distance + 1e-4
