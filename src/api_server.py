"""Headless local HTTP JSON API server bridging ALL Stonefish Core engines to the Web / Electron UI.

Provides full feature parity with the PyQt5 desktop apps (`gui.py`, `gui_surface_tabs.py`,
`map_viewer_app.py`, `map_viewer_ai_panel.py`, `gui_roguelike_hub.py`, `gui_roguelike_copilot.py`,
`live_monitor_app.py`) using Python's stdlib `ThreadingHTTPServer` (zero extra pip deps,
zero PyQt5 imports, 100% read-only Safe Core).
"""

from __future__ import annotations

import base64
import json
import tempfile
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from src.active_learner import (
    ActiveLearningController,
    RecommendedSquadMember,
    TilePlacementHint,
    build_stage_lookup,
    create_manual_placement_hint,
    infer_squad_from_patterns,
    recommend_tile_placements,
)
from src.battle_sim import optimize_placements_with_simulator, simulate_stage_battle
from src.clear_records import ClearPlacement, ClearRecord, ClearRecordStore, ClearSquadMember
from src.combat import evaluate_loadout_cycle, evaluate_operator_with_skill
from src.config import (
    ARTIFACTS_DIR,
    AVATAR_CACHE_DIR,
    LOCK_FILE,
    SCHEMA_VERSION,
    SUPPORTED_SERVERS,
)
from src.copilot import export_copilot, parse_copilot
from src.danger_zone import compute_stage_danger_map
from src.loadout import LoadoutSimilarityEngine, OperatorLoadout
from src.map_patterns import MapPatternCodebook, get_or_build_pattern_codebook
from src.operator_names import NAMES_ARTIFACT, OperatorNameIndex, build_operator_names
from src.roguelike import (
    aggregate_relic_buffs,
    apply_relic_debuffs_to_profile,
    apply_roguelike_scaling_to_profile,
)
from src.roguelike_copilot import DraftSquadMember, RoguelikeDraftCopilot
from src.roster import RosterEntry, UserRoster, UserRosterStore, resolve_operator_spec
from src.stage import StageProfile, StageRepository
from src.surface import SurfaceEngine
from src.synergy_transformer import SynergyModelManager
from src.sync import (
    get_configured_servers,
    list_cached_servers,
    load_lock,
    switch_server,
    sync_gamedata,
)
from src.unit_icons import sync_unit_icons
from src.vectorizer import build_artifacts

_CHOSUNG = (
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)
_CHOSUNG_SET = frozenset(_CHOSUNG)


def _extract_chosung(text: str) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            out.append(_CHOSUNG[(code - 0xAC00) // 588])
        elif ch in _CHOSUNG_SET:
            out.append(ch)
    return "".join(out)


def _is_chosung_query(q: str) -> bool:
    stripped = q.replace(" ", "")
    return bool(stripped) and all(ch in _CHOSUNG_SET for ch in stripped)


def _serialize_sim_result(res: Any, *, max_frames: int = 160) -> dict[str, Any]:
    frames = list(res.frames or ())
    stride = max(1, len(frames) // max(1, max_frames)) if len(frames) > max_frames else 1
    sampled = frames[::stride]
    if frames and sampled[-1] is not frames[-1]:
        sampled.append(frames[-1])
    return {
        "stage_id": res.stage_id,
        "stage_code": res.stage_code,
        "cleared": bool(res.cleared),
        "stars": int(res.stars),
        "life_points_left": int(res.life_points_left),
        "max_life_points": int(res.max_life_points),
        "enemies_killed": int(res.enemies_killed),
        "total_enemies": int(res.total_enemies),
        "leaked_count": int(res.leaked_count),
        "ally_deaths": int(res.ally_deaths),
        "duration_sec": round(float(res.duration_sec), 2),
        "retreats": int(res.retreats),
        "bottleneck_summary_kr": str(res.bottleneck_summary_kr),
        "events": [
            {
                "time_sec": round(float(ev.time_sec), 2),
                "kind": ev.kind,
                "actor": ev.actor,
                "pos": [int(ev.pos[0]), int(ev.pos[1])],
                "detail": ev.detail,
            }
            for ev in (res.events or ())[:120]
        ],
        "frames": [
            {
                "time_sec": round(float(fr.time_sec), 2),
                "dp": round(float(fr.dp), 1),
                "life_points": int(fr.life_points),
                "killed": int(fr.killed),
                "total_enemies": int(fr.total_enemies),
                "deploy_used": int(fr.deploy_used),
                "deploy_limit": int(fr.deploy_limit),
                "enemies": [
                    {
                        "col": round(float(e.col), 2),
                        "row": round(float(e.row), 2),
                        "hp_ratio": round(float(e.hp_ratio), 3),
                        "is_fly": bool(e.is_fly),
                        "is_boss": bool(e.is_boss),
                        "is_stealth": bool(e.is_stealth),
                        "name": e.name,
                    }
                    for e in fr.enemies
                ],
                "allies": [
                    {
                        "col": int(a.col),
                        "row": int(a.row),
                        "hp_ratio": round(float(a.hp_ratio), 3),
                        "skill_active": bool(a.skill_active),
                        "sp_ratio": round(float(a.sp_ratio), 3),
                        "sp_ready": bool(a.sp_ready),
                        "is_token": bool(a.is_token),
                        "label": a.label,
                        "direction": int(a.direction),
                    }
                    for a in fr.allies
                ],
            }
            for fr in sampled
        ],
    }


def _serialize_placement_hint(p: TilePlacementHint) -> dict[str, Any]:
    return {
        "char_id": p.loadout.operator.char_id,
        "name": p.loadout.operator.name,
        "skill_slot": p.loadout.skill_slot,
        "row": p.row,
        "col": p.col,
        "direction": p.direction,
        "role_tag": p.role_tag,
        "is_token": p.is_token,
        "token_name": p.token_name,
        "pre_deployed": p.pre_deployed,
        "reason": p.reason,
        "base_range_cells": [[int(r), int(c)] for r, c in p.base_range_cells],
        "skill_range_cells": [[int(r), int(c)] for r, c in p.skill_range_cells],
    }


class StonefishApiService:
    """Thread-safe lazy container around ALL Stonefish headless analytical & monitor engines."""

    def __init__(
        self,
        *,
        artifacts_dir: Path = ARTIFACTS_DIR,
        avatar_dir: Path = AVATAR_CACHE_DIR,
        record_store: ClearRecordStore | None = None,
        stage_repo: StageRepository | None = None,
        loadout_engine: LoadoutSimilarityEngine | None = None,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.avatar_dir = Path(avatar_dir)
        self._lock = threading.RLock()
        self._loadout_engine = loadout_engine
        self._surface_engine: SurfaceEngine | None = None
        self._stage_repo = stage_repo or StageRepository()
        self._record_store = record_store or ClearRecordStore()
        self._roster_store = UserRosterStore()
        self._codebook: MapPatternCodebook | None = None
        self._advisor: ActiveLearningController | None = None
        self._synergy_mgr: SynergyModelManager | None = None
        self._roguelike_copilot: RoguelikeDraftCopilot | None = None
        self._name_index: OperatorNameIndex | None = None
        self._stage_list_cache: list[Any] | None = None
        self._monitor_session: Any | None = None
        self._monitor_drafts: list[Any] = []
        self._monitor_scanned_ids: set[str] = set()

    @property
    def loadout_engine(self) -> LoadoutSimilarityEngine:
        with self._lock:
            if self._loadout_engine is None:
                self._loadout_engine = LoadoutSimilarityEngine.from_artifacts(self.artifacts_dir)
            return self._loadout_engine

    @property
    def surface_engine(self) -> SurfaceEngine:
        with self._lock:
            if self._surface_engine is None:
                self._surface_engine = SurfaceEngine.from_artifacts(self.artifacts_dir)
            return self._surface_engine

    @property
    def codebook(self) -> MapPatternCodebook:
        with self._lock:
            if self._codebook is None:
                self._codebook = get_or_build_pattern_codebook(self._stage_repo, force_rebuild=False)
            return self._codebook

    @property
    def advisor(self) -> ActiveLearningController:
        with self._lock:
            if self._advisor is None:
                self._advisor = ActiveLearningController(self.loadout_engine, self._stage_repo)
            return self._advisor

    @property
    def synergy_mgr(self) -> SynergyModelManager:
        with self._lock:
            if self._synergy_mgr is None:
                self._synergy_mgr = SynergyModelManager(self.loadout_engine)
            return self._synergy_mgr

    @property
    def roguelike_copilot(self) -> RoguelikeDraftCopilot:
        with self._lock:
            if self._roguelike_copilot is None:
                self._roguelike_copilot = RoguelikeDraftCopilot(
                    loadout_engine=self.loadout_engine,
                    stage_repo=self._stage_repo,
                    model_manager=self.advisor.model_manager,
                )
            return self._roguelike_copilot

    @property
    def name_index(self) -> OperatorNameIndex:
        with self._lock:
            if self._name_index is None:
                self._name_index = OperatorNameIndex.load()
            return self._name_index

    def _has_avatar(self, char_id: str) -> bool:
        return (self.avatar_dir / f"{char_id}.png").is_file()

    def _all_operators_list(self) -> list[Any]:
        seen: dict[str, Any] = {}
        for lo in self.loadout_engine.bundle.loadouts:
            seen.setdefault(lo.operator.char_id, lo.operator)
        return sorted(seen.values(), key=lambda o: (-o.rarity, o.profession, o.name))

    def _resolve_loadout_spec(self, raw: str) -> OperatorLoadout:
        tok = str(raw).strip()
        slot: int | None = None
        if "#" in tok:
            n_part, sk_part = tok.split("#", 1)
            sk_s = sk_part.strip().upper().lstrip("S")
            if sk_s.isdigit():
                slot = int(sk_s)
            tok = n_part.strip()
        _, lo = self.loadout_engine.resolve_loadout(tok, skill_slot=slot)
        return lo

    def _serialize_operator(self, op: Any, *, full: bool = False) -> dict[str, Any]:
        base: dict[str, Any] = {
            "char_id": op.char_id,
            "name": op.name,
            "appellation": op.appellation,
            "rarity": op.rarity,
            "profession": op.profession,
            "sub_profession_id": op.sub_profession_id,
            "sub_profession_name": op.sub_profession_name,
            "position": op.position,
            "nation_id": op.nation_id,
            "group_id": op.group_id,
            "team_id": op.team_id,
            "max_phase": op.max_phase,
            "max_level": op.max_level,
            "cost": op.cost,
            "block_cnt": op.block_cnt,
            "max_hp": op.max_hp,
            "atk": op.atk,
            "defense": op.defense,
            "magic_resistance": op.magic_resistance,
            "base_attack_time": op.base_attack_time,
            "respawn_time": op.respawn_time,
            "basic_damage_type": op.basic_damage_type,
            "skills": [
                {
                    "slot": s.slot,
                    "name": s.name,
                    "sp_cost": s.sp_cost,
                    "init_sp": s.init_sp,
                    "duration": s.duration,
                    "skill_type": s.skill_type,
                    "sp_type": s.sp_type,
                    "description": s.description,
                }
                for s in op.skills
            ],
            "talents": [{"name": t.name, "description": t.description} for t in op.talents],
            "avatar_url": f"/api/avatar/{op.char_id}" if self._has_avatar(op.char_id) else None,
        }
        if full:
            base["trait_description"] = op.trait_description
            base["tags"] = list(op.tags)
            base["phases"] = [
                {
                    "phase": p.phase,
                    "max_level": p.max_level,
                    "min_hp": p.min_hp,
                    "max_hp": p.max_hp,
                    "min_atk": p.min_atk,
                    "max_atk": p.max_atk,
                    "min_def": p.min_def,
                    "max_def": p.max_def,
                    "cost": p.cost,
                    "block_cnt": p.block_cnt,
                }
                for p in op.phases
            ]
            base["modules"] = {
                "module_count": op.modules.count,
                "module_names": list(op.modules.names),
                "bonus_hp": op.modules.best_hp_bonus,
                "bonus_atk": op.modules.best_atk_bonus,
                "bonus_def": op.modules.best_def_bonus,
                "bonus_res": op.modules.best_res_bonus,
                "bonus_aspd": op.modules.best_aspd_bonus,
            }
            base["tokens"] = [
                {
                    "token_id": tk.token_id,
                    "name": tk.name,
                    "kind": tk.kind,
                    "max_hp": tk.max_hp,
                    "atk": tk.atk,
                    "defense": tk.defense,
                    "cost": tk.cost,
                    "block_cnt": tk.block_cnt,
                }
                for tk in op.tokens
            ]
        return base

    def _lo_summary(self, lo: OperatorLoadout) -> dict[str, Any]:
        op = lo.operator
        f = lo.features
        return {
            "loadout_id": lo.loadout_id,
            "char_id": op.char_id,
            "name": op.name,
            "rarity": op.rarity,
            "profession": op.profession,
            "sub_profession_name": op.sub_profession_name,
            "nation_id": op.nation_id,
            "group_id": op.group_id,
            "skill_slot": lo.skill_slot,
            "skill_name": lo.skill.name if lo.skill is not None else "기본",
            "cost": op.cost,
            "cycle_single_dps": round(float(f.get("cycle_single_dps", 0.0)), 1),
            "active_multi_dps": round(float(f.get("active_multi_dps", 0.0)), 1),
            "capabilities": list(lo.capabilities[:8]),
            "avatar_url": f"/api/avatar/{op.char_id}" if self._has_avatar(op.char_id) else None,
        }

    # ------------------------------------------------------------------ 1. System & Health
    def get_health(self) -> dict[str, Any]:
        eng = self.loadout_engine
        cb = self.codebook
        recs = self._record_store.load_all()
        unique_ops = {lo.operator.char_id for lo in eng.bundle.loadouts}
        try:
            lock_data = load_lock(LOCK_FILE)
        except Exception:
            lock_data = {}
        mm = self.advisor.model_manager
        pm = self.advisor.placement_model_manager
        return {
            "ok": True,
            "mode": "safe_core",
            "schema_version": SCHEMA_VERSION,
            "server": str(lock_data.get("server") or "kr"),
            "configured_servers": get_configured_servers(lock_data) if lock_data else ["kr"],
            "cached_servers": list_cached_servers(),
            "supported_servers": list(SUPPORTED_SERVERS),
            "commit_sha": str(lock_data.get("commit_sha") or "")[:12],
            "operator_count": len(unique_ops),
            "loadout_count": len(eng.bundle.loadouts),
            "codebook_stages": len(cb.corpus_stage_ids),
            "codebook_k_3x3": cb.k_3x3,
            "codebook_k_4x3": cb.k_4x3,
            "clear_record_count": len(recs),
            "simplex_trained_samples": int(getattr(mm, "trained_record_count", 0)),
            "simplex_last_loss": round(float(getattr(mm, "last_loss", 0.0)), 4),
            "simplex_last_accuracy": round(float(getattr(mm, "last_accuracy", 0.0)), 4),
            "synergy_trained_samples": self.synergy_mgr.trained_samples,
            "placement_trained_samples": int(getattr(pm, "trained_examples", 0)) if pm is not None else 0,
        }

    def _reset_data_caches(self) -> None:
        with self._lock:
            self._loadout_engine = None
            self._surface_engine = None
            self._advisor = None
            self._synergy_mgr = None
            self._name_index = None
            self._stage_list_cache = None
            self._stage_repo = StageRepository()

    def run_system_build(self, payload: dict[str, Any]) -> dict[str, Any]:
        do_sync = bool(payload.get("sync", False))
        update_lock = bool(payload.get("update_lock", False))
        add_server = str(payload.get("add_server") or "").strip().lower() or None
        sync_info = None
        if do_sync or add_server:
            res = sync_gamedata(
                update_lock=update_lock,
                add_servers=[add_server] if add_server else None,
            )
            sync_info = {"updated": res.updated, "sha": res.current_sha[:12]}
        _, meta = build_artifacts(artifacts_dir=self.artifacts_dir)
        self._reset_data_caches()
        return {
            "ok": True,
            "sync": sync_info,
            "server": meta.server,
            "operator_count": meta.operator_count,
            "schema_version": meta.schema_version,
        }

    def switch_server_api(self, payload: dict[str, Any]) -> dict[str, Any]:
        target = str(payload.get("server") or "").strip().lower()
        if target not in SUPPORTED_SERVERS:
            raise ValueError(f"지원하지 않는 서버입니다: '{target}'")
        sync_if_missing = bool(payload.get("sync_if_missing", True))
        res = switch_server(target, sync_if_missing=sync_if_missing)
        _, meta = build_artifacts(artifacts_dir=self.artifacts_dir, server=target)
        self._reset_data_caches()
        return {
            "ok": True,
            "server": meta.server,
            "operator_count": meta.operator_count,
            "loadout_count": meta.loadout_count,
            "downloaded_files": len(res.downloaded_files),
            "cached_servers": list_cached_servers(),
        }

    def rebuild_operator_names_api(self) -> dict[str, Any]:
        count = build_operator_names(NAMES_ARTIFACT)
        with self._lock:
            self._name_index = None
        return {"ok": True, "operator_name_count": count}

    def rebuild_pattern_codebook(self) -> dict[str, Any]:
        with self._lock:
            self._codebook = get_or_build_pattern_codebook(self._stage_repo, force_rebuild=True)
            cb = self._codebook
        return {
            "ok": True,
            "stages": len(cb.corpus_stage_ids),
            "k": cb.k,
            "k_3x3": cb.k_3x3,
            "k_4x3": cb.k_4x3,
        }

    # ------------------------------------------------------------------ 2. Operators, Loadouts, Combat, Surface
    def list_operators(
        self,
        *,
        q: str = "",
        profession: str = "",
        rarity: int | None = None,
        limit: int = 80,
    ) -> dict[str, Any]:
        ops = self._all_operators_list()
        query = q.strip()
        q_low = query.lower()
        q_cho = _is_chosung_query(query)
        q_cho_clean = query.replace(" ", "")
        prof_u = profession.strip().upper()

        filtered = []
        for op in ops:
            if prof_u and prof_u != "ALL" and op.profession != prof_u:
                continue
            if rarity is not None and op.rarity != rarity:
                continue
            if query:
                if q_cho:
                    if q_cho_clean not in _extract_chosung(op.name):
                        continue
                else:
                    hay = f"{op.name} {op.appellation} {op.char_id} {op.group_id} {op.nation_id}".lower()
                    if q_low not in hay:
                        continue
            filtered.append(op)

        total = len(filtered)
        items = [self._serialize_operator(o, full=False) for o in filtered[: max(1, min(limit, 500))]]
        return {"total": total, "items": items}

    def get_operator_detail(self, query: str) -> dict[str, Any]:
        _, lo = self.loadout_engine.resolve_loadout(query)
        return self._serialize_operator(lo.operator, full=True)

    def find_similar_loadouts(
        self,
        *,
        query: str,
        skill_slot: int | None = None,
        top_k: int = 12,
        mode: str = "full",
        custom_weights: dict[str, float] | None = None,
        profession: str | None = None,
        rarity: int | None = None,
        exclude_same_operator: bool = True,
    ) -> dict[str, Any]:
        eng = self.loadout_engine
        prof_arg = profession if (profession and profession.upper() != "ALL") else None
        src_lo, matches = eng.find_similar(
            query,
            skill_slot=skill_slot,
            top_k=max(1, min(top_k, 40)),
            mode=mode,  # type: ignore[arg-type]
            custom_weights=custom_weights,
            profession=prof_arg,
            rarity=rarity,
            exclude_same_operator=exclude_same_operator,
        )
        return {
            "source": self._lo_summary(src_lo),
            "matches": [
                {
                    **self._lo_summary(m.loadout),
                    "similarity": round(float(m.cosine_similarity), 4),
                    "group_similarities": {
                        k: round(float(v), 4) for k, v in m.group_similarities.items()
                    },
                }
                for m in matches
            ],
        }

    def compare_loadouts_pair(self, payload: dict[str, Any]) -> dict[str, Any]:
        qa = str(payload.get("query_a") or "").strip()
        qb = str(payload.get("query_b") or "").strip()
        if not qa or not qb:
            raise ValueError("query_a와 query_b가 모두 필요합니다.")
        sa = payload.get("skill_a")
        sb = payload.get("skill_b")
        cmp_res = self.loadout_engine.compare(
            qa,
            qb,
            skill_slot_a=int(sa) if sa is not None else None,
            skill_slot_b=int(sb) if sb is not None else None,
        )
        return {
            "source": self._lo_summary(cmp_res.source),
            "target": self._lo_summary(cmp_res.target),
            "similarity_full": round(float(cmp_res.cosine_similarity_full), 4),
            "similarity_stats": round(float(cmp_res.cosine_similarity_stats), 4),
            "group_similarities": {
                k: round(float(v), 4) for k, v in cmp_res.group_similarities.items()
            },
            "feature_diffs": {
                grp: [
                    {"feature": fk, "a": round(float(va), 2), "b": round(float(vb), 2), "diff": round(float(vd), 2)}
                    for fk, (va, vb, vd) in fdict.items()
                ]
                for grp, fdict in cmp_res.feature_diffs_by_group.items()
            },
        }

    def compare_combat_dps(self, payload: dict[str, Any]) -> dict[str, Any]:
        qa = str(payload.get("query_a") or "").strip()
        qb = str(payload.get("query_b") or "").strip()
        if not qa or not qb:
            raise ValueError("비교할 두 오퍼레이터(query_a, query_b)가 필요합니다.")
        sa = int(payload.get("skill_a") or 0)
        sb = int(payload.get("skill_b") or 0)
        enemy_def = float(payload.get("enemy_def") or 0.0)
        enemy_res = float(payload.get("enemy_res") or 0.0)
        fragile = float(payload.get("fragile_pct") or 0.0) / 100.0
        elem_frag = float(payload.get("elemental_fragile_pct") or 0.0) / 100.0

        _, lo_a = self.loadout_engine.resolve_loadout(qa, skill_slot=sa if sa > 0 else None)
        _, lo_b = self.loadout_engine.resolve_loadout(qb, skill_slot=sb if sb > 0 else None)

        def _eval_one(lo: OperatorLoadout) -> dict[str, Any]:
            ev = evaluate_operator_with_skill(
                lo.operator,
                skill_slot=lo.skill_slot,
                enemy_def=enemy_def,
                enemy_res=enemy_res,
                fragile_pct=fragile,
                elemental_fragile_pct=elem_frag,
            )
            cyc = evaluate_loadout_cycle(
                lo.operator,
                skill_slot=lo.skill_slot,
                enemy_def=enemy_def,
                enemy_res=enemy_res,
                fragile_pct=fragile,
                elemental_fragile_pct=elem_frag,
            )
            return {
                "loadout": self._lo_summary(lo),
                "damage_type": ev.damage_type,
                "active_atk": round(float(ev.active_atk), 1),
                "attack_interval": round(float(ev.active_interval), 3),
                "hit_damage": round(float(ev.hit_damage), 1),
                "active_single_dps": round(float(ev.single_target_dps), 1),
                "active_multi_dps": round(float(ev.multi_target_dps), 1),
                "inactive_single_dps": round(float(cyc.inactive.inactive_single_dps), 1),
                "cycle_single_dps": round(float(cyc.cycle_single_dps), 1),
                "cycle_multi_dps": round(float(cyc.cycle_multi_dps), 1),
                "combined_cycle_dps": round(float(cyc.combined_cycle_dps), 1),
                "uptime": round(float(cyc.uptime), 3),
                "first_cast_sec": round(float(cyc.first_cast_sec), 1),
                "cycle_sec": round(float(cyc.cycle_sec), 1),
                "archetype": cyc.archetype,
            }

        return {
            "enemy": {
                "enemy_def": enemy_def,
                "enemy_res": enemy_res,
                "fragile_pct": fragile,
                "elemental_fragile_pct": elem_frag,
            },
            "a": _eval_one(lo_a),
            "b": _eval_one(lo_b),
        }

    def compare_surfaces(self, payload: dict[str, Any]) -> dict[str, Any]:
        query = str(payload.get("query") or "").strip()
        if not query:
            raise ValueError("오퍼레이터 query가 필요합니다.")
        top_k = max(1, min(30, int(payload.get("top_k") or 12)))
        sp = payload.get("source_phase")
        tp = payload.get("target_phase")
        prof = payload.get("profession")
        src_op, matches = self.surface_engine.find_closest_surfaces(
            query,
            top_k=top_k,
            source_phase=int(sp) if sp is not None and str(sp) != "" else None,
            target_phase=int(tp) if tp is not None and str(tp) != "" else None,
            profession=str(prof) if prof and str(prof).upper() != "ALL" else None,
        )
        return {
            "source": self._serialize_operator(src_op),
            "matches": [self._serialize_surface_match(m) for m in matches],
        }

    def match_surface_point(self, payload: dict[str, Any]) -> dict[str, Any]:
        query = str(payload.get("query") or "").strip()
        if not query:
            raise ValueError("오퍼레이터 query가 필요합니다.")
        phase = int(payload.get("phase") if payload.get("phase") is not None else 1)
        level = int(payload.get("level") or 50)
        trust = int(payload.get("trust") if payload.get("trust") is not None else 50)
        top_k = max(1, min(30, int(payload.get("top_k") or 12)))
        tp = payload.get("target_phase")
        prof = payload.get("profession")
        src_pt, matches = self.surface_engine.match_point_to_surfaces(
            query,
            phase=phase,
            level=level,
            trust=trust,
            top_k=top_k,
            target_phase=int(tp) if tp is not None and str(tp) != "" else None,
            profession=str(prof) if prof and str(prof).upper() != "ALL" else None,
        )
        return {
            "source_point": {
                "char_id": src_pt.operator.char_id,
                "name": src_pt.operator.name,
                "rarity": src_pt.operator.rarity,
                "phase": src_pt.phase,
                "level": src_pt.level,
                "trust": src_pt.trust,
                "label": src_pt.label,
                "stats": {k: round(float(v), 1) for k, v in src_pt.stats.items()},
            },
            "matches": [self._serialize_surface_match(m) for m in matches],
        }

    def _serialize_surface_match(self, m: Any) -> dict[str, Any]:
        return {
            "source_label": m.source.label,
            "target_char_id": m.target.operator.char_id,
            "target_name": m.target.operator.name,
            "target_rarity": m.target.operator.rarity,
            "target_profession": m.target.operator.profession,
            "target_sub_profession": m.target.operator.sub_profession_name,
            "target_phase": m.target.phase,
            "target_level": m.target.level,
            "target_trust": m.target.trust,
            "target_label": m.target.label,
            "distance": round(float(m.distance), 4),
            "closeness": round(float(m.closeness), 4),
            "stat_diffs": {
                k: {
                    "src": round(float(va), 1),
                    "dst": round(float(vb), 1),
                    "diff": round(float(vd), 1),
                }
                for k, (va, vb, vd) in m.stat_diffs.items()
            },
        }

    # ------------------------------------------------------------------ 3. Stages, Danger Zone, Placements, BattleSim
    def list_stages(
        self,
        *,
        q: str = "",
        stage_type: str = "ALL",
        limit: int = 200,
        offset: int = 0,
    ) -> dict[str, Any]:
        with self._lock:
            if self._stage_list_cache is None:
                self._stage_list_cache = self._stage_repo.list_playable_stages()
            all_stages = self._stage_list_cache
        zone_names = self._stage_repo.get_zone_names()

        q_low = q.strip().lower()
        st_u = stage_type.strip().upper()
        filtered = []
        for s in all_stages:
            if st_u and st_u != "ALL" and getattr(s, "stage_type", "").upper() != st_u:
                continue
            zname = zone_names.get(s.zone_id, "")
            if q_low:
                hay = f"{s.code} {s.name} {s.stage_id} {s.zone_id} {zname}".lower()
                if q_low not in hay:
                    continue
            filtered.append((s, zname))

        total = len(filtered)
        eff_offset = max(0, int(offset))
        eff_limit = max(1, min(int(limit), 5000))
        items = [
            {
                "stage_id": s.stage_id,
                "code": s.code,
                "name": s.name,
                "zone_id": s.zone_id,
                "zone_name": zname,
                "stage_type": getattr(s, "stage_type", ""),
                "danger_level": getattr(s, "danger_level", ""),
            }
            for s, zname in filtered[eff_offset : eff_offset + eff_limit]
        ]
        return {"total": total, "offset": eff_offset, "limit": eff_limit, "items": items}

    def _serialize_enemy_entry(self, e: Any) -> dict[str, Any]:
        immunities = [
            lbl
            for cond, lbl in (
                (e.stun_immune, "기절면역"),
                (e.frozen_immune, "빙결면역"),
                (e.sleep_immune, "수면면역"),
                (e.silence_immune, "침묵면역"),
                (e.levitate_immune, "부양면역"),
            )
            if cond
        ]
        sim_notes: list[str] = []
        if e.phase1_def_bonus > 0.0 or e.phase1_res_bonus > 0.0:
            sim_notes.append(f"1P 강화(DEF+{int(e.phase1_def_bonus*100)}%/RES+{int(e.phase1_res_bonus*100)}%)")
        if e.halfhp_def_bonus > 0.0 or e.halfhp_res_bonus > 0.0:
            sim_notes.append(f"HP50%이하(DEF+{int(e.halfhp_def_bonus*100)}%/RES+{int(e.halfhp_res_bonus*100)}%)")
        if e.ep_damage_ratio > 0.0 and e.elemental_type:
            sim_notes.append(f"{e.elemental_type} {int(e.ep_damage_ratio*100)}%")
        if e.cold_duration > 0.0:
            sim_notes.append(f"냉기 {e.cold_duration:g}s")
        if e.freeze_on_death_sec > 0.0:
            sim_notes.append(f"사망냉기 {e.freeze_on_death_sec:g}s")
        if e.skill_aspd_debuff < 0.0:
            sim_notes.append(f"공속{e.skill_aspd_debuff:g}")
        if e.enemy_shield_stacks > 0:
            sim_notes.append(f"피격실드 ×{e.enemy_shield_stacks}")
        if e.reflect_damage_scale > 0.0:
            sim_notes.append(f"반사 {int(e.reflect_damage_scale*100)}%")
        if e.is_enemy_healer:
            sim_notes.append(f"적치유 ×{e.heal_scale:g}")
        if e.power_skill_atk_scale > 0.0:
            sim_notes.append(f"강공격 ×{e.power_skill_atk_scale:g}/{e.power_skill_cooldown:g}s")
        if e.dot_skill_dps > 0.0:
            sim_notes.append(f"화상DoT {e.dot_skill_dps:g}/s")
        if e.bind_duration > 0.0:
            sim_notes.append(f"속박 {e.bind_duration:g}s")
        if e.def_down_flat > 0.0:
            sim_notes.append(f"영구방깎 -{e.def_down_flat:g}")
        if e.summon_enemy_id:
            sim_notes.append(f"소환 ×{e.summon_count}/{e.summon_cooldown:g}s")

        return {
            "enemy_id": e.enemy_id,
            "name": e.name,
            "description": e.description,
            "level_type": e.level_type,
            "count": e.count,
            "max_hp": round(float(e.max_hp), 1),
            "atk": round(float(e.atk), 1),
            "defense": round(float(e.defense), 1),
            "magic_resistance": round(float(e.magic_resistance), 1),
            "motion": e.motion,
            "apply_way": e.apply_way,
            "races": list(e.races),
            "damage_types": list(e.damage_types),
            "move_speed": round(float(e.move_speed), 2),
            "base_attack_time": round(float(e.base_attack_time), 2),
            "mass_level": int(e.mass_level),
            "range_radius": round(float(e.range_radius), 2),
            "life_point_reduce": int(e.life_point_reduce),
            "deals_arts": bool(e.deals_arts),
            "deals_true_damage": bool(e.deals_true_damage),
            "deals_elemental": bool(e.deals_elemental),
            "gimmick_tags": list(e.gimmick_tags[:8]),
            "immunities": immunities,
            "sim_notes": sim_notes,
            "abilities": [{"text": ab.text, "text_format": ab.text_format} for ab in e.abilities],
        }

    def _load_stage_with_is_context(
        self,
        stage_query: str,
        *,
        grade: int = 0,
        relic_ids: list[str] | tuple[str, ...] = (),
        ingots: int = 0,
    ) -> tuple[StageProfile, dict[str, Any] | None]:
        stage: StageProfile = self._stage_repo.load_stage(stage_query)
        tbl = self._stage_repo.get_roguelike_table()
        is_ctx: dict[str, Any] | None = None
        if tbl is not None:
            st_info = tbl.get_stage(stage.stage_id)
            if st_info is not None:
                eff_grade = max(0, int(grade))
                mod = tbl.compute_difficulty_mod(
                    st_info.topic_id,
                    eff_grade,
                    floor=st_info.floor or 3,
                    is_emergency=st_info.is_elite,
                )
                stage = apply_roguelike_scaling_to_profile(stage, mod, stage_info=st_info)
                relic_summary: list[str] = []
                if relic_ids:
                    agg = aggregate_relic_buffs(
                        tbl, st_info.topic_id, list(relic_ids), ingots=max(0, int(ingots)), grade=eff_grade
                    )
                    stage = apply_relic_debuffs_to_profile(stage, agg)
                    relic_summary = list(agg.summary_lines)
                is_ctx = {
                    "topic_id": st_info.topic_id,
                    "theme_short": st_info.theme_short,
                    "grade": eff_grade,
                    "floor": st_info.floor,
                    "is_emergency": st_info.is_elite,
                    "is_boss": st_info.is_boss,
                    "all_hp_mult": round(float(mod.all_hp_mult), 3),
                    "all_atk_mult": round(float(mod.all_atk_mult), 3),
                    "all_def_mult": round(float(mod.all_def_mult), 3),
                    "rule_summaries": list(mod.rule_summaries),
                    "relic_summary": relic_summary,
                }
        return stage, is_ctx

    def list_stages_gallery(
        self,
        *,
        q: str = "",
        stage_type: str = "ALL",
        page: int = 1,
        page_size: int = 18,
    ) -> dict[str, Any]:
        with self._lock:
            if self._stage_list_cache is None:
                self._stage_list_cache = self._stage_repo.list_playable_stages()
            all_stages = self._stage_list_cache

        q_low = q.strip().lower()
        st_u = stage_type.strip().upper()
        filtered = []
        for s in all_stages:
            if st_u and st_u != "ALL" and getattr(s, "stage_type", "").upper() != st_u:
                continue
            if q_low:
                hay = f"{s.code} {s.name} {s.stage_id} {s.zone_id}".lower()
                if q_low not in hay:
                    continue
            filtered.append(s)

        ps = max(6, min(36, int(page_size)))
        total = len(filtered)
        total_pages = max(1, (total + ps - 1) // ps)
        pg = max(1, min(total_pages, int(page)))
        chunk = filtered[(pg - 1) * ps : pg * ps]

        cards: list[dict[str, Any]] = []
        for s in chunk:
            mini_grid: list[list[str]] = []
            rows_n, cols_n = 0, 0
            try:
                layout = self._stage_repo.load_stage_layout(s.stage_id)
                rows_n, cols_n = layout.rows, layout.cols
                for row_cells in layout.tile_grid:
                    r_codes: list[str] = []
                    for c in row_cells:
                        tk = c.tile_key
                        if "start" in tk:
                            r_codes.append("S")
                        elif "end" in tk:
                            r_codes.append("E")
                        elif tk == "tile_hole":
                            r_codes.append("H")
                        elif "water" in tk or "deepsea" in tk:
                            r_codes.append("W")
                        elif c.buildable_type == "RANGED":
                            r_codes.append("R")
                        elif c.buildable_type == "MELEE":
                            r_codes.append("M")
                        elif c.buildable_type == "ALL":
                            r_codes.append("A")
                        elif tk == "tile_floor":
                            r_codes.append("F")
                        else:
                            r_codes.append("X")
                    mini_grid.append(r_codes)
            except Exception:
                pass
            cards.append(
                {
                    "stage_id": s.stage_id,
                    "code": s.code,
                    "name": s.name,
                    "zone_id": s.zone_id,
                    "stage_type": getattr(s, "stage_type", ""),
                    "danger_level": getattr(s, "danger_level", ""),
                    "rows": rows_n,
                    "cols": cols_n,
                    "mini_grid": mini_grid,
                }
            )
        return {
            "total": total,
            "page": pg,
            "page_size": ps,
            "total_pages": total_pages,
            "items": cards,
        }

    def get_stage_detail(
        self,
        stage_query: str,
        *,
        grade: int = 0,
        relic_ids: list[str] | tuple[str, ...] = (),
        ingots: int = 0,
    ) -> dict[str, Any]:
        stage, is_ctx = self._load_stage_with_is_context(
            stage_query, grade=grade, relic_ids=relic_ids, ingots=ingots
        )
        recon = self.codebook.reconstruct_map(stage, top_motifs=10, top_similar_stages=5)
        dmap = compute_stage_danger_map(stage)

        rows = len(stage.tile_grid)
        cols = len(stage.tile_grid[0]) if rows else 0
        grid_payload = [
            [
                {
                    "row": cell.row,
                    "col": cell.col,
                    "tile_key": cell.tile_key,
                    "buildable_type": cell.buildable_type,
                    "height_type": cell.height_type,
                    "passable_mask": cell.passable_mask,
                    "danger": round(float(dmap.combined_at(cell.row, cell.col)), 3),
                    "threat": round(float(dmap.threat_at(cell.row, cell.col)), 3),
                    "exposure": round(float(dmap.exposure_at(cell.row, cell.col)), 3),
                }
                for cell in row_cells
            ]
            for row_cells in stage.tile_grid
        ]
        routes_payload = [
            {"motion_mode": rt.motion_mode, "points": [[int(x), int(y)] for x, y in rt.points]}
            for rt in stage.routes_preview
        ]
        devices_payload = [
            {
                "device_id": d.device_id,
                "alias": d.alias,
                "row": int(d.row),
                "col": int(d.col),
                "direction": int(d.direction),
                "hidden": bool(d.hidden),
                "is_card": bool(d.is_card),
            }
            for d in stage.predefined_devices
            if not d.hidden and not d.is_card and 0 <= d.row < rows and 0 <= d.col < cols
        ]
        raw_tile_info = self._stage_repo.get_tile_info()
        present_keys = {cell.tile_key for row_cells in stage.tile_grid for cell in row_cells if cell.tile_key}
        tile_info_payload = {
            tk: {
                "name": str(raw_tile_info[tk].get("name") or tk),
                "description": str(raw_tile_info[tk].get("description") or ""),
            }
            for tk in present_keys
            if tk in raw_tile_info and isinstance(raw_tile_info[tk], dict)
        }
        enemies_payload = [
            self._serialize_enemy_entry(e)
            for e in sorted(
                stage.enemies.entries,
                key=lambda x: (
                    2 if x.level_type == "BOSS" else (1 if x.level_type == "ELITE" else 0),
                    x.max_hp * x.count,
                ),
                reverse=True,
            )[:32]
        ]

        return {
            "stage_id": stage.stage_id,
            "code": stage.code,
            "name": stage.name,
            "danger_level": stage.danger_level,
            "character_limit": stage.character_limit,
            "max_life_point": stage.max_life_point,
            "initial_cost": stage.initial_cost,
            "rows": rows,
            "cols": cols,
            "roguelike_context": is_ctx,
            "tile_grid": grid_payload,
            "routes_preview": routes_payload,
            "devices": devices_payload,
            "tile_info": tile_info_payload,
            "enemies": enemies_payload,
            "enemy_summary": {
                "total_enemies": stage.enemies.total_enemies,
                "boss_count": stage.enemies.boss_count,
                "elite_count": stage.enemies.elite_count,
                "aerial_count": stage.enemies.aerial_count,
                "max_def": round(float(stage.enemies.max_def), 1),
                "max_res": round(float(stage.enemies.max_res), 1),
            },
            "patterns": {
                "total_patches": recon.total_patches,
                "total_patches_3x3": recon.total_patches_3x3,
                "total_patches_4x3": recon.total_patches_4x3,
                "fidelity": recon.reconstruction_fidelity,
                "fidelity_3x3": recon.fidelity_3x3,
                "fidelity_4x3": recon.fidelity_4x3,
                "dominant_motifs": [
                    {
                        "motif_id": d.motif.motif_id,
                        "scale_label": d.motif.scale_label,
                        "name_kr": d.motif.name_kr,
                        "description_kr": d.motif.description_kr,
                        "tactical_role_hint": d.motif.tactical_role_hint,
                        "patch_count": d.patch_count,
                        "share_ratio": d.share_ratio,
                        "preview_grid": d.motif.preview_grid,
                        "matched_cells": [[int(r), int(c)] for r, c in d.matched_cells()],
                    }
                    for d in recon.dominant_motifs
                ],
                "similar_stages": [
                    {
                        "stage_id": s.stage_id,
                        "stage_code": s.stage_code,
                        "stage_name": s.stage_name,
                        "pattern_similarity": s.pattern_similarity,
                        "shared_motifs": list(s.shared_motifs),
                    }
                    for s in recon.similar_stages
                ],
            },
        }

    def _serialize_eval_gates(self, ev: Any) -> list[dict[str, Any]]:
        return [
            {
                "gate_idx": int(g.gate_idx),
                "gate_name": str(g.gate_name),
                "demand": round(float(g.demand), 3),
                "active": bool(g.active),
                "ratio": round(float(g.ratio), 3),
                "margin": round(float(g.margin), 3),
                "threshold_tau": round(float(g.threshold_tau), 3),
            }
            for g in (ev.gates or ())
        ]

    def recommend_min_spec(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or payload.get("stage") or "").strip()
        if not stage_query:
            raise ValueError("stage_id가 필요합니다.")
        stage, _ = self._load_stage_with_is_context(
            stage_query,
            grade=int(payload.get("roguelike_grade") or 0),
            relic_ids=payload.get("roguelike_relic_ids") or (),
            ingots=int(payload.get("roguelike_ingots") or 0),
        )
        target_prob = float(payload.get("target_prob") or 0.65)
        verify_sim = bool(payload.get("verify_with_sim", False))
        roster = self._roster_store.load()

        rec = self.advisor.find_min_spec_squad(
            stage,
            roster=roster,
            target_prob=max(0.35, min(0.95, target_prob)),
            mc_samples=6,
            verify_with_sim=verify_sim,
        )
        return {
            "stage_id": rec.stage_id,
            "stage_code": rec.stage_code,
            "stage_name": rec.stage_name,
            "clear_prob": round(float(rec.evaluation.clear_prob), 4),
            "bottleneck_gate_name": str(rec.evaluation.bottleneck_gate_name),
            "bottleneck_margin": round(float(rec.evaluation.bottleneck_margin), 3),
            "gates": self._serialize_eval_gates(rec.evaluation),
            "total_spec_cost": round(float(rec.total_spec_cost), 2),
            "sim_verified_stars": rec.sim_verified_stars,
            "members": [
                {
                    "loadout_id": m.loadout.loadout_id,
                    "char_id": m.loadout.operator.char_id,
                    "name": m.loadout.operator.name,
                    "rarity": m.loadout.operator.rarity,
                    "profession": m.loadout.operator.profession,
                    "skill_slot": m.loadout.skill_slot,
                    "phase": m.phase,
                    "level": m.level,
                    "role_tag": m.role_tag,
                    "primary_gate_name": m.primary_gate_name,
                }
                for m in rec.members
            ],
            "placements": [_serialize_placement_hint(p) for p in rec.placements],
        }

    def evaluate_custom_squad_api(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or "").strip()
        raw_sq = payload.get("squad") or []
        if not stage_query or not raw_sq:
            raise ValueError("stage_id와 최소 1명의 편성(squad)이 필요합니다.")
        stage, _ = self._load_stage_with_is_context(
            stage_query,
            grade=int(payload.get("roguelike_grade") or 0),
            relic_ids=payload.get("roguelike_relic_ids") or (),
            ingots=int(payload.get("roguelike_ingots") or 0),
        )
        roster = self._roster_store.load()
        members: list[ClearSquadMember] = []
        for item in raw_sq:
            if isinstance(item, str):
                lo = self._resolve_loadout_spec(item)
                sp = resolve_operator_spec(lo.operator, roster)
                members.append(
                    ClearSquadMember(
                        char_id=lo.operator.char_id,
                        skill_slot=lo.skill_slot,
                        phase=sp.phase,
                        level=sp.level,
                    )
                )
            elif isinstance(item, dict):
                members.append(
                    ClearSquadMember(
                        char_id=str(item["char_id"]),
                        skill_slot=int(item.get("skill_slot", 1)),
                        phase=int(item.get("phase", 2)),
                        level=int(item.get("level", 60)),
                    )
                )
        ev, rec_members, hints = self.advisor.evaluate_custom_squad(stage, members, mc_samples=6)
        return {
            "stage_id": stage.stage_id,
            "stage_code": stage.code,
            "clear_prob": round(float(ev.clear_prob), 4),
            "uncertainty": round(float(ev.uncertainty), 4),
            "bottleneck_gate_name": str(ev.bottleneck_gate_name),
            "bottleneck_margin": round(float(ev.bottleneck_margin), 3),
            "gates": self._serialize_eval_gates(ev),
            "placements": [_serialize_placement_hint(p) for p in hints],
            "member_count": len(rec_members),
        }

    def manual_placement_range(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or "").strip()
        cid = str(payload.get("char_id") or "").strip()
        if not stage_query or not cid:
            raise ValueError("stage_id와 char_id가 필요합니다.")
        stage = self._stage_repo.load_stage(stage_query)
        sk = payload.get("skill_slot")
        lo = self._resolve_loadout_spec(f"{cid}#S{int(sk)}" if sk is not None else cid)
        r = int(payload["row"])
        c = int(payload["col"])
        d = int(payload.get("direction", 0)) % 4
        hint = create_manual_placement_hint(stage, lo, r, c, d)
        return _serialize_placement_hint(hint)

    def recommend_pattern_only(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or payload.get("stage") or "").strip()
        if not stage_query:
            raise ValueError("stage_id가 필요합니다.")
        stage = self._stage_repo.load_stage(stage_query)
        squad_size = max(1, min(12, int(payload.get("squad_size") or 5)))
        records, _ = self._record_store.load_for_training()
        roster = self._roster_store.load()
        res = infer_squad_from_patterns(
            stage,
            self.codebook,
            self.loadout_engine,
            records=records,
            roster=roster,
            squad_size=squad_size,
        )
        return {
            "stage_id": stage.stage_id,
            "stage_code": stage.code,
            "stage_name": stage.name,
            "summary_kr": res.summary_kr,
            "transferred_count": res.transferred_count,
            "top_inferred_axes": [[ax, val] for ax, val in res.top_inferred_axes],
            "members": [
                {
                    "loadout_id": m.loadout.loadout_id,
                    "char_id": m.loadout.operator.char_id,
                    "name": m.loadout.operator.name,
                    "rarity": m.loadout.operator.rarity,
                    "profession": m.loadout.operator.profession,
                    "skill_slot": m.loadout.skill_slot,
                    "phase": m.phase,
                    "level": m.level,
                    "role_tag": m.role_tag,
                    "primary_gate_name": m.primary_gate_name,
                }
                for m in res.members
            ],
            "placements": [_serialize_placement_hint(p) for p in res.placements],
        }

    def recommend_custom_placements(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or "").strip()
        squad_specs = payload.get("squad") or []
        if not stage_query or not squad_specs:
            raise ValueError("stage_id와 squad 목록이 필요합니다.")
        stage = self._stage_repo.load_stage(stage_query)
        roster = self._roster_store.load()
        members: list[RecommendedSquadMember] = []
        for raw in squad_specs:
            lo = self._resolve_loadout_spec(str(raw))
            sp = resolve_operator_spec(lo.operator, roster)
            members.append(
                RecommendedSquadMember(
                    loadout=lo,
                    phase=sp.phase,
                    level=sp.level,
                    spec_cost=sp.spec_cost,
                    primary_gate_idx=0,
                    primary_gate_name="사용자 편성",
                    synergy_scale=1.0,
                    role_tag="근거리/딜러",
                )
            )
        hints = recommend_tile_placements(
            stage, members, placement_model=self.advisor.placement_model_manager
        )
        return {
            "stage_id": stage.stage_id,
            "placements": [_serialize_placement_hint(p) for p in hints],
        }

    def _build_hints_from_payload(
        self, stage: StageProfile, raw_placements: list[dict[str, Any]]
    ) -> list[TilePlacementHint]:
        hints: list[TilePlacementHint] = []
        for item in raw_placements:
            cid = str(item.get("char_id") or item.get("name") or "").strip()
            if not cid:
                continue
            sk = item.get("skill_slot")
            lo = self._resolve_loadout_spec(f"{cid}#S{int(sk)}" if sk is not None else cid)
            r = int(item["row"])
            c = int(item["col"])
            d = int(item.get("direction", 0)) % 4
            hints.append(create_manual_placement_hint(stage, lo, r, c, d))
        return hints

    def run_battle_simulation(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or "").strip()
        raw_pl = payload.get("placements") or []
        if not stage_query:
            raise ValueError("stage_id가 필요합니다.")
        stage, _ = self._load_stage_with_is_context(
            stage_query,
            grade=int(payload.get("roguelike_grade") or 0),
            relic_ids=payload.get("roguelike_relic_ids") or (),
            ingots=int(payload.get("roguelike_ingots") or 0),
        )
        hints = self._build_hints_from_payload(stage, raw_pl)
        roster = self._roster_store.load()
        challenge = bool(payload.get("challenge_mode", False))
        res = simulate_stage_battle(
            stage,
            hints,
            stage_repo=self._stage_repo,
            roster=roster,
            challenge_mode=challenge,
        )
        return _serialize_sim_result(res)

    def optimize_battle_placements(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or "").strip()
        raw_pl = payload.get("placements") or []
        if not stage_query or not raw_pl:
            raise ValueError("stage_id와 placements가 필요합니다.")
        stage, _ = self._load_stage_with_is_context(
            stage_query,
            grade=int(payload.get("roguelike_grade") or 0),
            relic_ids=payload.get("roguelike_relic_ids") or (),
            ingots=int(payload.get("roguelike_ingots") or 0),
        )
        hints = self._build_hints_from_payload(stage, raw_pl)
        roster = self._roster_store.load()
        max_evals = max(6, min(48, int(payload.get("max_evals") or 24)))
        opt = optimize_placements_with_simulator(
            stage,
            hints,
            stage_repo=self._stage_repo,
            roster=roster,
            max_evals=max_evals,
            placement_model=self.advisor.placement_model_manager,
        )
        return {
            "improved": opt.improved,
            "initial_stars": opt.initial_stars,
            "final_stars": opt.final_stars,
            "evals_used": opt.evals_used,
            "summary_kr": opt.summary_kr,
            "placements": [_serialize_placement_hint(p) for p in opt.placements],
            "sim": _serialize_sim_result(opt.sim_result),
        }

    # ------------------------------------------------------------------ 4. Synergy, Active Learning, Records, Models, Copilot
    def suggest_next_operators(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or payload.get("stage") or "").strip()
        if not stage_query:
            raise ValueError("stage_id가 필요합니다.")
        stage = self._stage_repo.load_stage(stage_query)
        seeds_raw = payload.get("seeds") or []
        top_k = max(1, min(30, int(payload.get("top_k") or 10)))

        seed_loadouts = [self._resolve_loadout_spec(str(r)) for r in seeds_raw if str(r).strip()]
        roster = self._roster_store.load()
        suggestions = self.synergy_mgr.suggest_next_operators(
            stage,
            seed_loadouts,
            codebook=self.codebook,
            roster=roster,
            top_k=top_k,
        )
        return {
            "stage_id": stage.stage_id,
            "stage_code": stage.code,
            "stage_name": stage.name,
            "seeds": [
                {
                    "loadout_id": lo.loadout_id,
                    "char_id": lo.operator.char_id,
                    "name": lo.operator.name,
                    "skill_slot": lo.skill_slot,
                    "rarity": lo.operator.rarity,
                    "profession": lo.operator.profession,
                }
                for lo in seed_loadouts
            ],
            "suggestions": [
                {
                    "loadout_id": s.loadout.loadout_id,
                    "char_id": s.loadout.operator.char_id,
                    "name": s.loadout.operator.name,
                    "rarity": s.loadout.operator.rarity,
                    "profession": s.loadout.operator.profession,
                    "sub_profession_name": s.loadout.operator.sub_profession_name,
                    "nation_id": s.loadout.operator.nation_id,
                    "group_id": s.loadout.operator.group_id,
                    "skill_slot": s.loadout.skill_slot,
                    "skill_name": s.loadout.skill.name if s.loadout.skill is not None else "기본",
                    "phase": s.phase,
                    "level": s.level,
                    "total_score": s.total_score,
                    "probability": s.probability,
                    "stage_gap_score": s.stage_gap_score,
                    "talent_synergy_score": s.talent_synergy_score,
                    "spatial_synergy_score": s.spatial_synergy_score,
                    "neural_residual": s.neural_residual,
                    "synergy_reasons": list(s.synergy_reasons),
                    "best_partner_name": s.best_partner_name,
                    "avatar_url": (
                        f"/api/avatar/{s.loadout.operator.char_id}"
                        if self._has_avatar(s.loadout.operator.char_id)
                        else None
                    ),
                }
                for s in suggestions
            ],
        }

    def train_synergy_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        epochs = max(1, min(120, int(payload.get("epochs") or 20)))
        records, _ = self._record_store.load_for_training()
        lookup = build_stage_lookup(records, self._stage_repo)
        summary = self.synergy_mgr.train_from_records(
            records, lookup, codebook=self.codebook, epochs=epochs, save=True
        )
        return {
            "ok": True,
            "epochs": summary.epochs,
            "records_used": summary.records_used,
            "masked_samples": summary.masked_samples,
            "final_loss": summary.final_loss,
            "top5_recall": summary.top5_recall,
            "mrr": summary.mrr,
        }

    def train_simplex_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        epochs = max(5, min(200, int(payload.get("epochs") or 30)))
        batch_size = max(16, min(1024, int(payload.get("batch_size") or 256)))
        cached_only = bool(payload.get("cached_only", True))
        records, weights = self._record_store.load_for_training()
        lookup = build_stage_lookup(records, self._stage_repo, cached_only=cached_only)
        summary = self.advisor.model_manager.train_from_records(
            records,
            lookup,
            self.advisor.loadout_by_id,
            epochs=epochs,
            batch_size=batch_size,
            contributor_weights=weights,
        )
        if summary.real_record_count > 0:
            self.advisor.model_manager.save()
        return {
            "ok": True,
            "epochs": summary.epochs,
            "real_record_count": summary.real_record_count,
            "clear_count": summary.clear_count,
            "fail_count": summary.fail_count,
            "final_loss": round(float(summary.final_loss), 4),
            "real_accuracy": round(float(summary.real_accuracy), 4),
        }

    def reset_simplex_model(self) -> dict[str, Any]:
        self.advisor.model_manager.reset_to_physics_prior()
        return {"ok": True}

    def get_scoreboard(self) -> dict[str, Any]:
        sb_path = self.artifacts_dir / "scoreboard.json"
        if not sb_path.exists():
            return {"exists": False, "report": None}
        return {"exists": True, "report": json.loads(sb_path.read_text(encoding="utf-8"))}

    def run_scoreboard_eval(self, payload: dict[str, Any]) -> dict[str, Any]:
        from src.evaluation import (
            BaseRateModel,
            PopularityRanker,
            SimplexOutcomeModel,
            StageRecommenderRanker,
            report_to_jsonable,
            run_scoreboard,
        )

        k = max(1, min(30, int(payload.get("k") or 10)))
        epochs = max(5, min(80, int(payload.get("epochs") or 10)))
        max_stages = max(0, min(200, int(payload.get("max_stages") or 40)))
        cached_only = bool(payload.get("cached_only", True))

        records, weights = self._record_store.load_for_training()
        if cached_only:
            records = [
                r
                for r in records
                if self._stage_repo.is_stage_cached(r.stage_id)
                or self._stage_repo.is_stage_cached(r.stage_code)
            ]
        if max_stages > 0:
            by_st: dict[str, list[ClearRecord]] = {}
            for r in records:
                by_st.setdefault(r.stage_id, []).append(r)
            ranked = sorted(
                by_st.keys(),
                key=lambda sid: (0 if any(not r.cleared for r in by_st[sid]) else 1, -len(by_st[sid]), sid),
            )
            kept = set(ranked[:max_stages])
            records = [r for r in records if r.stage_id in kept]

        report = run_scoreboard(
            records,
            [
                BaseRateModel(),
                SimplexOutcomeModel(
                    self.loadout_engine,
                    self._stage_repo,
                    epochs=epochs,
                    batch_size=256,
                    cached_only=cached_only,
                    contributor_weights=weights,
                ),
            ],
            [PopularityRanker(), StageRecommenderRanker(self.loadout_engine, self._stage_repo)],
            k=k,
        )
        data = report_to_jsonable(report)
        sb_path = self.artifacts_dir / "scoreboard.json"
        sb_path.parent.mkdir(parents=True, exist_ok=True)
        sb_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "exists": True, "report": data}

    def get_active_learning_queries(self, *, stage_id: str = "", top_k: int = 5) -> dict[str, Any]:
        records, _ = self._record_store.load_for_training()
        roster = self._roster_store.load()
        cur_stage = self._stage_repo.load_stage(stage_id) if stage_id else None
        queries = self.advisor.generate_experiment_queries(
            records,
            roster=roster,
            current_stage=cur_stage,
            top_k=max(1, min(10, top_k)),
        )
        return {
            "items": [
                {
                    "query_id": q.query_id,
                    "stage_id": q.stage_id,
                    "stage_code": q.stage_code,
                    "stage_name": q.stage_name,
                    "probe_kind": q.probe_kind,
                    "reason_kr": q.reason_kr,
                    "info_gain": round(float(q.info_gain), 4),
                    "clear_prob": round(float(q.evaluation.clear_prob), 4),
                    "members": [
                        {
                            "loadout_id": m.loadout.loadout_id,
                            "char_id": m.loadout.operator.char_id,
                            "name": m.loadout.operator.name,
                            "skill_slot": m.loadout.skill_slot,
                            "rarity": m.loadout.operator.rarity,
                            "role_tag": m.role_tag,
                        }
                        for m in q.members
                    ],
                    "placements": [_serialize_placement_hint(p) for p in q.placements],
                }
                for q in queries
            ]
        }

    def list_records(
        self,
        *,
        limit: int = 60,
        offset: int = 0,
        stage: str = "",
        contributor: str = "",
    ) -> dict[str, Any]:
        recs = self._record_store.load_all()
        recs_sorted = sorted(recs, key=lambda r: r.created_at, reverse=True)
        stage_q = stage.strip().lower()
        contrib_q = contributor.strip().lower()
        filtered = recs_sorted
        if stage_q:
            filtered = [
                r
                for r in filtered
                if stage_q in r.stage_code.lower() or stage_q in r.stage_id.lower()
            ]
        if contrib_q:
            filtered = [r for r in filtered if r.contributor_id.lower() == contrib_q]

        eff_limit = max(1, min(limit, 200))
        eff_offset = max(0, offset)
        page_items = filtered[eff_offset : eff_offset + eff_limit]

        contributors = self._record_store.list_contributors()
        valid_ids = {lo.operator.char_id for lo in self.loadout_engine.bundle.loadouts}
        # Skip O(N^2) full-store audit when dataset is very large; audit full store for small datasets
        audits = (
            self._record_store.audit_records(valid_char_ids=valid_ids, include_excluded=True)
            if len(recs) <= 1000
            else {}
        )
        reg = self._record_store.load_trust_registry()
        return {
            "total": len(recs),
            "filtered_total": len(filtered),
            "offset": eff_offset,
            "limit": eff_limit,
            "import_batches": [
                {
                    "batch_id": b.batch_id,
                    "contributor_ids": list(b.contributor_ids),
                    "source_file": b.source_file,
                    "imported_count": b.imported_count,
                    "skipped_duplicates": b.skipped_duplicates,
                    "imported_at": b.imported_at,
                    "rolled_back": b.rolled_back,
                }
                for b in reversed(reg.import_batches[-20:])
            ],
            "contributors": [
                {
                    "contributor_id": c.contributor_id,
                    "display_name": c.display_name,
                    "status": c.status,
                    "trust_weight": c.trust_weight,
                    "record_count": c.total_records,
                    "clear_count": c.clear_count,
                    "fail_count": c.fail_count,
                    "suspect_label": c.suspect_label,
                }
                for c in contributors
            ],
            "items": [
                {
                    "record_id": r.record_id,
                    "stage_id": r.stage_id,
                    "stage_code": r.stage_code,
                    "cleared": r.cleared,
                    "stars": r.stars,
                    "challenge_mode": r.challenge_mode,
                    "fail_reason": r.fail_reason,
                    "source": r.source,
                    "contributor_id": r.contributor_id,
                    "created_at": r.created_at,
                    "notes": r.notes,
                    "squad": [
                        {
                            "char_id": m.char_id,
                            "skill_slot": m.skill_slot,
                            "phase": m.phase,
                            "level": m.level,
                        }
                        for m in r.squad
                    ],
                    "placement_count": len(r.placements),
                    "audit": (
                        {
                            "severity": audits[r.record_id].severity,
                            "badge": audits[r.record_id].badge,
                            "reasons": list(audits[r.record_id].reasons),
                        }
                        if r.record_id in audits
                        else {"severity": "ok", "badge": "정상", "reasons": []}
                    ),
                }
                for r in page_items
            ],
        }

    def export_records_bundle(self, payload: dict[str, Any]) -> dict[str, Any]:
        include_all = bool(payload.get("include_all_trusted", True))
        cid = str(payload.get("contributor_id") or "").strip() or None
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "bundle.json"
            bundle = self._record_store.export_bundle(
                out_p, contributor_id=cid, include_all_trusted=include_all
            )
            return {
                "ok": True,
                "record_count": len(bundle.records),
                "bundle": json.loads(out_p.read_text(encoding="utf-8")),
            }

    def import_records_bundle(self, payload: dict[str, Any]) -> dict[str, Any]:
        bundle_data = payload.get("bundle") if "bundle" in payload else payload
        if not isinstance(bundle_data, dict):
            raise ValueError("유효한 JSON 번들 객체가 필요합니다.")
        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / "bundle.json"
            in_p.write_text(json.dumps(bundle_data, ensure_ascii=False), encoding="utf-8")
            rep = self._record_store.import_bundle(in_p)
            return {
                "ok": True,
                "imported_count": rep.imported_count,
                "skipped_duplicates": rep.skipped_duplicates,
                "rejected_blocked": rep.rejected_blocked,
                "integrity_verified": rep.integrity_verified,
                "summary_kr": rep.summary_kr,
            }

    def add_clear_record(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_q = str(payload.get("stage_id") or payload.get("stage_code") or "").strip()
        if not stage_q:
            raise ValueError("stage_id가 필요합니다.")
        stage = self._stage_repo.load_stage(stage_q)
        raw_sq = payload.get("squad") or []
        if not raw_sq:
            raise ValueError("최소 1명 이상의 편성(squad)이 필요합니다.")
        roster = self._roster_store.load()
        members: list[ClearSquadMember] = []
        for item in raw_sq:
            if isinstance(item, str):
                lo = self._resolve_loadout_spec(item)
                sp = resolve_operator_spec(lo.operator, roster)
                members.append(
                    ClearSquadMember(
                        char_id=lo.operator.char_id,
                        skill_slot=lo.skill_slot,
                        phase=sp.phase,
                        level=sp.level,
                    )
                )
            else:
                members.append(
                    ClearSquadMember(
                        char_id=str(item["char_id"]),
                        skill_slot=int(item.get("skill_slot", 1)),
                        phase=int(item.get("phase", 2)),
                        level=int(item.get("level", 60)),
                    )
                )
        placements = [
            ClearPlacement(
                char_id=str(p["char_id"]),
                row=int(p["row"]),
                col=int(p["col"]),
                direction=int(p.get("direction", 0)) % 4,
                order=idx,
            )
            for idx, p in enumerate(payload.get("placements") or [])
        ]
        cleared = bool(payload.get("cleared", True))
        rec = ClearRecord(
            stage_id=stage.stage_id,
            stage_code=stage.code,
            squad=members,
            cleared=cleared,
            stars=int(payload.get("stars", 3 if cleared else 0)),
            challenge_mode=bool(payload.get("challenge_mode", False)),
            fail_reason=str(payload.get("fail_reason") or ""),
            notes=str(payload.get("notes") or ""),
            source=str(payload.get("source") or "web_ui"),
            placements=placements,
        )
        saved = self._record_store.add(rec)
        return {"ok": True, "record_id": saved.record_id}

    def delete_clear_record(self, record_id: str) -> dict[str, Any]:
        deleted = self._record_store.delete(record_id)
        return {"ok": deleted, "record_id": record_id}

    def update_clear_record(self, payload: dict[str, Any]) -> dict[str, Any]:
        record_id = str(payload.get("record_id") or "").strip()
        if not record_id:
            raise ValueError("record_id가 필요합니다.")
        existing = self._record_store.get(record_id)
        if existing is None:
            raise LookupError(f"기록을 찾을 수 없습니다: {record_id}")
        cleared = bool(payload.get("cleared", existing.cleared))
        stars = int(payload.get("stars", existing.stars))
        stars = max(0, min(3, stars)) if cleared else 0
        updated = existing.model_copy(
            update={
                "cleared": cleared,
                "stars": stars,
                "challenge_mode": bool(payload.get("challenge_mode", existing.challenge_mode)),
                "fail_reason": str(payload.get("fail_reason", existing.fail_reason) or "") if not cleared else "",
                "notes": str(payload.get("notes", existing.notes) or ""),
            }
        )
        saved = self._record_store.update(record_id, updated)
        return {"ok": saved is not None, "record_id": record_id}

    def rollback_import_batch_api(self, payload: dict[str, Any]) -> dict[str, Any]:
        batch_id = str(payload.get("batch_id") or "").strip()
        if not batch_id:
            raise ValueError("batch_id가 필요합니다.")
        removed = self._record_store.rollback_import_batch(batch_id)
        return {"ok": True, "batch_id": batch_id, "removed_count": removed}

    def update_contributor_trust(self, payload: dict[str, Any]) -> dict[str, Any]:
        cid = str(payload.get("contributor_id") or "").strip()
        action = str(payload.get("action") or "").strip().lower()
        if not cid:
            raise ValueError("contributor_id가 필요합니다.")
        if action == "quarantine":
            ent = self._record_store.quarantine_contributor(cid, str(payload.get("reason") or "웹 UI 격리"))
            return {"ok": True, "contributor_id": ent.contributor_id, "status": ent.status}
        elif action == "restore":
            ent = self._record_store.restore_contributor(cid)
            return {"ok": True, "contributor_id": ent.contributor_id, "status": ent.status}
        elif action == "block":
            removed = self._record_store.block_and_purge_contributor(
                cid, purge_shard=True, reason=str(payload.get("reason") or "웹 UI 차단 및 삭제")
            )
            return {"ok": True, "contributor_id": cid, "status": "blocked", "removed_count": removed}
        else:
            raise ValueError("action은 quarantine, restore, block 중 하나여야 합니다.")

    def export_copilot_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_q = str(payload.get("stage_id") or "").strip()
        stage = self._stage_repo.load_stage(stage_q)
        raw_sq = payload.get("squad") or []
        members = [
            ClearSquadMember(
                char_id=str(m["char_id"]),
                skill_slot=int(m.get("skill_slot", 1)),
                phase=int(m.get("phase", 2)),
                level=int(m.get("level", 90)),
            )
            for m in raw_sq
        ]
        placements = [
            ClearPlacement(
                char_id=str(p["char_id"]),
                row=int(p["row"]),
                col=int(p["col"]),
                direction=int(p.get("direction", 0)) % 4,
                order=idx,
            )
            for idx, p in enumerate(payload.get("placements") or [])
        ]
        return export_copilot(stage, members, placements, names=self.name_index)

    def import_copilot_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        data = payload.get("copilot") if "copilot" in payload else payload
        rec = parse_copilot(data, names=self.name_index, stage_repo=self._stage_repo)
        saved = self._record_store.add(rec)
        return {
            "ok": True,
            "record_id": saved.record_id,
            "stage_code": saved.stage_code,
            "squad_count": len(saved.squad),
            "placement_count": len(saved.placements),
        }

    # ------------------------------------------------------------------ 5. User Roster
    def get_roster(self) -> dict[str, Any]:
        r = self._roster_store.load()
        return {
            "restrict_to_owned": r.restrict_to_owned,
            "default_max_level": r.default_max_level,
            "owned_count": sum(1 for e in r.entries.values() if e.owned),
            "entries": {
                cid: {"char_id": e.char_id, "owned": e.owned, "phase": e.phase, "level": e.level}
                for cid, e in r.entries.items()
            },
        }

    def save_roster(self, payload: dict[str, Any]) -> dict[str, Any]:
        r = self._roster_store.load()
        if "restrict_to_owned" in payload:
            r.restrict_to_owned = bool(payload["restrict_to_owned"])
        if "default_max_level" in payload:
            r.default_max_level = bool(payload["default_max_level"])
        updates = payload.get("entries") or {}
        if isinstance(updates, dict):
            for cid, ent in updates.items():
                if not isinstance(ent, dict):
                    continue
                r.entries[cid] = RosterEntry(
                    char_id=cid,
                    owned=bool(ent.get("owned", True)),
                    phase=max(0, min(2, int(ent.get("phase", 2)))),
                    level=max(1, min(90, int(ent.get("level", 60)))),
                )
        self._roster_store.save(r)
        return self.get_roster()

    def scan_roster_base64_images(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_imgs = payload.get("images") or []
        if not raw_imgs:
            raise ValueError("스캔할 이미지(images)가 필요합니다.")
        ops = self._all_operators_list()
        cur_roster = self._roster_store.load()
        with tempfile.TemporaryDirectory() as td:
            paths: list[Path] = []
            for idx, item in enumerate(raw_imgs[:12]):
                data_url = str(item.get("data_url") or item.get("base64") or "")
                if not data_url:
                    continue
                b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
                raw_bytes = base64.b64decode(b64)
                ext = ".jpg" if "jpeg" in data_url[:40].lower() else ".png"
                fp = Path(td) / f"scan_{idx}{ext}"
                fp.write_bytes(raw_bytes)
                paths.append(fp)
            if not paths:
                raise ValueError("디코딩 가능한 이미지가 없습니다.")
            from src.roster_scanner import scan_roster_images

            res = scan_roster_images(paths, ops)

        return {
            "ok": True,
            "engine_used": res.engine_used,
            "image_count": res.image_count,
            "cards_detected": res.cards_detected,
            "warnings": list(res.warnings),
            "unmatched_texts": list(res.unmatched_texts[:40]),
            "items": [
                {
                    "char_id": it.char_id,
                    "name": it.name,
                    "rarity": it.rarity,
                    "profession": it.profession,
                    "phase": it.phase,
                    "level": it.level,
                    "confidence": round(float(it.confidence), 3),
                    "raw_name": it.raw_name,
                    "raw_level": it.raw_level,
                    "phase_uncertain": bool(it.phase_uncertain),
                    "warnings": list(it.warnings),
                    "already_owned": bool(
                        cur_roster.entries.get(it.char_id)
                        and cur_roster.entries[it.char_id].owned
                    ),
                }
                for it in res.items
            ],
        }

    def apply_scanned_roster_items(self, payload: dict[str, Any]) -> dict[str, Any]:
        from src.roster_scanner import ScannedRosterItem, apply_scanned_roster

        raw_items = payload.get("items") or []
        replace_owned = bool(payload.get("replace_owned", False))
        enable_restrict = bool(payload.get("enable_restrict", False))
        ops = self._all_operators_list()
        op_by_id = {o.char_id: o for o in ops}
        scanned: list[ScannedRosterItem] = []
        for it in raw_items:
            cid = str(it.get("char_id") or "").strip()
            op = op_by_id.get(cid)
            if op is None:
                continue
            scanned.append(
                ScannedRosterItem(
                    char_id=cid,
                    name=op.name,
                    rarity=op.rarity,
                    profession=op.profession,
                    phase=max(0, min(op.max_phase, int(it.get("phase", 2)))),
                    level=max(1, min(op.max_level, int(it.get("level", 60)))),
                    confidence=float(it.get("confidence", 1.0)),
                )
            )
        cur = self._roster_store.load()
        updated = apply_scanned_roster(
            cur,
            scanned,
            operators=ops,
            replace_owned=replace_owned,
            enable_restrict=enable_restrict,
        )
        self._roster_store.save(updated)
        return {"ok": True, "applied_count": len(scanned), "roster": self.get_roster()}

    def sync_operator_avatars(self) -> dict[str, Any]:
        summary = sync_unit_icons(
            include_allies=True,
            include_enemies=False,
            include_skills=False,
            avatar_dir=self.avatar_dir,
            workers=12,
            timeout_sec=6.0,
        )
        return {
            "ok": True,
            "total": int(summary.total),
            "downloaded": int(summary.downloaded),
            "skipped": int(summary.skipped),
            "failed": int(summary.failed),
        }

    # ------------------------------------------------------------------ 6. Roguelike (IS2~6) Hub & Draft Copilot
    def list_roguelike_topics(self) -> dict[str, Any]:
        tbl = self._stage_repo.get_roguelike_table()
        if tbl is None:
            return {"topics": []}
        return {
            "topics": [
                {
                    "topic_id": t.topic_id,
                    "short_code": t.short_code,
                    "name": t.name,
                    "max_grade": t.max_grade,
                    "stage_count": len(tbl.stages(t.topic_id)),
                    "relic_count": len(tbl.list_relics(t.topic_id)),
                }
                for t in tbl.topics()
            ]
        }

    def get_roguelike_topic_detail(self, topic_id: str) -> dict[str, Any]:
        tbl = self._stage_repo.get_roguelike_table()
        if tbl is None:
            raise ValueError("통합전략 데이터를 불러올 수 없습니다.")
        topic = tbl.get_topic(topic_id)
        if topic is None:
            raise ValueError(f"알 수 없는 통합전략 테마: {topic_id}")
        stages = tbl.stages(topic_id)
        relics = tbl.list_relics(topic_id)
        return {
            "topic": {
                "topic_id": topic.topic_id,
                "short_code": topic.short_code,
                "name": topic.name,
                "max_grade": topic.max_grade,
            },
            "stages": [
                {
                    "stage_id": s.stage_id,
                    "code": s.code,
                    "name": s.name,
                    "floor": s.floor,
                    "is_boss": s.is_boss,
                    "is_emergency": s.is_elite,
                }
                for s in stages
            ],
            "relics": [
                {
                    "relic_id": r.relic_id,
                    "name": r.name,
                    "usage": r.usage,
                    "is_band": "_band_" in r.relic_id,
                    "buff_count": len(r.buffs),
                }
                for r in relics[:400]
            ],
        }

    def aggregate_roguelike_relics(self, payload: dict[str, Any]) -> dict[str, Any]:
        tbl = self._stage_repo.get_roguelike_table()
        if tbl is None:
            raise ValueError("통합전략 데이터 없음")
        topic_id = str(payload.get("topic_id") or "").strip()
        relic_ids = [str(x) for x in (payload.get("relic_ids") or [])]
        ingots = max(0, int(payload.get("ingots") or 0))
        agg = aggregate_relic_buffs(tbl, topic_id, relic_ids, ingots=ingots)
        return {
            "relic_names": list(agg.relic_names),
            "summary_lines": list(agg.summary_lines),
            "deploy_limit_bonus": agg.deploy_limit_add,
            "initial_dp_bonus": int(round(agg.init_sp_add)),
            "global_aspd_add": round(float(agg.aspd_add), 1),
        }

    def recommend_roguelike_draft(self, payload: dict[str, Any]) -> dict[str, Any]:
        topic_id = str(payload.get("topic_id") or "").strip()
        stage_ids = [str(x) for x in (payload.get("stage_ids") or []) if str(x).strip()]
        if not topic_id or not stage_ids:
            raise ValueError("topic_id와 target stage_ids가 필요합니다.")
        tickets = [str(x) for x in (payload.get("tickets") or ["ALL"])]
        hope = max(0, int(payload.get("hope") if payload.get("hope") is not None else 6))
        grade = max(0, int(payload.get("grade") or 0))
        ingots = max(0, int(payload.get("ingots") or 0))
        relic_ids = [str(x) for x in (payload.get("relic_ids") or [])]
        top_k = max(1, min(25, int(payload.get("top_k") or 10)))

        squad_members: list[DraftSquadMember] = []
        for item in payload.get("squad") or []:
            if isinstance(item, str):
                lo = self._resolve_loadout_spec(item)
                squad_members.append(
                    DraftSquadMember(
                        char_id=lo.operator.char_id,
                        phase=min(2, lo.operator.max_phase),
                        skill_slot=lo.skill_slot,
                    )
                )
            elif isinstance(item, dict):
                squad_members.append(
                    DraftSquadMember(
                        char_id=str(item["char_id"]),
                        phase=int(item.get("phase", 1)),
                        skill_slot=int(item.get("skill_slot", 1)),
                    )
                )

        res = self.roguelike_copilot.recommend_draft_picks(
            topic_id=topic_id,
            target_stage_ids=stage_ids,
            ticket_professions=tickets,
            current_squad=squad_members,
            hope=hope,
            grade=grade,
            relic_ids=relic_ids,
            ingots=ingots,
            roster=self._roster_store.load(),
            top_k=top_k,
        )
        return {
            "topic_name": res.topic_name,
            "grade": res.grade,
            "available_hope": res.available_hope,
            "target_stage_codes": list(res.target_stage_codes),
            "baseline_clear_prob": round(float(res.baseline_clear_prob), 4),
            "baseline_bottleneck_gate": res.baseline_bottleneck_gate,
            "relic_summary": list(res.relics.summary_lines),
            "picks": [
                {
                    "char_id": p.char_id,
                    "name": p.name,
                    "rarity": p.rarity,
                    "profession": p.profession,
                    "action": p.action,
                    "target_phase": p.target_phase,
                    "skill_label": p.skill_label,
                    "hope_cost": p.hope_cost,
                    "new_clear_prob": round(float(p.new_clear_prob), 4),
                    "delta_clear_prob": round(float(p.delta_clear_prob), 4),
                    "reason": p.reason,
                }
                for p in res.picks
            ],
        }

    # ------------------------------------------------------------------ 7. Live Monitor (Read-Only Window Capture)
    def _ensure_monitor_session(self) -> Any:
        with self._lock:
            if self._monitor_session is None:
                from src.live_monitor import LiveMonitorSession

                ops = self._all_operators_list()
                roster = self._roster_store.load()
                stage_map = {
                    s.code.upper(): (s.stage_id, s.code)
                    for s in self._stage_repo.list_playable_stages()
                }
                self._monitor_session = LiveMonitorSession(
                    ops, roster, known_stage_map=stage_map
                )
            return self._monitor_session

    def list_monitor_windows(self) -> dict[str, Any]:
        try:
            from src.live_monitor import list_visible_windows
        except ImportError as exc:
            return {
                "windows": [],
                "available": False,
                "reason": f"라이브 모니터 선택 의존성(opencv-python / pillow)이 설치되지 않았습니다: {exc}",
            }
        wins = list_visible_windows()
        return {
            "windows": [
                {
                    "hwnd": w.hwnd,
                    "title": w.title,
                    "process_name": w.process_name,
                    "pid": w.pid,
                    "width": w.width,
                    "height": w.height,
                    "is_game_candidate": w.is_game_candidate,
                    "label": w.display_label,
                }
                for w in wins
            ]
        }

    def _serialize_monitor_draft(self, d: Any) -> dict[str, Any]:
        return {
            "draft_id": d.draft_id,
            "stage_code": d.stage_code,
            "stage_id": d.stage_id,
            "cleared": bool(d.cleared),
            "stars": int(d.stars),
            "challenge_mode": bool(d.challenge_mode),
            "squad_count": len(d.squad),
            "operator_names": list(d.operator_names),
            "placement_count": len(d.placements),
            "captured_at": d.captured_at,
            "notes": d.notes,
        }

    def capture_monitor_once(self, payload: dict[str, Any]) -> dict[str, Any]:
        import cv2
        from src.live_monitor import SCREEN_KIND_KR, capture_process_window

        hwnd = int(payload.get("hwnd") or 0)
        if hwnd <= 0:
            raise ValueError("캡처할 창(hwnd)을 선택하세요.")
        prefer_gpu = bool(payload.get("prefer_gpu_compat", False))
        force_analyze = bool(payload.get("force_analyze", False))
        auto_save_roster = bool(payload.get("auto_save_roster", True))

        res = capture_process_window(hwnd=hwnd, prefer_gpu_compat=prefer_gpu)
        if res.frame is None or res.status != "ok":
            return {
                "ok": False,
                "status": res.status,
                "message": res.message or "창 캡처 실패",
            }
        sess = self._ensure_monitor_session()
        if "enable_roster_watch" in payload:
            sess.enable_roster_watch = bool(payload["enable_roster_watch"])
        if "enable_battle_watch" in payload:
            sess.enable_battle_watch = bool(payload["enable_battle_watch"])

        events = sess.process_frame(res.frame, now_ts=time.time(), force_analyze=force_analyze)

        # Resize preview to max 640px wide JPEG for crisp, fast UI display
        h, w = res.frame.shape[:2]
        scale = min(1.0, 640.0 / max(1, w))
        prev = cv2.resize(res.frame, (int(w * scale), int(h * scale))) if scale < 1.0 else res.frame
        ok_enc, buf = cv2.imencode(".jpg", prev, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        preview_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok_enc else ""

        roster_added = 0
        messages: list[str] = []
        screen_kind_val = "unknown"
        screen_kind_kr = "화면 감지 대기"
        for ev in events:
            if ev.screen_kind is not None:
                screen_kind_val = ev.screen_kind.value
                screen_kind_kr = SCREEN_KIND_KR.get(ev.screen_kind, ev.screen_kind.value)
            if ev.message:
                messages.append(ev.message)
            if ev.roster_items:
                roster_added += len(ev.roster_items)
                for ri in ev.roster_items:
                    self._monitor_scanned_ids.add(ri.char_id)
            if ev.record_draft is not None:
                if not any(x.draft_id == ev.record_draft.draft_id for x in self._monitor_drafts):
                    self._monitor_drafts.insert(0, ev.record_draft)

        if roster_added > 0 and auto_save_roster:
            self._roster_store.save(sess.roster)

        return {
            "ok": True,
            "status": "ok",
            "method": res.method,
            "screen_kind": screen_kind_val,
            "screen_kind_kr": screen_kind_kr,
            "message": " / ".join(messages) if messages else "변화 없음 (대기 중)",
            "roster_added": roster_added,
            "roster_updated": 0,
            "can_undo_roster": sess.can_undo_roster(),
            "preview_data_url": f"data:image/jpeg;base64,{preview_b64}" if preview_b64 else "",
            "draft": self._serialize_monitor_draft(self._monitor_drafts[0]) if self._monitor_drafts else None,
            "drafts": [self._serialize_monitor_draft(d) for d in self._monitor_drafts[:20]],
        }

    def undo_monitor_roster(self) -> dict[str, Any]:
        sess = self._ensure_monitor_session()
        prev = sess.undo_last_roster_update()
        if prev is not None:
            self._roster_store.save(prev)
            return {"ok": True}
        return {"ok": False, "message": "되돌릴 로스터 변경 내역이 없습니다."}

    def save_monitor_draft(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        p = payload or {}
        did = str(p.get("draft_id") or "").strip()
        target = None
        for d in self._monitor_drafts:
            if not did or d.draft_id == did:
                target = d
                break
        if target is None:
            raise ValueError("저장할 전투 결과 초안이 없습니다.")
        if p.get("stage_code"):
            sc = str(p["stage_code"]).strip()
            target.stage_code = sc
            try:
                st = self._stage_repo.load_stage(sc)
                target.stage_id = st.stage_id
            except Exception:
                pass
        if "cleared" in p:
            target.cleared = bool(p["cleared"])
        if "stars" in p:
            target.stars = max(0, min(3, int(p["stars"])))
        if "challenge_mode" in p:
            target.challenge_mode = bool(p["challenge_mode"])
        if "notes" in p:
            target.notes = str(p["notes"])
        rec = ClearRecord(
            stage_id=target.stage_id or target.stage_code,
            stage_code=target.stage_code,
            squad=list(target.squad),
            cleared=bool(target.cleared),
            stars=int(target.stars),
            challenge_mode=bool(target.challenge_mode),
            notes=str(target.notes or ""),
            source="live_monitor",
            placements=list(target.placements),
        )
        saved = self._record_store.add(rec)
        self._monitor_drafts = [d for d in self._monitor_drafts if d.draft_id != target.draft_id]
        return {"ok": True, "record_id": saved.record_id, "stage_code": saved.stage_code}

    def discard_monitor_draft(self, payload: dict[str, Any]) -> dict[str, Any]:
        did = str(payload.get("draft_id") or "").strip()
        before = len(self._monitor_drafts)
        if did:
            self._monitor_drafts = [d for d in self._monitor_drafts if d.draft_id != did]
        elif self._monitor_drafts:
            self._monitor_drafts.pop(0)
        return {"ok": True, "removed": before - len(self._monitor_drafts)}

    def list_monitor_unscanned(self, *, exclude_owned: bool = True) -> dict[str, Any]:
        ops = self._all_operators_list()
        roster = self._roster_store.load()
        try:
            from src.roster_scanner import list_unscanned_operators

            unscanned = list_unscanned_operators(
                ops,
                self._monitor_scanned_ids,
                roster=roster,
                exclude_already_in_roster=exclude_owned,
            )
        except ImportError:
            unscanned = [
                o
                for o in ops
                if o.char_id not in self._monitor_scanned_ids
                and not (
                    exclude_owned
                    and roster.entries.get(o.char_id) is not None
                    and roster.entries[o.char_id].owned
                )
            ]
        return {
            "total": len(unscanned),
            "items": [self._serialize_operator(o, full=False) for o in unscanned[:120]],
        }


_MAX_POST_BODY_BYTES = 32 * 1024 * 1024  # 32 MiB cap for base64 roster scans


def _is_allowed_origin(origin: str) -> bool:
    """Allow only loopback web origins and Electron local file:// origins."""
    val = origin.strip()
    if not val:
        return True
    if val == "null" or val.startswith("file://"):
        return True
    try:
        parsed = urllib.parse.urlparse(val)
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    return (parsed.hostname or "").lower() in ("localhost", "127.0.0.1", "::1")


def _status_for_exception(exc: Exception) -> HTTPStatus:
    if isinstance(exc, FileNotFoundError):
        return HTTPStatus.NOT_FOUND
    if isinstance(exc, ImportError):
        return HTTPStatus.NOT_IMPLEMENTED
    if isinstance(exc, (ValueError, KeyError, LookupError, TypeError)):
        return HTTPStatus.BAD_REQUEST
    return HTTPStatus.INTERNAL_SERVER_ERROR


def create_api_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    service: StonefishApiService | None = None,
) -> ThreadingHTTPServer:
    """Create a configured `ThreadingHTTPServer` bound to `(host, port)`."""
    svc = service or StonefishApiService()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _origin(self) -> str:
            return str(self.headers.get("Origin") or "").strip()

        def _reject_disallowed_origin(self) -> bool:
            origin = self._origin()
            if origin and not _is_allowed_origin(origin):
                self._send_json(
                    {"error": f"Disallowed Origin: {origin}"},
                    HTTPStatus.FORBIDDEN,
                )
                return True
            return False

        def _send_cors(self) -> None:
            origin = self._origin()
            if origin and _is_allowed_origin(origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._send_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # noqa: N802
            if self._reject_disallowed_origin():
                return
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors()
            self.end_headers()

        def do_DELETE(self) -> None:  # noqa: N802
            if self._reject_disallowed_origin():
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            try:
                if path.startswith("/api/records/"):
                    rid = urllib.parse.unquote(path[len("/api/records/") :]).strip()
                    self._send_json(svc.delete_clear_record(rid))
                else:
                    self._send_json({"error": f"Unknown DELETE endpoint: {path}"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, _status_for_exception(exc))

        def do_GET(self) -> None:  # noqa: N802
            if self._reject_disallowed_origin():
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = urllib.parse.parse_qs(parsed.query)

            def _q(key: str, default: str = "") -> str:
                vals = qs.get(key)
                return vals[0] if vals else default

            try:
                if path == "/api/health":
                    self._send_json(svc.get_health())
                elif path == "/api/operators":
                    rar_s = _q("rarity")
                    rar = int(rar_s) if rar_s.isdigit() else None
                    self._send_json(
                        svc.list_operators(
                            q=_q("q"),
                            profession=_q("profession"),
                            rarity=rar,
                            limit=int(_q("limit", "80") or "80"),
                        )
                    )
                elif path.startswith("/api/operators/"):
                    op_q = urllib.parse.unquote(path[len("/api/operators/") :])
                    self._send_json(svc.get_operator_detail(op_q))
                elif path == "/api/loadout/similar":
                    q_op = _q("query")
                    if not q_op:
                        self._send_json({"error": "query 파라미터가 필요합니다."}, HTTPStatus.BAD_REQUEST)
                        return
                    sk_s = _q("skill")
                    sk = int(sk_s) if sk_s.isdigit() else None
                    self._send_json(
                        svc.find_similar_loadouts(
                            query=q_op,
                            skill_slot=sk,
                            top_k=int(_q("top_k", "12") or "12"),
                            mode=_q("mode", "full") or "full",
                            profession=_q("profession") or None,
                        )
                    )
                elif path == "/api/stages":
                    self._send_json(
                        svc.list_stages(
                            q=_q("q"),
                            stage_type=_q("type", "ALL"),
                            limit=int(_q("limit", "200") or "200"),
                            offset=int(_q("offset", "0") or "0"),
                        )
                    )
                elif path == "/api/stages-gallery":
                    self._send_json(
                        svc.list_stages_gallery(
                            q=_q("q"),
                            stage_type=_q("type", "ALL"),
                            page=int(_q("page", "1") or "1"),
                            page_size=int(_q("page_size", "18") or "18"),
                        )
                    )
                elif path.startswith("/api/stages/"):
                    stage_q = urllib.parse.unquote(path[len("/api/stages/") :])
                    gr_s = _q("grade", "0")
                    ing_s = _q("ingots", "0")
                    rel_raw = _q("relics", "")
                    rel_list = [x.strip() for x in rel_raw.split(",") if x.strip()]
                    self._send_json(
                        svc.get_stage_detail(
                            stage_q,
                            grade=int(gr_s) if gr_s.isdigit() else 0,
                            relic_ids=rel_list,
                            ingots=int(ing_s) if ing_s.isdigit() else 0,
                        )
                    )
                elif path == "/api/records":
                    self._send_json(
                        svc.list_records(
                            limit=int(_q("limit", "60") or "60"),
                            offset=int(_q("offset", "0") or "0"),
                            stage=_q("stage"),
                            contributor=_q("contributor"),
                        )
                    )
                elif path == "/api/models/scoreboard":
                    self._send_json(svc.get_scoreboard())
                elif path == "/api/roster":
                    self._send_json(svc.get_roster())
                elif path == "/api/active-learning/queries":
                    self._send_json(
                        svc.get_active_learning_queries(
                            stage_id=_q("stage_id"),
                            top_k=int(_q("top_k", "5") or "5"),
                        )
                    )
                elif path == "/api/roguelike/topics":
                    self._send_json(svc.list_roguelike_topics())
                elif path.startswith("/api/roguelike/topic/"):
                    tid = urllib.parse.unquote(path[len("/api/roguelike/topic/") :])
                    self._send_json(svc.get_roguelike_topic_detail(tid))
                elif path == "/api/monitor/windows":
                    self._send_json(svc.list_monitor_windows())
                elif path == "/api/monitor/unscanned":
                    excl = _q("exclude_owned", "1") not in ("0", "false", "False")
                    self._send_json(svc.list_monitor_unscanned(exclude_owned=excl))
                elif path.startswith("/api/avatar/"):
                    cid = urllib.parse.unquote(path[len("/api/avatar/") :]).strip()
                    if "/" in cid or "\\" in cid or ".." in cid:
                        self._send_json({"error": "invalid char_id"}, HTTPStatus.BAD_REQUEST)
                        return
                    fp = svc.avatar_dir / f"{cid}.png"
                    if not fp.is_file():
                        self._send_json({"error": "avatar not cached"}, HTTPStatus.NOT_FOUND)
                        return
                    raw = fp.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self._send_cors()
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                else:
                    self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, _status_for_exception(exc))

        def do_POST(self) -> None:  # noqa: N802
            if self._reject_disallowed_origin():
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            raw_len = self.headers.get("Content-Length", "0") or "0"
            try:
                length = int(raw_len)
            except ValueError:
                self._send_json({"error": "Invalid Content-Length header"}, HTTPStatus.BAD_REQUEST)
                return
            if length < 0:
                self._send_json({"error": "Negative Content-Length header"}, HTTPStatus.BAD_REQUEST)
                return
            if length > _MAX_POST_BODY_BYTES:
                self._send_json(
                    {"error": f"Request body exceeds {_MAX_POST_BODY_BYTES} bytes limit"},
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                )
                return
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            except Exception:
                self._send_json({"error": "Invalid JSON body"}, HTTPStatus.BAD_REQUEST)
                return

            try:
                if path == "/api/system/build":
                    self._send_json(svc.run_system_build(payload))
                elif path == "/api/system/switch-server":
                    self._send_json(svc.switch_server_api(payload))
                elif path == "/api/system/build-names":
                    self._send_json(svc.rebuild_operator_names_api())
                elif path == "/api/patterns/rebuild":
                    self._send_json(svc.rebuild_pattern_codebook())
                elif path == "/api/loadout/similar":
                    cw = payload.get("custom_weights")
                    rar = payload.get("rarity")
                    self._send_json(
                        svc.find_similar_loadouts(
                            query=str(payload.get("query") or ""),
                            skill_slot=int(payload["skill_slot"]) if payload.get("skill_slot") is not None else None,
                            top_k=int(payload.get("top_k") or 12),
                            mode=str(payload.get("mode") or "full"),
                            custom_weights={k: float(v) for k, v in cw.items()} if isinstance(cw, dict) else None,
                            profession=payload.get("profession"),
                            rarity=int(rar) if rar is not None and str(rar) != "" else None,
                            exclude_same_operator=bool(payload.get("exclude_same_operator", True)),
                        )
                    )
                elif path == "/api/loadout/compare":
                    self._send_json(svc.compare_loadouts_pair(payload))
                elif path == "/api/combat/compare":
                    self._send_json(svc.compare_combat_dps(payload))
                elif path == "/api/surface/compare":
                    self._send_json(svc.compare_surfaces(payload))
                elif path == "/api/surface/match":
                    self._send_json(svc.match_surface_point(payload))
                elif path == "/api/synergy/next-op":
                    self._send_json(svc.suggest_next_operators(payload))
                elif path == "/api/synergy/train":
                    self._send_json(svc.train_synergy_model(payload))
                elif path == "/api/recommend/min-spec":
                    self._send_json(svc.recommend_min_spec(payload))
                elif path == "/api/recommend/evaluate":
                    self._send_json(svc.evaluate_custom_squad_api(payload))
                elif path == "/api/recommend/pattern-only":
                    self._send_json(svc.recommend_pattern_only(payload))
                elif path == "/api/placements/recommend":
                    self._send_json(svc.recommend_custom_placements(payload))
                elif path == "/api/placements/manual-range":
                    self._send_json(svc.manual_placement_range(payload))
                elif path == "/api/sim/run":
                    self._send_json(svc.run_battle_simulation(payload))
                elif path == "/api/sim/optimize":
                    self._send_json(svc.optimize_battle_placements(payload))
                elif path == "/api/records/add":
                    self._send_json(svc.add_clear_record(payload))
                elif path == "/api/records/update":
                    self._send_json(svc.update_clear_record(payload))
                elif path == "/api/records/rollback-batch":
                    self._send_json(svc.rollback_import_batch_api(payload))
                elif path == "/api/records/trust":
                    self._send_json(svc.update_contributor_trust(payload))
                elif path == "/api/records/bundle/export":
                    self._send_json(svc.export_records_bundle(payload))
                elif path == "/api/records/bundle/import":
                    self._send_json(svc.import_records_bundle(payload))
                elif path == "/api/copilot/export":
                    self._send_json(svc.export_copilot_json(payload))
                elif path == "/api/copilot/import":
                    self._send_json(svc.import_copilot_json(payload))
                elif path == "/api/models/simplex/train":
                    self._send_json(svc.train_simplex_model(payload))
                elif path == "/api/models/simplex/reset":
                    self._send_json(svc.reset_simplex_model())
                elif path == "/api/models/scoreboard/run":
                    self._send_json(svc.run_scoreboard_eval(payload))
                elif path == "/api/roster":
                    self._send_json(svc.save_roster(payload))
                elif path == "/api/roster/scan-images":
                    self._send_json(svc.scan_roster_base64_images(payload))
                elif path == "/api/roster/apply-scan":
                    self._send_json(svc.apply_scanned_roster_items(payload))
                elif path == "/api/avatars/sync":
                    self._send_json(svc.sync_operator_avatars())
                elif path == "/api/roguelike/relics/aggregate":
                    self._send_json(svc.aggregate_roguelike_relics(payload))
                elif path == "/api/roguelike/draft":
                    self._send_json(svc.recommend_roguelike_draft(payload))
                elif path == "/api/monitor/capture":
                    self._send_json(svc.capture_monitor_once(payload))
                elif path == "/api/monitor/undo-roster":
                    self._send_json(svc.undo_monitor_roster())
                elif path == "/api/monitor/save-draft":
                    self._send_json(svc.save_monitor_draft(payload))
                elif path == "/api/monitor/discard-draft":
                    self._send_json(svc.discard_monitor_draft(payload))
                else:
                    self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, _status_for_exception(exc))

    return ThreadingHTTPServer((host, int(port)), _Handler)
