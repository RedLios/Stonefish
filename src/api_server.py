"""Headless local HTTP JSON API server bridging Stonefish Core to the Web / Electron UI.

Uses Python's standard library `ThreadingHTTPServer` (zero extra pip dependencies, zero PyQt5
imports) so the React + Electron Crystal UI can call all Stonefish engines directly on localhost
while keeping Safe Core distributions 100% read-only and lightweight.

Endpoints:
  GET  /api/health
  GET  /api/operators?q=&profession=&rarity=&limit=60
  GET  /api/loadout/similar?query=<id_or_name>&skill=<slot>&top_k=10
  GET  /api/stages?q=&type=ALL&limit=60
  GET  /api/stages/<stage_id>
  POST /api/synergy/next-op
  POST /api/recommend/min-spec
  GET  /api/records?limit=50
  GET  /api/avatar/<char_id>
"""

from __future__ import annotations

import json
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from src.active_learner import ActiveLearningController
from src.clear_records import ClearRecordStore
from src.config import ARTIFACTS_DIR, AVATAR_CACHE_DIR, SCHEMA_VERSION
from src.loadout import LoadoutSimilarityEngine, OperatorLoadout
from src.map_patterns import MapPatternCodebook, get_or_build_pattern_codebook
from src.roster import UserRosterStore
from src.stage import StageProfile, StageRepository
from src.synergy_transformer import SynergyModelManager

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


class StonefishApiService:
    """Thread-safe lazy container around Stonefish's headless analytical engines."""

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
        self._stage_repo = stage_repo or StageRepository()
        self._record_store = record_store or ClearRecordStore()
        self._roster_store = UserRosterStore()
        self._codebook: MapPatternCodebook | None = None
        self._advisor: ActiveLearningController | None = None
        self._synergy_mgr: SynergyModelManager | None = None
        self._stage_list_cache: list[Any] | None = None

    @property
    def loadout_engine(self) -> LoadoutSimilarityEngine:
        with self._lock:
            if self._loadout_engine is None:
                self._loadout_engine = LoadoutSimilarityEngine.from_artifacts(self.artifacts_dir)
            return self._loadout_engine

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

    def _has_avatar(self, char_id: str) -> bool:
        return (self.avatar_dir / f"{char_id}.png").is_file()

    def _serialize_operator(self, op: Any) -> dict[str, Any]:
        return {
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
            "cost": op.cost,
            "block_cnt": op.block_cnt,
            "max_hp": op.max_hp,
            "atk": op.atk,
            "defense": op.defense,
            "magic_resistance": op.magic_resistance,
            "skills": [
                {"slot": s.slot, "name": s.name, "sp_cost": s.sp_cost, "skill_type": s.skill_type}
                for s in op.skills
            ],
            "talents": [{"name": t.name, "description": t.description} for t in op.talents],
            "avatar_url": f"/api/avatar/{op.char_id}" if self._has_avatar(op.char_id) else None,
        }

    # ------------------------------------------------------------------ Endpoint Handlers
    def get_health(self) -> dict[str, Any]:
        eng = self.loadout_engine
        cb = self.codebook
        recs = self._record_store.load_all()
        unique_ops = {lo.operator.char_id for lo in eng.bundle.loadouts}
        return {
            "ok": True,
            "mode": "safe_core",
            "schema_version": SCHEMA_VERSION,
            "operator_count": len(unique_ops),
            "loadout_count": len(eng.bundle.loadouts),
            "codebook_stages": len(cb.corpus_stage_ids),
            "codebook_k_3x3": cb.k_3x3,
            "codebook_k_4x3": cb.k_4x3,
            "clear_record_count": len(recs),
        }

    def list_operators(
        self,
        *,
        q: str = "",
        profession: str = "",
        rarity: int | None = None,
        limit: int = 60,
    ) -> dict[str, Any]:
        eng = self.loadout_engine
        seen: dict[str, Any] = {}
        for lo in eng.bundle.loadouts:
            seen.setdefault(lo.operator.char_id, lo.operator)

        ops = sorted(seen.values(), key=lambda o: (-o.rarity, o.profession, o.name))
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
        items = [self._serialize_operator(o) for o in filtered[: max(1, min(limit, 500))]]
        return {"total": total, "items": items}

    def find_similar_loadouts(
        self,
        *,
        query: str,
        skill_slot: int | None = None,
        top_k: int = 12,
        mode: str = "full",
    ) -> dict[str, Any]:
        eng = self.loadout_engine
        src_lo, matches = eng.find_similar(
            query,
            skill_slot=skill_slot,
            top_k=max(1, min(top_k, 40)),
            mode=mode,  # type: ignore[arg-type]
        )

        def _lo_summary(lo: OperatorLoadout) -> dict[str, Any]:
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

        return {
            "source": _lo_summary(src_lo),
            "matches": [
                {
                    **_lo_summary(m.loadout),
                    "similarity": round(float(m.cosine_similarity), 4),
                    "group_similarities": {
                        k: round(float(v), 4) for k, v in m.group_similarities.items()
                    },
                }
                for m in matches
            ],
        }

    def list_stages(self, *, q: str = "", stage_type: str = "ALL", limit: int = 60) -> dict[str, Any]:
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

        total = len(filtered)
        items = [
            {
                "stage_id": s.stage_id,
                "code": s.code,
                "name": s.name,
                "zone_id": s.zone_id,
                "stage_type": getattr(s, "stage_type", ""),
                "danger_level": getattr(s, "danger_level", ""),
            }
            for s in filtered[: max(1, min(limit, 300))]
        ]
        return {"total": total, "items": items}

    def get_stage_detail(self, stage_query: str) -> dict[str, Any]:
        stage: StageProfile = self._stage_repo.load_stage(stage_query)
        recon = self.codebook.reconstruct_map(stage, top_motifs=10, top_similar_stages=5)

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
                }
                for cell in row_cells
            ]
            for row_cells in stage.tile_grid
        ]
        routes_payload = [
            {"motion_mode": rt.motion_mode, "points": [[int(x), int(y)] for x, y in rt.points]}
            for rt in stage.routes_preview
        ]
        enemies_payload = [
            {
                "enemy_id": e.enemy_id,
                "name": e.name,
                "level_type": e.level_type,
                "count": e.count,
                "max_hp": round(float(e.max_hp), 1),
                "atk": round(float(e.atk), 1),
                "defense": round(float(e.defense), 1),
                "magic_resistance": round(float(e.magic_resistance), 1),
                "motion": e.motion,
                "gimmick_tags": list(e.gimmick_tags[:5]),
            }
            for e in sorted(
                stage.enemies.entries,
                key=lambda x: (2 if x.level_type == "BOSS" else (1 if x.level_type == "ELITE" else 0), x.max_hp * x.count),
                reverse=True,
            )[:24]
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
            "tile_grid": grid_payload,
            "routes_preview": routes_payload,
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

    def suggest_next_operators(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or payload.get("stage") or "").strip()
        if not stage_query:
            raise ValueError("stage_id가 필요합니다.")
        stage = self._stage_repo.load_stage(stage_query)
        seeds_raw = payload.get("seeds") or []
        top_k = max(1, min(30, int(payload.get("top_k") or 10)))

        eng = self.loadout_engine
        seed_loadouts: list[OperatorLoadout] = []
        for raw in seeds_raw:
            tok = str(raw).strip()
            if not tok:
                continue
            slot: int | None = None
            if "#" in tok:
                n_part, sk_part = tok.split("#", 1)
                sk_s = sk_part.strip().upper().lstrip("S")
                if sk_s.isdigit():
                    slot = int(sk_s)
                tok = n_part.strip()
            _, lo = eng.resolve_loadout(tok, skill_slot=slot)
            seed_loadouts.append(lo)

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

    def recommend_min_spec(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or payload.get("stage") or "").strip()
        if not stage_query:
            raise ValueError("stage_id가 필요합니다.")
        stage = self._stage_repo.load_stage(stage_query)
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
            "placements": [
                {
                    "char_id": p.loadout.operator.char_id,
                    "name": p.loadout.operator.name,
                    "skill_slot": p.loadout.skill_slot,
                    "row": p.row,
                    "col": p.col,
                    "direction": p.direction,
                    "role_tag": p.role_tag,
                    "is_token": p.is_token,
                    "reason": p.reason,
                    "base_range_cells": [[int(r), int(c)] for r, c in p.base_range_cells],
                }
                for p in rec.placements
            ],
        }

    def list_records(self, *, limit: int = 50) -> dict[str, Any]:
        recs = self._record_store.load_all()
        recs_sorted = sorted(recs, key=lambda r: r.created_at, reverse=True)
        contributors = self._record_store.list_contributors()
        return {
            "total": len(recs),
            "contributors": [
                {
                    "contributor_id": c.contributor_id,
                    "display_name": c.display_name,
                    "status": c.status,
                    "record_count": c.total_records,
                    "clear_count": c.clear_count,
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
                }
                for r in recs_sorted[: max(1, min(limit, 200))]
            ],
        }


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

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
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
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors()
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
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
                            limit=int(_q("limit", "60") or "60"),
                        )
                    )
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
                        )
                    )
                elif path == "/api/stages":
                    self._send_json(
                        svc.list_stages(
                            q=_q("q"),
                            stage_type=_q("type", "ALL"),
                            limit=int(_q("limit", "60") or "60"),
                        )
                    )
                elif path.startswith("/api/stages/"):
                    stage_q = urllib.parse.unquote(path[len("/api/stages/") :])
                    self._send_json(svc.get_stage_detail(stage_q))
                elif path == "/api/records":
                    self._send_json(svc.list_records(limit=int(_q("limit", "50") or "50")))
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
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            except Exception:
                self._send_json({"error": "Invalid JSON body"}, HTTPStatus.BAD_REQUEST)
                return

            try:
                if path == "/api/synergy/next-op":
                    self._send_json(svc.suggest_next_operators(payload))
                elif path == "/api/recommend/min-spec":
                    self._send_json(svc.recommend_min_spec(payload))
                else:
                    self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    return ThreadingHTTPServer((host, int(port)), _Handler)
