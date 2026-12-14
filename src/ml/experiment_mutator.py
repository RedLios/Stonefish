"""Autonomous gameplay experiment mutator and prioritized queue builder.

Generates high-information-gain squad, skill, tile-placement, facing-direction, and
deploy-order mutations strictly within the user's `UserRoster`, compiles each candidate
into a `BattleActionPlan` (optionally verified by `battle_sim.py`), deduplicates against
prior `ClearRecord`s and queue history, and prioritizes Simplex-vs-BattleSim disagreement
and boundary-proximity probes.

Headless-safe: zero PyQt5 dependency.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from src.sim.action_plan import (
    BattleActionPlan,
    MutationKind,
    compile_battle_action_plan,
)
from src.ml.active_learner import (
    ActiveLearningController,
    RecommendedSquadMember,
    TilePlacementHint,
    can_place_loadout_on_cell,
    create_manual_placement_hint,
    recommend_tile_placements,
)
from src.sim.battle_sim import (
    BattleSimResult,
    optimize_placements_with_simulator,
    simulate_stage_battle,
)
from src.ml.clear_records import ClearRecord, ClearSquadMember
from src.operators.loadout import LoadoutSimilarityEngine, OperatorLoadout
from src.core.roster import UserRoster, resolve_operator_spec
from src.ml.squad_transformer import (
    build_stage_physics_context,
    compute_loadout_stage_capabilities,
)
from src.sim.stage import StageProfile, StageRepository


@dataclass(frozen=True)
class MutationConfig:
    """Knobs controlling how many gameplay variations are synthesized per stage."""

    max_plans_per_stage: int = 8
    practice_mode: bool = True
    challenge_mode: bool = False
    include_frontier: bool = True
    include_ablation: bool = True
    include_similar_swap: bool = True
    include_skill_swap: bool = True
    include_placement_mutations: bool = True
    run_battle_sim: bool = True
    optimize_squad_placements: bool = True
    max_sim_evals: int = 16
    random_seed: int = 42


def _unlocked_skill_slots(op_rarity: int, phase: int, available_slots: Sequence[int]) -> list[int]:
    """Return skill slots legitimately unlocked at the given promotion `phase`."""
    if op_rarity <= 3:
        max_slot = 1 if phase >= 0 else 0
    elif op_rarity == 4:
        max_slot = 2 if phase >= 1 else 1
    else:
        max_slot = 3 if phase >= 2 else (2 if phase >= 1 else 1)
    return [s for s in available_slots if s == 0 or s <= max_slot]


def _member_from_loadout(
    loadout: OperatorLoadout,
    roster: UserRoster,
    *,
    role_tag: str = "",
) -> RecommendedSquadMember:
    spec = resolve_operator_spec(loadout.operator, roster)
    return RecommendedSquadMember(
        loadout=loadout,
        phase=spec.phase,
        level=spec.level,
        spec_cost=spec.spec_cost,
        primary_gate_idx=0,
        primary_gate_name="변형 실험",
        synergy_scale=1.0,
        role_tag=role_tag or "근거리/딜러",
    )


def _existing_squad_signatures(records: Sequence[ClearRecord]) -> set[tuple[str, tuple[tuple[str, int, int, int], ...]]]:
    return {(r.stage_id, r.squad_signature()) for r in records}


def _existing_full_signatures(records: Sequence[ClearRecord]) -> set[tuple[str, tuple[tuple[str, int, int, int], ...], tuple[tuple[str, int, int, int, int], ...]]]:
    sigs = set()
    for r in records:
        p_sig = tuple(
            (p.char_id, p.row, p.col, p.direction, p.order)
            for p in sorted(r.placements, key=lambda x: x.order)
        )
        sigs.add((r.stage_id, r.squad_signature(), p_sig))
    return sigs


def _priority_info_gain(
    *,
    simplex_prob: float | None,
    sim_res: BattleSimResult | None,
    mutation_kind: MutationKind,
    base_bonus: float = 0.0,
) -> tuple[float, MutationKind]:
    """Compute information gain score; flag high Simplex-vs-Sim disagreement."""
    p = 0.5 if simplex_prob is None else float(simplex_prob)
    boundary = max(0.05, 1.0 - 2.0 * abs(p - 0.5))  # peaks at 1.0 when p == 0.5

    disagreement = 0.0
    effective_kind: MutationKind = mutation_kind
    if sim_res is not None and simplex_prob is not None:
        sim_y = 1.0 if sim_res.cleared else 0.0
        disagreement = abs(p - sim_y)
        if disagreement >= 0.45 and mutation_kind in ("baseline", "frontier", "squad_ablation", "similar_swap", "skill_swap"):
            effective_kind = "sim_disagreement"

    score = 0.50 * boundary + 0.65 * disagreement + base_bonus
    return round(max(0.01, score), 4), effective_kind


def mutate_placements_for_stage(
    stage: StageProfile,
    base_hints: Sequence[TilePlacementHint],
    *,
    max_variants: int = 3,
    rng: random.Random | None = None,
) -> list[tuple[MutationKind, str, list[TilePlacementHint]]]:
    """Generate legal mutated tile/direction/order placement variants for a fixed squad.

    Returns tuples of `(mutation_kind, note_kr, mutated_hints)`. All returned placements
    are checked against `can_place_loadout_on_cell` and never overlap tiles.
    """
    op_hints = [h for h in base_hints if not h.is_token and not h.pre_deployed]
    if not op_hints:
        return []

    rnd = rng or random.Random(42)
    grid = stage.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    variants: list[tuple[MutationKind, str, list[TilePlacementHint]]] = []
    occupied_base = {(h.row, h.col) for h in base_hints}

    # 1. Direction rotation on one unit
    if op_hints and len(variants) < max_variants:
        target_idx = rnd.randrange(len(op_hints))
        target = op_hints[target_idx]
        alt_dir = (target.direction + 1) % 4
        rotated = create_manual_placement_hint(
            stage, target.loadout, target.row, target.col, alt_dir
        )
        new_list = list(base_hints)
        base_pos = new_list.index(target)
        new_list[base_pos] = rotated
        variants.append(
            (
                "direction_rotate",
                f"{target.loadout.operator.name} 방향 회전 ({target.direction}->{alt_dir})",
                new_list,
            )
        )

    # 2. Deploy order swap (if >= 2 deployable operators)
    if len(op_hints) >= 2 and len(variants) < max_variants:
        new_list = list(base_hints)
        i0 = new_list.index(op_hints[0])
        i1 = new_list.index(op_hints[1])
        new_list[i0], new_list[i1] = new_list[i1], new_list[i0]
        variants.append(
            (
                "order_swap",
                f"배치 순서 교체 ({op_hints[0].loadout.operator.name} <-> {op_hints[1].loadout.operator.name})",
                new_list,
            )
        )

    # 3. Relocate one operator to a nearby legal unoccupied tile
    if op_hints and len(variants) < max_variants:
        candidates = list(op_hints)
        rnd.shuffle(candidates)
        for target in candidates:
            legal_neighbors: list[tuple[int, int, int]] = []
            for r in range(rows):
                for c in range(cols):
                    if (r, c) in occupied_base:
                        continue
                    cell = grid[r][c]
                    if can_place_loadout_on_cell(target.loadout, cell):
                        dist = abs(r - target.row) + abs(c - target.col)
                        if 1 <= dist <= 4:
                            legal_neighbors.append((dist, r, c))
            if not legal_neighbors:
                continue
            legal_neighbors.sort(key=lambda item: item[0])
            _, nr, nc = legal_neighbors[0]
            relocated = create_manual_placement_hint(
                stage, target.loadout, nr, nc, target.direction
            )
            new_list = list(base_hints)
            new_list[new_list.index(target)] = relocated
            variants.append(
                (
                    "placement_relocate",
                    f"{target.loadout.operator.name} 타일 이동 ({target.row},{target.col})->({nr},{nc})",
                    new_list,
                )
            )
            break

    return variants[:max_variants]


class ExperimentMutator:
    """Synthesizes a prioritized queue of mutated `BattleActionPlan`s for autonomous self-play."""

    def __init__(
        self,
        loadout_engine: LoadoutSimilarityEngine,
        stage_repo: StageRepository,
        advisor: ActiveLearningController | None = None,
    ) -> None:
        self.loadout_engine = loadout_engine
        self.stage_repo = stage_repo
        self.advisor = advisor or ActiveLearningController(loadout_engine, stage_repo)
        self._loadouts_by_char: dict[str, list[OperatorLoadout]] = {}
        for lo in loadout_engine.bundle.loadouts:
            self._loadouts_by_char.setdefault(lo.operator.char_id, []).append(lo)

    def _evaluate_simplex_prob(
        self,
        stage: StageProfile,
        members: Sequence[RecommendedSquadMember],
        roster: UserRoster,
    ) -> float | None:
        if not members:
            return None
        try:
            import numpy as np

            ctx = build_stage_physics_context(stage)
            caps = np.stack(
                [
                    compute_loadout_stage_capabilities(
                        m.loadout,
                        stage,
                        spec=resolve_operator_spec(m.loadout.operator, roster),
                    )
                    for m in members
                ],
                axis=0,
            )
            eval_res = self.advisor.model_manager.evaluate_squad(
                ctx,
                caps,
                mc_samples=4,
            )
            return float(eval_res.clear_prob)
        except Exception:
            return None

    def _compile_candidate(
        self,
        stage: StageProfile,
        members: Sequence[RecommendedSquadMember],
        hints: Sequence[TilePlacementHint],
        *,
        roster: UserRoster,
        cfg: MutationConfig,
        mutation_kind: MutationKind,
        mutation_note: str,
        affects_squad_label: bool,
        level_json: dict | None,
        optimize_placements: bool,
        base_bonus: float = 0.0,
    ) -> BattleActionPlan:
        active_hints = list(hints)
        retreat_policies: dict[tuple[int, int], str] = {}
        skill_timings: dict[tuple[int, int], str] = {}
        sim_res: BattleSimResult | None = None

        if cfg.run_battle_sim and active_hints:
            if optimize_placements and cfg.optimize_squad_placements:
                opt = optimize_placements_with_simulator(
                    stage,
                    active_hints,
                    level_json=level_json,
                    stage_repo=self.stage_repo,
                    roster=roster,
                    max_evals=cfg.max_sim_evals,
                    placement_model=self.advisor.placement_model_manager,
                )
                active_hints = list(opt.placements)
                sim_res = opt.sim_result
                retreat_policies = dict(opt.retreat_policies)
                skill_timings = dict(opt.skill_timings)
            else:
                sim_res = simulate_stage_battle(
                    stage,
                    active_hints,
                    level_json=level_json,
                    stage_repo=self.stage_repo,
                    roster=roster,
                    challenge_mode=cfg.challenge_mode,
                )

        simplex_p = self._evaluate_simplex_prob(stage, members, roster)
        info_gain, eff_kind = _priority_info_gain(
            simplex_prob=simplex_p,
            sim_res=sim_res,
            mutation_kind=mutation_kind,
            base_bonus=base_bonus,
        )

        squad_members = [m.to_clear_member() for m in members]
        return compile_battle_action_plan(
            stage_id=stage.stage_id,
            stage_code=stage.code,
            squad=squad_members,
            placements=active_hints,
            sim_result=sim_res,
            retreat_policies=retreat_policies,
            skill_timings=skill_timings,
            practice_mode=cfg.practice_mode,
            challenge_mode=cfg.challenge_mode,
            mutation_kind=eff_kind,
            mutation_note=mutation_note,
            affects_squad_label=affects_squad_label,
            simplex_clear_prob=simplex_p,
            info_gain=info_gain,
        )

    def generate_stage_experiments(
        self,
        stage_query: str | StageProfile,
        *,
        roster: UserRoster | None = None,
        existing_records: Sequence[ClearRecord] = (),
        seen_signatures: set[str] | None = None,
        config: MutationConfig | None = None,
    ) -> list[BattleActionPlan]:
        """Generate a deduplicated, priority-sorted list of mutated plans for one stage."""
        cfg = config or MutationConfig()
        active_roster = roster or UserRoster()
        stage = (
            stage_query
            if isinstance(stage_query, StageProfile)
            else self.stage_repo.load_stage(stage_query)
        )
        level_json = self.stage_repo.load_level_json_for_stage(stage.stage_id)
        rnd = random.Random(cfg.random_seed)

        known_squads = _existing_squad_signatures(existing_records)
        known_full = _existing_full_signatures(existing_records)
        seen_sigs: set[str] = set(seen_signatures or ())
        plans: list[BattleActionPlan] = []

        def _try_add(plan: BattleActionPlan) -> bool:
            sig = plan.experiment_signature()
            if sig in seen_sigs:
                return False
            if plan.affects_squad_label and (stage.stage_id, plan.squad_signature()) in known_squads:
                return False
            if (stage.stage_id, plan.squad_signature(), plan.placement_signature()) in known_full:
                return False
            seen_sigs.add(sig)
            plans.append(plan)
            return True

        # 0. Seed squad from ActiveLearningController's min-spec frontier
        rec = self.advisor.find_min_spec_squad(
            stage,
            roster=active_roster,
            target_prob=0.58,
            mc_samples=6,
            fill_deploy_limit=False,
            verify_with_sim=False,
        )
        base_members = list(rec.members)
        if not base_members:
            return []
        base_hints = list(rec.placements) or recommend_tile_placements(
            stage,
            base_members,
            placement_model=self.advisor.placement_model_manager,
        )

        # 1. Frontier baseline plan
        if cfg.include_frontier:
            frontier_plan = self._compile_candidate(
                stage,
                base_members,
                base_hints,
                roster=active_roster,
                cfg=cfg,
                mutation_kind="frontier",
                mutation_note="최소 스펙 경계(Frontier) 기준선 검증",
                affects_squad_label=True,
                level_json=level_json,
                optimize_placements=True,
                base_bonus=0.15,
            )
            _try_add(frontier_plan)

        # 2. Squad Ablation (drop 1 operator to probe lower boundary)
        if cfg.include_ablation and len(base_members) >= 2:
            for drop_idx in range(min(2, len(base_members))):
                sub_members = [m for i, m in enumerate(base_members) if i != drop_idx]
                dropped_name = base_members[drop_idx].loadout.operator.name
                sub_hints = recommend_tile_placements(
                    stage,
                    sub_members,
                    placement_model=self.advisor.placement_model_manager,
                )
                abl_plan = self._compile_candidate(
                    stage,
                    sub_members,
                    sub_hints,
                    roster=active_roster,
                    cfg=cfg,
                    mutation_kind="squad_ablation",
                    mutation_note=f"1명 축소 경계 실험 ({dropped_name} 제외)",
                    affects_squad_label=True,
                    level_json=level_json,
                    optimize_placements=True,
                    base_bonus=0.10,
                )
                _try_add(abl_plan)

        # 3. Similar Operator Swap (replace one unit with an owned similar loadout)
        if cfg.include_similar_swap:
            squad_char_ids = {m.loadout.operator.char_id for m in base_members}
            swap_added = 0
            for idx, member in enumerate(base_members):
                if swap_added >= 2:
                    break
                try:
                    _, matches = self.loadout_engine.find_similar(
                        member.loadout.operator.char_id,
                        skill_slot=member.loadout.skill_slot,
                        top_k=12,
                        exclude_same_operator=True,
                        same_profession=True,
                    )
                except Exception:
                    continue
                chosen_lo: OperatorLoadout | None = None
                for match in matches:
                    cand_lo = match.loadout
                    cid = cand_lo.operator.char_id
                    if cid in squad_char_ids:
                        continue
                    if not active_roster.is_available(cid):
                        continue
                    phase, _ = active_roster.effective_phase_level(cand_lo.operator)
                    if cand_lo.skill_slot > 0 and cand_lo.skill_slot not in _unlocked_skill_slots(
                        cand_lo.operator.rarity, phase, [cand_lo.skill_slot]
                    ):
                        continue
                    chosen_lo = cand_lo
                    break
                if chosen_lo is None:
                    continue
                swapped = list(base_members)
                swapped[idx] = _member_from_loadout(
                    chosen_lo, active_roster, role_tag=member.role_tag
                )
                swapped_hints = recommend_tile_placements(
                    stage,
                    swapped,
                    placement_model=self.advisor.placement_model_manager,
                )
                swap_plan = self._compile_candidate(
                    stage,
                    swapped,
                    swapped_hints,
                    roster=active_roster,
                    cfg=cfg,
                    mutation_kind="similar_swap",
                    mutation_note=(
                        f"유사 오퍼 치환: {member.loadout.operator.name}#S{member.loadout.skill_slot}"
                        f" -> {chosen_lo.operator.name}#S{chosen_lo.skill_slot}"
                    ),
                    affects_squad_label=True,
                    level_json=level_json,
                    optimize_placements=True,
                    base_bonus=0.08,
                )
                if _try_add(swap_plan):
                    swap_added += 1

        # 4. Skill Slot Swap (same squad, switch one operator's skill slot)
        if cfg.include_skill_swap:
            for idx, member in enumerate(base_members):
                cid = member.loadout.operator.char_id
                all_lo = self._loadouts_by_char.get(cid, [])
                unlocked = set(
                    _unlocked_skill_slots(
                        member.loadout.operator.rarity,
                        member.phase,
                        [lo.skill_slot for lo in all_lo],
                    )
                )
                alt_los = [
                    lo
                    for lo in all_lo
                    if lo.skill_slot != member.loadout.skill_slot and lo.skill_slot in unlocked
                ]
                if not alt_los:
                    continue
                alt_lo = alt_los[0]
                swapped = list(base_members)
                swapped[idx] = _member_from_loadout(
                    alt_lo, active_roster, role_tag=member.role_tag
                )
                swapped_hints = recommend_tile_placements(
                    stage,
                    swapped,
                    placement_model=self.advisor.placement_model_manager,
                )
                skill_plan = self._compile_candidate(
                    stage,
                    swapped,
                    swapped_hints,
                    roster=active_roster,
                    cfg=cfg,
                    mutation_kind="skill_swap",
                    mutation_note=(
                        f"스킬 변형: {member.loadout.operator.name} "
                        f"S{member.loadout.skill_slot} -> S{alt_lo.skill_slot}"
                    ),
                    affects_squad_label=True,
                    level_json=level_json,
                    optimize_placements=True,
                    base_bonus=0.05,
                )
                if _try_add(skill_plan):
                    break

        # 5. Placement / Direction / Order Mutations (affects_squad_label=False!)
        if cfg.include_placement_mutations and base_hints:
            for mut_kind, note_kr, mut_hints in mutate_placements_for_stage(
                stage, base_hints, max_variants=3, rng=rnd
            ):
                pl_plan = self._compile_candidate(
                    stage,
                    base_members,
                    mut_hints,
                    roster=active_roster,
                    cfg=cfg,
                    mutation_kind=mut_kind,
                    mutation_note=note_kr,
                    affects_squad_label=False,
                    level_json=level_json,
                    optimize_placements=False,
                    base_bonus=0.04,
                )
                _try_add(pl_plan)

        plans.sort(key=lambda p: p.info_gain, reverse=True)
        limit = max(1, int(cfg.max_plans_per_stage))
        selected = plans[:limit]
        # Preserve diversity: when placement/timing mutations were requested and generated,
        # guarantee at least one non-squad-label variant in the stage budget.
        if (
            cfg.include_placement_mutations
            and limit >= 2
            and not any(not p.affects_squad_label for p in selected)
        ):
            best_placement = next((p for p in plans[limit:] if not p.affects_squad_label), None)
            if best_placement is not None:
                selected[-1] = best_placement
        return selected

    def generate_batch_queue(
        self,
        stage_queries: Sequence[str | StageProfile],
        *,
        roster: UserRoster | None = None,
        existing_records: Sequence[ClearRecord] = (),
        config: MutationConfig | None = None,
    ) -> list[BattleActionPlan]:
        """Generate a unified, globally sorted experiment queue across multiple stages."""
        seen: set[str] = set()
        all_plans: list[BattleActionPlan] = []
        for sq in stage_queries:
            stage_plans = self.generate_stage_experiments(
                sq,
                roster=roster,
                existing_records=existing_records,
                seen_signatures=seen,
                config=config,
            )
            for p in stage_plans:
                seen.add(p.experiment_signature())
                all_plans.append(p)
        all_plans.sort(key=lambda p: p.info_gain, reverse=True)
        return all_plans


def save_experiment_queue(plans: Sequence[BattleActionPlan], path: Path) -> Path:
    """Persist an experiment queue as newline-delimited JSON (JSONL)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for plan in plans:
            fh.write(plan.model_dump_json() + "\n")
    return path


def load_experiment_queue(path: Path) -> list[BattleActionPlan]:
    """Load `BattleActionPlan` items from a JSONL or JSON array file."""
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("["):
        items = json.loads(raw)
        return [BattleActionPlan.model_validate(item) for item in items]
    plans: list[BattleActionPlan] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        plans.append(BattleActionPlan.model_validate_json(line))
    return plans
