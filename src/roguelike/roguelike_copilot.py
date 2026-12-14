"""Integrated Strategies (통합전략) Phase 2: Relic-Aware Recruitment & Promotion Draft Copilot.

Evaluates every affordable Recruit (E1 or direct-E2) and Promotion (E1 -> E2,
unlocking E2 stats + S3) candidate for a given recruitment ticket & Hope budget
against one or more target IS stages (e.g. current floor + ending boss) at any
Ascension grade, incorporating owned collectibles & starting squad buffs via
`SquadSimplexTransformer`.

Pure Python + PyTorch + NumPy (headless-safe, zero PyQt5 dependency).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.operators.loadout import LoadoutSimilarityEngine, OperatorLoadout
from src.core.models import OperatorStats
from src.roguelike.roguelike import (
    RoguelikeRelicAggregate,
    aggregate_relic_buffs,
    apply_relic_debuffs_to_profile,
)
from src.core.roster import EffectiveOperatorSpec, UserRoster, resolve_operator_spec
from src.ml.squad_transformer import (
    CAP_DIM,
    GATE_NAMES,
    SimplexModelManager,
    StagePhysicsContext,
    build_stage_physics_context,
    compute_loadout_stage_capabilities,
)
from src.sim.stage import StageProfile, StageRepository

PROFESSION_KR_LABELS: dict[str, str] = {
    "ALL": "전체 직군",
    "PIONEER": "뱅가드",
    "WARRIOR": "가드",
    "TANK": "디펜더",
    "SNIPER": "스나이퍼",
    "CASTER": "캐스터",
    "MEDIC": "메딕",
    "SUPPORT": "서포터",
    "SPECIAL": "스페셜리스트",
}


@dataclass(frozen=True)
class DraftSquadMember:
    """One operator currently held in an active Integrated Strategies run."""

    char_id: str
    skill_slot: int = 2
    phase: int = 1  # 0/1/2 (4~6★ start at E1 in IS unless promoted or direct-E2 squad)
    level: int = 0  # 0 = max level of `phase`


@dataclass(frozen=True)
class DraftPickCandidate:
    """One ranked Recruit or E2-Promotion recommendation for the current ticket & Hope."""

    action: str  # "RECRUIT" | "PROMOTE"
    char_id: str
    name: str
    rarity: int
    profession: str
    skill_slot: int
    skill_label: str
    target_phase: int
    target_level: int
    hope_cost: int
    new_clear_prob: float
    delta_clear_prob: float
    value_per_hope: float
    bottleneck_gain: float
    top_gate_gains: tuple[tuple[str, float], ...]
    reason: str


@dataclass(frozen=True)
class DraftRecommendationResult:
    """Complete output from `RoguelikeDraftCopilot.recommend_draft_picks`."""

    topic_id: str
    topic_name: str
    grade: int
    target_stage_codes: tuple[str, ...]
    ticket_label: str
    available_hope: int
    baseline_clear_prob: float
    baseline_bottleneck_gate: str
    relics: RoguelikeRelicAggregate
    picks: tuple[DraftPickCandidate, ...]


def _spec_for_is_phase(
    op: OperatorStats,
    target_phase: int,
    target_level: int = 0,
    roster: UserRoster | None = None,
) -> EffectiveOperatorSpec:
    """Build exact stat-scaling `EffectiveOperatorSpec` for an operator at IS `target_phase`."""
    base = resolve_operator_spec(op, roster)
    eff_phase = max(0, min(op.max_phase, int(target_phase)))
    if roster is not None and roster.restrict_to_owned:
        eff_phase = min(eff_phase, base.phase)

    try:
        phase_cap = op.get_phase_spec(eff_phase).max_level
    except ValueError:
        phase_cap = op.max_level
    eff_level = phase_cap if target_level <= 0 else max(1, min(phase_cap, int(target_level)))
    if roster is not None and roster.restrict_to_owned and eff_phase == base.phase:
        eff_level = min(eff_level, base.level)

    atk_s = hp_s = def_s = 1.0
    if op.phases and (eff_phase != op.max_phase or eff_level != op.max_level):
        try:
            cur = op.stats_at(eff_phase, eff_level, base.favor_percent)
            top = op.stats_at(op.max_phase, op.max_level, 100)
            atk_s = max(0.20, min(1.0, cur["atk"] / max(1.0, top["atk"])))
            hp_s = max(0.20, min(1.0, cur["max_hp"] / max(1.0, top["max_hp"])))
            def_s = max(0.20, min(1.0, cur["defense"] / max(1.0, top["defense"])))
        except Exception:
            pass

    return EffectiveOperatorSpec(
        available=base.available,
        phase=eff_phase,
        level=eff_level,
        atk_scale=atk_s,
        hp_scale=hp_s,
        def_scale=def_s,
        spec_cost=base.spec_cost,
        accessibility_cost=base.accessibility_cost,
        favor_percent=base.favor_percent,
    )


def apply_relics_to_member_caps(
    cap_vec: np.ndarray,
    op: OperatorStats,
    relics: RoguelikeRelicAggregate,
) -> np.ndarray:
    """Scale an operator's 12-axis capability vector by aggregated IS collectible & squad buffs."""
    out = np.array(cap_vec, dtype=np.float32, copy=True)
    m = relics.ally_multipliers_for(op.profession)
    atk_m = m["atk_mult"]
    hp_m = m["hp_mult"]
    def_m = m["def_mult"]
    aspd_m = m["aspd_mult"]
    sp_boost = 1.0 + max(-0.25, min(0.80, m["sp_regen_add"] * 0.45 + m["init_sp_add"] * 0.015))
    # Physical / magic enemy damage-taken relic amp (averaged softly by operator damage type)
    dmg_amp = (
        relics.enemy_magic_dmg_taken_mult
        if op.basic_damage_type == "ARTS"
        else relics.enemy_phy_dmg_taken_mult
    )
    dps_m = atk_m * aspd_m * dmg_amp

    out[0] *= dps_m                                                  # single_dps
    out[1] *= dps_m                                                  # multi_dps
    out[2] *= dps_m * sp_boost                                       # burst_dps
    out[3] *= atk_m * (0.55 + 0.45 * aspd_m) * dmg_amp               # armor_pierce
    out[4] *= dps_m                                                  # anti_air
    out[6] *= hp_m * (0.60 + 0.40 * def_m) * (1.0 + m["res_add"] / 140.0)  # tank_peak
    if out[7] > 1e-4:
        out[7] = out[7] * atk_m * aspd_m + max(0.0, m["hp_regen_add"]) * 0.015
    out[8] *= max(0.65, 1.0 - m["cost_add"] * 0.03) * (0.7 + 0.3 * sp_boost)  # dp_tempo
    out[9] *= (0.70 + 0.30 * aspd_m) * sp_boost                      # cc_utility
    out[11] *= max(0.70, 1.0 - relics.respawn_add * 0.008)           # deploy_flex
    return np.maximum(0.0, out)


def _max_allowed_skill_slot(op: OperatorStats, phase: int) -> int:
    """In Arknights, S1 unlocks at E0, S2 at E1, S3 at E2."""
    n_skills = len(op.skills or ())
    if n_skills == 0:
        return 0
    return min(n_skills, max(1, int(phase) + 1))


class RoguelikeDraftCopilot:
    """Hope-aware recruitment & E2-promotion recommender powered by `SquadSimplexTransformer`."""

    def __init__(
        self,
        loadout_engine: LoadoutSimilarityEngine,
        stage_repo: StageRepository,
        model_manager: SimplexModelManager | None = None,
    ):
        self.loadout_engine = loadout_engine
        self.stage_repo = stage_repo
        self.model_manager = model_manager if model_manager is not None else SimplexModelManager()

        self._loadouts_by_char: dict[str, list[OperatorLoadout]] = {}
        self._op_by_char: dict[str, OperatorStats] = {}
        for lo in loadout_engine.bundle.loadouts:
            cid = lo.operator.char_id
            self._loadouts_by_char.setdefault(cid, []).append(lo)
            self._op_by_char[cid] = lo.operator
        for cid in self._loadouts_by_char:
            self._loadouts_by_char[cid].sort(key=lambda x: x.skill_slot)

    def _best_loadout_for_phase(
        self,
        char_id: str,
        phase: int,
        stage: StageProfile,
        spec: EffectiveOperatorSpec,
        relics: RoguelikeRelicAggregate,
        ctx: StagePhysicsContext,
        preferred_slot: int | None = None,
    ) -> tuple[OperatorLoadout, np.ndarray] | None:
        los = self._loadouts_by_char.get(char_id)
        if not los:
            return None
        op = los[0].operator
        max_slot = _max_allowed_skill_slot(op, phase)
        legal = [lo for lo in los if lo.skill_slot <= max_slot] or [los[0]]

        if preferred_slot is not None:
            for lo in legal:
                if lo.skill_slot == preferred_slot:
                    cap = compute_loadout_stage_capabilities(lo, stage, spec=spec)
                    return (lo, apply_relics_to_member_caps(cap, op, relics))

        # Pick the legal skill whose relic-scaled capability vector aligns strongest with stage gate demands
        gate_vec = (ctx.gate_demand[:, None] * ctx.gate_w_phys).sum(axis=0)
        best_lo = legal[-1]
        best_cap = np.zeros(CAP_DIM, dtype=np.float32)
        best_sc = -1.0
        for lo in legal:
            cap = apply_relics_to_member_caps(
                compute_loadout_stage_capabilities(lo, stage, spec=spec), op, relics
            )
            sc = float(np.dot(cap, gate_vec))
            if sc > best_sc:
                best_sc = sc
                best_lo = lo
                best_cap = cap
        return (best_lo, best_cap)

    def recommend_draft_picks(
        self,
        *,
        topic_id: str,
        target_stage_ids: Sequence[str],
        ticket_professions: Sequence[str] = ("ALL",),
        current_squad: Sequence[DraftSquadMember] = (),
        hope: int = 6,
        grade: int = 0,
        relic_ids: Sequence[str] = (),
        ingots: int = 0,
        roster: UserRoster | None = None,
        top_k: int = 10,
    ) -> DraftRecommendationResult:
        """Rank affordable Recruit & E2-Promotion picks for the current ticket, Hope, relics, and target stages."""
        rl_tbl = self.stage_repo.get_roguelike_table()
        if rl_tbl is None:
            raise RuntimeError("roguelike_topic_table.json is not available.")

        topic = rl_tbl.get_topic(topic_id)
        topic_name = f"{topic.short_code} · {topic.name}" if topic is not None else topic_id
        relics = aggregate_relic_buffs(rl_tbl, topic_id, list(relic_ids), ingots=ingots, grade=grade)

        # Load and scale target stages (Ascension + Emergency + Relic enemy debuffs)
        stage_pairs: list[tuple[StageProfile, StagePhysicsContext]] = []
        for q in target_stage_ids:
            st = self.stage_repo.load_stage(q, roguelike_grade=grade)
            st = apply_relic_debuffs_to_profile(st, relics)
            ctx = build_stage_physics_context(st)
            stage_pairs.append((st, ctx))
        if not stage_pairs:
            raise ValueError("At least one target_stage_id is required.")

        # Normalize ticket profession filter
        raw_profs = [p.strip().upper() for p in ticket_professions if p.strip()]
        allow_all = (not raw_profs) or ("ALL" in raw_profs)
        prof_set = set(raw_profs)
        ticket_lbl = (
            "전체 모집권"
            if allow_all
            else " · ".join(PROFESSION_KR_LABELS.get(p, p) for p in raw_profs) + " 모집권"
        )

        # Build baseline per-stage member capability arrays for `current_squad`
        cur_by_cid: dict[str, DraftSquadMember] = {m.char_id: m for m in current_squad}
        base_caps_per_stage: list[list[np.ndarray]] = [[] for _ in stage_pairs]
        base_cid_order: list[str] = []
        for m in current_squad:
            op = self._op_by_char.get(m.char_id)
            if op is None:
                continue
            spec = _spec_for_is_phase(op, m.phase, m.level, roster=roster)
            base_cid_order.append(m.char_id)
            for s_idx, (st, ctx) in enumerate(stage_pairs):
                res = self._best_loadout_for_phase(
                    m.char_id, spec.phase, st, spec, relics, ctx, preferred_slot=m.skill_slot or None
                )
                cap = res[1] if res is not None else np.zeros(CAP_DIM, dtype=np.float32)
                base_caps_per_stage[s_idx].append(cap)

        def _eval_across_stages(caps_lists: list[list[np.ndarray]]) -> tuple[float, float, np.ndarray, str]:
            probs: list[float] = []
            bot_margins: list[float] = []
            gate_ratios_sum = np.zeros(len(GATE_NAMES), dtype=np.float32)
            worst_gate = GATE_NAMES[0]
            worst_margin = 1e9
            for s_idx, (_st, ctx) in enumerate(stage_pairs):
                arr = (
                    np.stack(caps_lists[s_idx], axis=0)
                    if caps_lists[s_idx]
                    else np.zeros((1, CAP_DIM), dtype=np.float32)
                )
                ev = self.model_manager.evaluate_squad(ctx, arr, mc_samples=1)
                probs.append(ev.clear_prob)
                bot_margins.append(ev.bottleneck_margin)
                for g in ev.gates:
                    gate_ratios_sum[g.gate_idx] += float(g.ratio)
                if ev.bottleneck_margin < worst_margin:
                    worst_margin = ev.bottleneck_margin
                    worst_gate = ev.bottleneck_gate_name
            n_st = float(len(stage_pairs))
            return (
                float(np.mean(probs)),
                float(np.mean(bot_margins)),
                gate_ratios_sum / n_st,
                worst_gate,
            )

        base_prob, base_bot_margin, base_gate_ratios, base_bot_gate = _eval_across_stages(
            base_caps_per_stage
        )

        # Evaluate candidate actions (PROMOTE existing E1 squad members + RECRUIT new operators)
        avail_hope = max(0, int(hope))
        candidates: list[DraftPickCandidate] = []

        # 1) PROMOTE candidates (E0/E1 -> E2, unlocking E2 stats & S3)
        for idx_in_sq, cid in enumerate(base_cid_order):
            op = self._op_by_char[cid]
            if not allow_all and op.profession not in prof_set:
                continue
            cur_m = cur_by_cid[cid]
            if cur_m.phase >= 2 or op.max_phase < 2:
                continue
            if roster is not None and roster.restrict_to_owned:
                r_spec = resolve_operator_spec(op, roster)
                if not r_spec.available or r_spec.phase < 2:
                    continue
            h_cost = relics.effective_promote_hope(op.rarity, op.profession)
            if h_cost > avail_hope:
                continue

            spec_e2 = _spec_for_is_phase(op, 2, 0, roster=roster)
            trial_caps: list[list[np.ndarray]] = []
            chosen_lo: OperatorLoadout | None = None
            for s_idx, (st, ctx) in enumerate(stage_pairs):
                res = self._best_loadout_for_phase(cid, spec_e2.phase, st, spec_e2, relics, ctx)
                if res is None:
                    break
                if chosen_lo is None:
                    chosen_lo = res[0]
                row_copy = list(base_caps_per_stage[s_idx])
                row_copy[idx_in_sq] = res[1]
                trial_caps.append(row_copy)
            if chosen_lo is None or len(trial_caps) != len(stage_pairs):
                continue

            new_prob, new_bot_margin, new_gates, _ = _eval_across_stages(trial_caps)
            d_prob = new_prob - base_prob
            b_gain = new_bot_margin - base_bot_margin
            gate_deltas = [
                (GATE_NAMES[gi], round(float(new_gates[gi] - base_gate_ratios[gi]), 3))
                for gi in range(len(GATE_NAMES))
                if (new_gates[gi] - base_gate_ratios[gi]) > 0.015
            ]
            gate_deltas.sort(key=lambda x: x[1], reverse=True)
            vph = d_prob / max(0.5, float(h_cost))
            g_txt = " · ".join(f"[{gn}] +{gv*100:.0f}%" for gn, gv in gate_deltas[:2]) or "전반 화력/생존 보강"
            reason = f"2정예 승급({chosen_lo.skill_short_label}) · {g_txt} · 희망 {h_cost}"
            candidates.append(
                DraftPickCandidate(
                    action="PROMOTE",
                    char_id=cid,
                    name=op.name,
                    rarity=op.rarity,
                    profession=op.profession,
                    skill_slot=chosen_lo.skill_slot,
                    skill_label=chosen_lo.skill_short_label,
                    target_phase=spec_e2.phase,
                    target_level=spec_e2.level,
                    hope_cost=h_cost,
                    new_clear_prob=round(new_prob, 4),
                    delta_clear_prob=round(d_prob, 4),
                    value_per_hope=round(vph, 4),
                    bottleneck_gain=round(b_gain, 4),
                    top_gate_gains=tuple(gate_deltas[:3]),
                    reason=reason,
                )
            )

        # 2) RECRUIT candidates (new operator matching ticket_professions & Hope budget)
        #    Pre-filter to top ~45 highest-alignment operators per ticket for snappy <150ms response
        primary_st, primary_ctx = stage_pairs[0]
        pre_gate_vec = (primary_ctx.gate_demand[:, None] * primary_ctx.gate_w_phys).sum(axis=0)
        recruit_pool: list[tuple[float, str, int, EffectiveOperatorSpec, OperatorLoadout, np.ndarray]] = []
        for cid, op in self._op_by_char.items():
            if cid in cur_by_cid:
                continue
            if not allow_all and op.profession not in prof_set:
                continue
            if roster is not None and roster.restrict_to_owned and not roster.is_available(cid):
                continue
            h_cost = relics.effective_recruit_hope(op.rarity, op.profession)
            if h_cost > avail_hope:
                continue

            # Newly recruited 4~6★ start at E1 unless a direct-E2 squad buff applies
            start_phase = (
                min(op.max_phase, 2)
                if relics.grants_direct_e2(op.rarity, op.profession)
                else min(op.max_phase, 1)
            )
            spec = _spec_for_is_phase(op, start_phase, 0, roster=roster)
            res0 = self._best_loadout_for_phase(cid, spec.phase, primary_st, spec, relics, primary_ctx)
            if res0 is None:
                continue
            lo0, cap0 = res0
            pre_score = float(np.dot(cap0, pre_gate_vec)) / max(1.0, 0.7 + 0.18 * h_cost)
            recruit_pool.append((pre_score, cid, h_cost, spec, lo0, cap0))

        recruit_pool.sort(key=lambda x: x[0], reverse=True)
        # Keep top 45 overall plus ensure 0-hope 3★ budget picks are always represented
        shortlist = recruit_pool[:40]
        seen_sl = {x[1] for x in shortlist}
        for item in recruit_pool[40:]:
            if item[2] == 0 and item[1] not in seen_sl:
                shortlist.append(item)
                seen_sl.add(item[1])
                if len(shortlist) >= 52:
                    break

        for _pre, cid, h_cost, spec, lo0, cap0 in shortlist:
            op = self._op_by_char[cid]
            trial_caps = []
            for s_idx, (st, ctx) in enumerate(stage_pairs):
                if s_idx == 0:
                    c_vec = cap0
                else:
                    r_s = self._best_loadout_for_phase(
                        cid, spec.phase, st, spec, relics, ctx, preferred_slot=lo0.skill_slot
                    )
                    c_vec = r_s[1] if r_s is not None else cap0
                trial_caps.append([*base_caps_per_stage[s_idx], c_vec])

            new_prob, new_bot_margin, new_gates, _ = _eval_across_stages(trial_caps)
            d_prob = new_prob - base_prob
            b_gain = new_bot_margin - base_bot_margin
            gate_deltas = [
                (GATE_NAMES[gi], round(float(new_gates[gi] - base_gate_ratios[gi]), 3))
                for gi in range(len(GATE_NAMES))
                if (new_gates[gi] - base_gate_ratios[gi]) > 0.015
            ]
            gate_deltas.sort(key=lambda x: x[1], reverse=True)
            vph = d_prob / max(0.5, float(h_cost))
            g_txt = " · ".join(f"[{gn}] +{gv*100:.0f}%" for gn, gv in gate_deltas[:2]) or "분대 공백 보완"
            direct_tag = "즉시 2정예 " if spec.phase >= 2 else f"E{spec.phase} "
            reason = f"{direct_tag}모집({lo0.skill_short_label}) · {g_txt} · 희망 {h_cost}"
            candidates.append(
                DraftPickCandidate(
                    action="RECRUIT",
                    char_id=cid,
                    name=op.name,
                    rarity=op.rarity,
                    profession=op.profession,
                    skill_slot=lo0.skill_slot,
                    skill_label=lo0.skill_short_label,
                    target_phase=spec.phase,
                    target_level=spec.level,
                    hope_cost=h_cost,
                    new_clear_prob=round(new_prob, 4),
                    delta_clear_prob=round(d_prob, 4),
                    value_per_hope=round(vph, 4),
                    bottleneck_gain=round(b_gain, 4),
                    top_gate_gains=tuple(gate_deltas[:3]),
                    reason=reason,
                )
            )

        # Rank by clear probability gain + bottleneck relief + Hope-efficiency tie-break.
        # In Integrated Strategies, E2 PROMOTE upgrades an operator in-place (0 extra squad/deploy
        # slots while unlocking E2 talent & S3), so positive-gain promotions receive a deploy-slot
        # efficiency multiplier relative to adding a new E1 body.
        slot_mult = 1.0 + min(0.60, 1.5 / max(2, len(base_cid_order)))

        def _rank_key(c: DraftPickCandidate) -> tuple[float, float, int]:
            base_score = (
                c.delta_clear_prob
                + 0.25 * c.bottleneck_gain
                + 0.08 * min(0.30, c.value_per_hope)
            )
            if c.action == "PROMOTE" and base_score > 0.0:
                base_score *= slot_mult
            return (base_score, c.new_clear_prob, -c.hope_cost)

        candidates.sort(key=_rank_key, reverse=True)

        return DraftRecommendationResult(
            topic_id=topic_id,
            topic_name=topic_name,
            grade=max(0, int(grade)),
            target_stage_codes=tuple(st.code for st, _ in stage_pairs),
            ticket_label=ticket_lbl,
            available_hope=avail_hope,
            baseline_clear_prob=round(base_prob, 4),
            baseline_bottleneck_gate=base_bot_gate,
            relics=relics,
            picks=tuple(candidates[: max(1, int(top_k))]),
        )
