"""Reproduce / continue training for the v2 physics-anchored placement transformer.

Example (warm start from the branch checkpoint, train on committed dataset except test stages):

    git show origin/feat/upstream-decision-upgrade:records/placement_transformer.pt \
        > /tmp/placement_init.pt
    python tools/train_placement_v2.py \
        --init-checkpoint /tmp/placement_init.pt \
        --output records/placement_transformer.pt \
        --freeze-v2-hidden --epochs 8 --lr 5e-4 --batch-size 32

The committed `records/placement_dataset.jsonl` includes the 209 original mixed
examples plus 52 unique simulator self-play layouts generated in two rounds.
By default both `--test-stages` and `--val-stages` are excluded from training;
pass `--include-val-in-train` to refit after validation selection.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.config import ARTIFACTS_DIR
from src.ml.placement_transformer import (
    BOARD_STATE_DIM,
    PlacementExample,
    PlacementModelManager,
    enumerate_operator_candidates,
    extract_operator_feature_vector,
    extract_stage_map_context,
    get_loadout_range_offsets,
    load_placement_examples,
    placement_member_priority,
    project_range_to_grid,
    update_board_state_inplace,
)
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository


@dataclass
class PreparedStep:
    op_idx: int
    board_state: np.ndarray
    cand_tile_indices: np.ndarray
    cand_dirs: np.ndarray
    cand_action_feats: np.ndarray
    cand_physics_priors: np.ndarray
    motif_bonus: np.ndarray
    target_cand_idx: int


@dataclass
class PreparedExample:
    stage_id: str
    map_ctx: object
    op_feats: np.ndarray
    steps: list[PreparedStep]
    final_board_state: np.ndarray
    placed_tile_indices: np.ndarray
    placed_dirs: np.ndarray
    placed_op_indices: np.ndarray
    is_3star: bool
    stars: int
    total_score: float


def prepare_examples(
    examples: Sequence[PlacementExample],
    engine: LoadoutSimilarityEngine,
    repo: StageRepository,
) -> list[PreparedExample]:
    loadout_by_id = {lo.loadout_id: lo for lo in engine.bundle.loadouts}
    stage_cache: dict[str, object] = {}
    prepared: list[PreparedExample] = []
    pat_tbl = None
    pat_cb = None
    motif_cache: dict[str, object] = {}
    try:
        from src.ml.pattern_placement_prior import (
            get_default_pattern_placement_prior,
            index_stage_motif_slots,
        )
        from src.sim.map_patterns import MapPatternCodebook

        pat_tbl = get_default_pattern_placement_prior()
        if pat_tbl is not None and pat_tbl.is_populated:
            pat_cb = MapPatternCodebook.load()
        else:
            pat_tbl = None
    except Exception:
        pat_tbl = None

    for ex in examples:
        st = stage_cache.get(ex.stage_id)
        if st is None:
            st = repo.load_stage(ex.stage_id)
            stage_cache[ex.stage_id] = st
        mctx = stage_cache.get(st.stage_id + "::mctx")
        if mctx is None:
            mctx = extract_stage_map_context(st)
            stage_cache[st.stage_id + "::mctx"] = mctx

        resolved = []
        for u in ex.units:
            lo = loadout_by_id.get(f"{u.char_id}#S{u.skill_slot}")
            if lo is None:
                lo = next((v for v in engine.bundle.loadouts if v.operator.char_id == u.char_id), None)
            if lo is not None:
                resolved.append((u, lo))
        if not resolved:
            continue
        resolved.sort(
            key=lambda pair: (0 if pair[0].pre_deployed else 1, placement_member_priority(pair[0].role_tag))
        )
        op_feats = np.stack(
            [extract_operator_feature_vector(lo, u.role_tag, phase=u.phase) for u, lo in resolved],
            axis=0,
        )
        used_tiles: set[tuple[int, int]] = set()
        melee_placed: set[tuple[int, int]] = set()
        ranged_placed: set[tuple[int, int]] = set()
        melee_engage: set[tuple[int, int]] = set()
        all_placed: set[tuple[int, int]] = set()
        board_state = np.zeros((len(mctx.tactical_tiles), BOARD_STATE_DIM), dtype=np.float32)
        steps: list[PreparedStep] = []
        placed_tidx: list[int] = []
        placed_dirs: list[int] = []
        placed_oidx: list[int] = []

        for k_idx, (u, lo) in enumerate(resolved):
            is_ranged = lo.features.get("is_ranged", 0.0) >= 0.5
            is_heal = u.role_tag == "힐러"
            matched = None
            if not u.pre_deployed:
                cands, _, _ = enumerate_operator_candidates(
                    mctx,
                    lo,
                    u.role_tag,
                    u.phase,
                    used_tiles=used_tiles,
                    melee_placed=melee_placed,
                    ranged_placed=ranged_placed,
                    melee_engage_tiles=melee_engage,
                    all_placed=all_placed,
                )
                target_idx = -1
                for ci, c in enumerate(cands):
                    if c.row == u.row and c.col == u.col and c.direction == (u.direction % 4):
                        target_idx = ci
                        matched = c
                        break
                if target_idx >= 0 and len(cands) >= 2:
                    motif_bonus = np.zeros(len(cands), dtype=np.float32)
                    if pat_tbl is not None and pat_cb is not None:
                        try:
                            smi = motif_cache.get(st.stage_id)
                            if smi is None:
                                smi = index_stage_motif_slots(pat_cb, st)
                                motif_cache[st.stage_id] = smi
                            motif_bonus = pat_tbl.score_candidates_for_placement(lo, smi, cands).astype(
                                np.float32
                            )
                        except Exception:
                            pass
                    steps.append(
                        PreparedStep(
                            op_idx=k_idx,
                            board_state=board_state.copy(),
                            cand_tile_indices=np.asarray([c.tile_idx for c in cands], dtype=np.int64),
                            cand_dirs=np.asarray([c.direction for c in cands], dtype=np.int64),
                            cand_action_feats=np.stack([c.action_feats for c in cands], axis=0),
                            cand_physics_priors=np.asarray([c.physics_score for c in cands], dtype=np.float32),
                            motif_bonus=motif_bonus,
                            target_cand_idx=target_idx,
                        )
                    )
            if matched is not None:
                base_cells = matched.base_cells
            elif u.pre_deployed:
                base_offs, _, _, _ = get_loadout_range_offsets(lo, phase=u.phase)
                base_cells = tuple(
                    project_range_to_grid(u.row, u.col, u.direction, base_offs, mctx.rows, mctx.cols)
                )
            else:
                base_cells = ()
            t_idx = mctx.tile_to_idx.get((u.row, u.col))
            if t_idx is None:
                continue
            used_tiles.add((u.row, u.col))
            all_placed.add((u.row, u.col))
            if not is_ranged:
                melee_placed.add((u.row, u.col))
                up = mctx.upstream_of_tile.get((u.row, u.col))
                melee_engage.update(up if up else {(u.row, u.col)})
            else:
                ranged_placed.add((u.row, u.col))
            update_board_state_inplace(
                board_state,
                mctx,
                tile_idx=t_idx,
                row=u.row,
                col=u.col,
                is_ranged=is_ranged,
                is_heal=is_heal,
                base_cells=base_cells,
            )
            placed_tidx.append(t_idx)
            placed_dirs.append(u.direction % 4)
            placed_oidx.append(k_idx)
        if not placed_tidx:
            continue
        prepared.append(
            PreparedExample(
                stage_id=st.stage_id,
                map_ctx=mctx,
                op_feats=op_feats,
                steps=steps,
                final_board_state=board_state.copy(),
                placed_tile_indices=np.asarray(placed_tidx, dtype=np.int64),
                placed_dirs=np.asarray(placed_dirs, dtype=np.int64),
                placed_op_indices=np.asarray(placed_oidx, dtype=np.int64),
                is_3star=bool(ex.cleared and ex.stars >= 3),
                stars=int(ex.stars),
                total_score=float(ex.total_score),
            )
        )
    return prepared


def _auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true.sum()
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y_true == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def evaluate_prepared(
    manager: PlacementModelManager,
    prepared: Sequence[PreparedExample],
    motif_weight: float = 2.2,
) -> dict[str, float | int]:
    model = manager.model
    model.eval()
    device = manager.device
    correct = 0
    correct_m = 0
    total_steps = 0
    ce_sum = 0.0
    ce_m_sum = 0.0
    labels: list[float] = []
    clear_probs: list[float] = []
    pred_scores: list[float] = []
    true_scores: list[float] = []
    rank_rows: list[tuple[str, int, float, float]] = []
    map_cache: dict[str, tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]] = {}
    with torch.no_grad():
        for pex in prepared:
            mctx = pex.map_ctx
            sid = pex.stage_id
            if sid not in map_cache:
                tf = torch.from_numpy(mctx.tile_features[None, :, :]).to(device)
                tcn = torch.from_numpy(mctx.tile_coords_norm[None, :, :]).to(device)
                tc = torch.from_numpy(mctx.tile_coords[None, :, :]).to(device)
                hb, aux_raw = model.encode_map_with_aux(tf, tcn, tc)
                aux = {
                    k: (v.squeeze(0) if v.dim() >= 2 and v.shape[0] == 1 else v)
                    for k, v in aux_raw.items()
                }
                tc_long = torch.from_numpy(mctx.tile_coords).to(device=device, dtype=torch.long)
                map_cache[sid] = (hb.squeeze(0), aux, tc_long)
            h_tile_base, map_aux, coords_t = map_cache[sid]
            h_squad_base = model.encode_squad(
                torch.from_numpy(pex.op_feats[None, :, :]).to(device)
            ).squeeze(0)
            h_tile, h_squad = model.fuse_squad_map(h_tile_base, h_squad_base)
            grid_global = map_aux.get("grid_global")
            if pex.is_3star:
                for stp in pex.steps:
                    logits, _ = model.score_step_candidates(
                        h_tile,
                        h_squad[stp.op_idx],
                        torch.from_numpy(stp.board_state).to(device),
                        torch.from_numpy(stp.cand_tile_indices).to(device),
                        torch.from_numpy(stp.cand_dirs).to(device),
                        torch.from_numpy(stp.cand_action_feats).to(device),
                        torch.from_numpy(stp.cand_physics_priors).to(device),
                        tile_coords=coords_t,
                        h_squad_all=h_squad,
                        op_idx=stp.op_idx,
                        grid_global=grid_global,
                    )
                    tgt = torch.tensor(stp.target_cand_idx, dtype=torch.long, device=device)
                    logits_m = logits + motif_weight * torch.from_numpy(stp.motif_bonus).to(device)
                    ce_sum += float(
                        torch.nn.functional.cross_entropy(logits.unsqueeze(0), tgt.unsqueeze(0)).item()
                    )
                    ce_m_sum += float(
                        torch.nn.functional.cross_entropy(logits_m.unsqueeze(0), tgt.unsqueeze(0)).item()
                    )
                    if int(torch.argmax(logits).item()) == stp.target_cand_idx:
                        correct += 1
                    if int(torch.argmax(logits_m).item()) == stp.target_cand_idx:
                        correct_m += 1
                    total_steps += 1
            clear_logit, norm_sc = model.predict_layout_value(
                h_tile,
                h_squad,
                torch.from_numpy(pex.final_board_state).to(device),
                torch.from_numpy(pex.placed_tile_indices).to(device),
                torch.from_numpy(pex.placed_dirs).to(device),
                torch.from_numpy(pex.placed_op_indices).to(device),
                tile_coords=coords_t,
                grid_global=grid_global,
            )
            c_prob = float(torch.sigmoid(clear_logit).item())
            pred_sc = float(norm_sc.item()) * 130.0
            labels.append(1.0 if pex.is_3star else 0.0)
            clear_probs.append(c_prob)
            pred_scores.append(pred_sc)
            true_scores.append(pex.total_score)
            rank_rows.append((sid, pex.stars, pex.total_score, 1.2 * c_prob + 0.03 * pred_sc))

    labels_arr = np.asarray(labels)
    clear_arr = np.asarray(clear_probs)
    pred_arr = np.asarray(pred_scores)
    true_arr = np.asarray(true_scores)
    pearson = (
        float(np.corrcoef(pred_arr, true_arr)[0, 1])
        if len(pred_arr) > 1 and pred_arr.std() > 0 and true_arr.std() > 0
        else float("nan")
    )
    pair_ok = 0
    pair_total = 0
    for i in range(len(rank_rows)):
        for j in range(i + 1, len(rank_rows)):
            si, sti, sci, pi = rank_rows[i]
            sj, stj, scj, pj = rank_rows[j]
            if si != sj:
                continue
            bi = (sti > stj) or (sti == stj and sci > scj + 0.25)
            bj = (stj > sti) or (stj == sti and scj > sci + 0.25)
            if bi == bj:
                continue
            if (bi and pi > pj) or (bj and pj > pi):
                pair_ok += 1
            pair_total += 1
    return {
        "n_examples": len(prepared),
        "n_3star": int(labels_arr.sum()) if len(labels_arr) else 0,
        "n_expert_steps": total_steps,
        "policy_top1": round(correct / total_steps, 4) if total_steps else 0.0,
        "policy_top1_motif": round(correct_m / total_steps, 4) if total_steps else 0.0,
        "policy_ce": round(ce_sum / total_steps, 4) if total_steps else 0.0,
        "policy_ce_motif": round(ce_m_sum / total_steps, 4) if total_steps else 0.0,
        "value_auc": round(_auc(labels_arr, clear_arr), 4) if len(labels_arr) else float("nan"),
        "value_pearson": round(pearson, 4),
        "value_mae": round(float(np.mean(np.abs(pred_arr - true_arr))), 4),
        "value_pairwise_acc": round(pair_ok / pair_total, 4) if pair_total else float("nan"),
        "value_pairwise_n": pair_total,
        "mean_clear_prob": round(float(clear_arr.mean()), 4) if len(clear_arr) else float("nan"),
        "mean_pred_score": round(float(pred_arr.mean()), 4) if len(pred_arr) else float("nan"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train / evaluate placement transformer v2.")
    parser.add_argument("--dataset", default="records/placement_dataset.jsonl")
    parser.add_argument("--init-checkpoint", default="", help="warm-start checkpoint (e.g. branch decision checkpoint)")
    parser.add_argument("--output", default="records/placement_transformer.pt")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--objective", default="sim_grounded", choices=("legacy", "sim_grounded"))
    parser.add_argument("--value-lr-multiplier", type=float, default=1.0)
    parser.add_argument("--value-loss-weight", type=float, default=0.55)
    parser.add_argument(
        "--freeze-v2-hidden",
        action="store_true",
        help="freeze v2 hidden adapters at zero (legacy-hidden ablation / selected optimum)",
    )
    parser.add_argument(
        "--include-val-in-train",
        action="store_true",
        help="after selecting epochs/lr on val, include val stages in the final fit",
    )
    parser.add_argument("--test-stages", default="tr_14,tr_s_1,tr_12,tr_10,tr_11")
    parser.add_argument("--val-stages", default="tr_05,tr_13")
    parser.add_argument("--report", default="", help="optional JSON report path")
    parser.add_argument("--eval-only", action="store_true", help="load --init-checkpoint/--output and only evaluate")
    args = parser.parse_args()

    torch.set_num_threads(4)
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    examples = load_placement_examples(Path(args.dataset))
    test_stages = {s.strip() for s in args.test_stages.split(",") if s.strip()}
    val_stages = {s.strip() for s in args.val_stages.split(",") if s.strip()}
    holdout_stages = test_stages if args.include_val_in_train else (test_stages | val_stages)
    train_examples = [e for e in examples if e.stage_id not in holdout_stages]
    test_examples = [e for e in examples if e.stage_id in test_stages]
    val_examples = [e for e in examples if e.stage_id in val_stages]

    out_path = Path(args.output)
    if args.eval_only:
        eval_path = Path(args.init_checkpoint) if args.init_checkpoint else out_path
        mgr = PlacementModelManager(eval_path)
    else:
        if args.init_checkpoint:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.init_checkpoint, out_path)
            mgr = PlacementModelManager(out_path)
        else:
            if out_path.exists():
                out_path.unlink()
            mgr = PlacementModelManager(out_path)
        stage_lookup: dict[str, object] = {}
        for ex in examples:
            if ex.stage_id not in stage_lookup:
                st = repo.load_stage(ex.stage_id)
                stage_lookup[st.stage_id] = st
                stage_lookup[st.code.lower()] = st
        lo_by_id = {lo.loadout_id: lo for lo in engine.bundle.loadouts}
        t0 = time.perf_counter()
        summary = mgr.train_from_examples(
            train_examples,
            stage_lookup,
            lo_by_id,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            reset_before_train=not bool(args.init_checkpoint),
            save_checkpoint=True,
            objective=args.objective,
            value_lr_multiplier=args.value_lr_multiplier,
            value_loss_weight=args.value_loss_weight,
            freeze_v2_hidden=bool(args.freeze_v2_hidden),
        )
        print(
            f"[TRAIN] {summary.epochs} epochs, examples={summary.total_examples}, "
            f"expert={summary.expert_examples}, loss={summary.initial_loss}->{summary.final_loss}, "
            f"time={time.perf_counter() - t0:.1f}s -> {summary.model_path}"
        )

    prep_test = prepare_examples(test_examples, engine, repo)
    metrics = {"test": evaluate_prepared(mgr, prep_test)}
    if val_examples:
        prep_val = prepare_examples(val_examples, engine, repo)
        metrics["val"] = evaluate_prepared(mgr, prep_val)
    print(json.dumps(metrics, indent=2))
    if args.report:
        report = {
            "model_arch": "placement_v2",
            "checkpoint": str(eval_path if args.eval_only else out_path),
            "dataset": args.dataset,
            "test_stages": sorted(test_stages),
            "val_stages": sorted(val_stages),
            "metrics": metrics,
        }
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
