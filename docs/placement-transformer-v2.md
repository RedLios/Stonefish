# Placement transformer v2: hidden-stack upgrade, sim-grounded training, portfolio rerank

Branch: `feat/placement-transformer-v2` (base: `main`).

This change keeps the placement transformer's **input and output layer modules unchanged**
(`tile_in`, `op_in`, `board_proj`, `action_proj`, `dir_embed`, `policy_out`, `value_head` — same
names, shapes, and public model methods) and upgrades only the **hidden stack**. It also adds a
sim-grounded training objective (from the ideas in `origin/feat/upstream-decision-upgrade` and
`origin/lab/model-training`) and an outside-the-model portfolio reranker.

## What changed

### 1. Hidden architecture (I/O layers preserved)

`PlacementPolicyValueTransformer` gains hidden-only residual adapters. Every new output projection is
initialized to zero, so loading the legacy 92-key checkpoint reproduces its initial predictions exactly;
training then grows the added capacity. All 92 legacy keys still exist in the new 175-key state dict.

- **2D spatial grid CNN** (`grid_encoder`, ported `GridConvEncoder` idea): scatters the existing 20-d
  tile features onto the full `H×W` map grid, runs a residual 3×3 depthwise/dilated CNN, and adds
  per-tile grid features plus a pooled global vector.
- **Lane / route anchor tokens** (`lane_embed`, `lane_norm`, `lane_out`): weighted pooling of the
  existing ground/fly route-hit channels (features 14–15) creates two route tokens that every tile
  attends to; no new input features are added.
- **Extra map layer with richer relative bias** (`map_layers_v2`, `rel_bias_mlp_v2`): a 10-d pair bias
  (2D geometry + route-hit similarity + adjacency) with a gated **SwiGLU** FFN.
- **Bidirectional squad ↔ map conditioning** (`squad_map_attn`, `map_squad_attn`,
  `squad_refine_ffn`): map tokens attend squad tokens and squad tokens attend map tokens, followed by
  a gated SwiGLU squad refinement.
- **Dynamic board-grid CNN** (`board_grid_encoder`): at each placement step, board occupancy/coverage
  channels are scattered onto the 2D map and convolved so candidate scoring sees local board geometry.
- **Joint unit × tile compatibility** (`joint_query_proj`, `joint_tile_proj`, `joint_embed`): computes
  a `K×N` squad-unit × tile matrix and injects per-candidate `(own, max, mean, min, std)` compatibility
  features (ported `spatial_joint` idea).
- **Candidate → squad attention + policy v2 branch** (`cand_squad_attn`, `policy_mlp_v2`): candidates
  attend the full squad and fuse six representations before the unchanged zero-initialized `policy_out`.
- **Value context refinement** (`value_map_extra`, `value_layout_extra`): gated residuals added to the
  three `d_model` inputs of the unchanged `value_head`.

Model size: 135,967 → 297,667 params, 92 → 175 state-dict keys. Cold start still exactly equals the
physics prior (zero-initialized `policy_out` is unchanged). Legacy checkpoints load with `strict=False`
compatible-key matching in `PlacementModelManager.load_if_exists`.

### 2. Sim-grounded training objective

`PlacementModelManager.train_from_examples` now supports `objective="sim_grounded"` (default):

- **3★ expert policy CE** weighted by score (`1 + 0.5*max(0,(score-100)/30)`) with
  **motif-mirrored logits** (`physics + delta + 2.2*motif`), matching inference's motif term.
- **Weak CE** (`0.20`) on cleared 1–2★ layouts instead of discarding them.
- **Unlikelihood loss** (`0.25`) on simulator-rejected layouts: `-log(1 - P(target action))`.
- **Mixed-label value head**: `BCE(3★) + 2*MSE(sim_score/130)` on all layouts (clears and failures).
- **Within-stage pairwise logistic ranking** (`0.20`) on the exact beam decision blend
  `1.2*clear_prob + 0.03*pred_score`.
- Configurable `value_lr_multiplier` for separate value-head learning-rate scaling.
- Warm-start fine-tuning preserves the prior checkpoint's `trained_stage_ids` coverage (it controls
  Bayesian OOD residual damping: 558 prior stages + new stages → 572, keeping
  `effective_residual_weight=0.75` on unseen stages). Legacy `objective="legacy"` is still available.

Fresh data came from two on-policy self-play rounds using `collect_predefined_selfplay_examples` on the
13 training tutorial stages (settings in the report JSON). Round 1 added 20 unique layouts from 43
generated; round 2 added 32 unique from 57 generated. They are appended to
`records/placement_dataset.jsonl` (209 → 261 rows).

### 3. Outside-model method: portfolio decode + canonical rerank

- `PlacementModelManager.score_layout_detailed(...)` replays any `(stage, placements)` layout through
  canonical candidate enumeration and scores it with canonical policy log-probability + value head
  (`policy + 0.03*pred_score + 1.2*clear_prob`).
- `PlacementModelManager.generate_portfolio_operator_placements(...)` generates candidates from
  residual-scale arms `(1.0, 0.75, 1.30)` and reranks/deduplicates them with `score_layout_detailed`.
  Existing `generate_beam_operator_placements` behaviour and latency are unchanged.

## Hold-out results

Protocol: 3 stage-disjoint test stages never used for final training or self-play
(`tr_14`, `tr_s_1`, `tr_12`; 56 layouts, 118 expert steps). Validation stages
(`tr_10`, `tr_11`; 22 layouts) were used for lr/epoch selection, then included in the final fit;
test metrics below are untouched. Baseline is the warm-start checkpoint
`origin/feat/upstream-decision-upgrade:records/placement_transformer.pt` loaded through the same
v2-compatible loader (zero new adapters = old predictions).

Teacher-forced test metrics (`model.eval()` + `no_grad`):

| metric | baseline (origin decision) | v2 final | change |
|---|---:|---:|---:|
| policy top-1 | 0.3644 | **0.3983** | +3.4 pp |
| policy CE | 1.7262 | **1.6882** | −0.038 |
| policy top-1 (motif logits) | **0.3305** | 0.2966 | −3.4 pp |
| policy CE (motif logits) | 1.9303 | **1.9051** | −0.025 |
| value AUC | **0.6797** | 0.6042 | −0.076 |
| value Pearson | **0.3183** | 0.1545 | −0.164 |
| value MAE | 47.83 | **45.43** | −2.40 |
| value pairwise decision accuracy (`1.2c+0.03p`) | 0.6144 | **0.6866** | +7.2 pp |
| mean predicted score (target avg ~76) | 62.51 | **64.23** | +1.72 |

Beam simulation on the same 3 test stages (Python simulator fallback, `dt=0.2`, all returned beams
simulated):

| method | n beams | cleared | 3★ | avg stars | leaks | ally deaths | avg sim score |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline beam-1 | 3 | 2 | 2 | 2.00 | 1 | 3 | 84.2 |
| v2 beam-1 | 3 | 2 | 2 | 2.00 | 1 | 3 | 82.1 |
| baseline beam-4 | 12 | 9 | 9 | 2.25 | 3 | 8 | 90.9 |
| **v2 beam-4** | 12 | **10** | **10** | **2.50** | **2** | **6** | **97.1** |
| v2 portfolio-4 | 15 | 11 | 11 | 2.20 | 4 | 12 | 88.5 |

Top-1 beam-4 on the three test stages: baseline 2/3 3★, v2 3/3 3★; portfolio-4 also 3/3 3★
(portfolio returns a wider candidate set, so its candidate-average is not apples-to-apples; it did
not improve top-1 over beam-4 here).

## Caveats

- Test set is only 56 layouts / 3 stages; differences are small and not tested for significance.
- The value metrics are mixed: MAE and the decision-relevant pairwise ranking improve, AUC/Pearson do
  not. Value-head calibration remains the weakest part on these tutorial layouts.
- Beam-1 on test is a tie; the beam-4 gain is 9→10 cleared/3★ and avg score 90.9→97.1 over 12 layouts.
- The portfolio wrapper is optional; its gain is candidate diversity, not a verified top-1 win.
- Native Rust simulator was unavailable in the training environment (`stonefish_sim` extension not
  built); all training/evaluation simulations used the Python fallback.
- Final checkpoint is trained on train+val stages after selection; val metrics in the report are
  in-sample for the final checkpoint and should not be quoted as held-out.

## Reproduce

```bash
# 1) Install deps + sync pinned gamedata (if data/ is empty)
python -m src.core.sync

# 2) Extract the warm-start checkpoint without merging the branch
git show origin/feat/upstream-decision-upgrade:records/placement_transformer.pt > /tmp/placement_init.pt

# 3) Train the final checkpoint (uses committed dataset incl. 52 fresh self-play layouts;
#    test stages tr_14,tr_s_1,tr_12 are excluded)
python tools/train_placement_v2.py \
  --init-checkpoint /tmp/placement_init.pt \
  --output records/placement_transformer.pt \
  --epochs 8 --lr 5e-4 --batch-size 32 \
  --report artifacts/placement_v2_report.json

# 4) Evaluate only
python tools/train_placement_v2.py --eval-only \
  --init-checkpoint records/placement_transformer.pt
```

Tests: `tests/test_placement_transformer_v2.py` covers I/O shape preservation, legacy 92-key
checkpoint loading, new-module gradient updates, stage-coverage preservation, and portfolio beam
legality/ranking. Existing placement tests remain green.
