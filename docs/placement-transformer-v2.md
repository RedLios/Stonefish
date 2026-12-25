# Placement transformer v2: hidden-stack upgrade, sim-grounded training, ablation + portfolio rerank

Branch: `feat/placement-transformer-v2` (base: `main`).

This change preserves the placement transformer's **input and output layer modules**
(`tile_in`, `op_in`, `board_proj`, `action_proj`, `dir_embed`, `policy_out`, `value_head` — same
names, shapes, and public model methods), implements a v2 hidden stack, adds a sim-grounded training
objective (ideas from `origin/feat/upstream-decision-upgrade` and `origin/lab/model-training`), and
adds an outside-the-model portfolio reranker.

**Ablation verdict:** on the small tutorial corpus, the gain comes from the **sim-grounded objective
+ self-play data**, not from the extra hidden parameters. The validation-selected shipped checkpoint
therefore keeps the v2 hidden adapters **frozen at zero** (legacy hidden path) while retaining the
unchanged I/O layers, training recipe, and portfolio method. The v2 hidden stack remains implemented
and trainable (`V2_HIDDEN_PARAM_PREFIXES`, `freeze_v2_hidden=False`); it was neutral/slightly negative
here, matching the `spatial_joint` negative result recorded on `origin/lab/model-training`.

## What changed in the code

### 1. Hidden architecture (I/O layers preserved)

`PlacementPolicyValueTransformer` has 135,967 → 297,667 params / 92 → 175 keys. All 92 legacy keys
remain; legacy checkpoints load via compatible-key matching, and new output projections are
zero-initialized (loaded legacy checkpoint predictions are reproduced exactly). New hidden modules:

- **2D spatial grid CNN** (`grid_encoder`): scatters existing 20-d tile features to `H×W`, residual
  3×3 depthwise + dilated CNN, per-tile + pooled grid features.
- **Lane/route anchor tokens** (`lane_embed`, `lane_norm`, `lane_out`): pooling of ground/fly hit
  channels (14–15) into two route tokens mixed back into tiles.
- **Extra map layer with richer relative bias** (`map_layers_v2`, `rel_bias_mlp_v2`): 10-d pair bias
  + gated SwiGLU FFN.
- **Bidirectional squad ↔ map conditioning** (`squad_map_attn`, `map_squad_attn`,
  `squad_refine_ffn`).
- **Dynamic board-grid CNN** (`board_grid_encoder`) per placement step.
- **Joint unit × tile compatibility** (`joint_query_proj`, `joint_tile_proj`, `joint_embed`) +
  candidate→squad attention (`cand_squad_attn`) + policy v2 branch (`policy_mlp_v2`).
- **Value context refinement** (`value_map_extra`, `value_layout_extra`).

### 2. Sim-grounded training objective

`PlacementModelManager.train_from_examples` supports `objective="sim_grounded"` (default):

- Score-weighted 3★ expert CE with **motif-mirrored logits** (`physics + delta + 2.2*motif`).
- Weak CE (`0.20`) on cleared 1–2★ layouts.
- **Unlikelihood loss** (`0.25`) on simulator-rejected layouts.
- Mixed-label value loss `0.55 * (BCE(3★) + 2*MSE(score/130))` on all layouts, configurable via
  `value_loss_weight`.
- Within-stage pairwise logistic ranking (`0.20`) on `1.2*clear_prob + 0.03*pred_score`.
- `value_lr_multiplier` for separate value-head learning rate, and `freeze_v2_hidden` for the
  legacy-hidden ablation arm.
- Warm-start fine-tuning preserves `trained_stage_ids` coverage (558 prior stages + new → 568), so
  unseen-stage `effective_residual_weight` stays at 0.75.
- `objective="legacy"` is still available.

Two on-policy self-play rounds using `collect_predefined_selfplay_examples` on the 13 training
tutorial stages added 52 unique layouts (20 from 43 generated in round 1 seed 123; 32 from 57 in
round 2 seed 456) to `records/placement_dataset.jsonl` (209 → 261 rows).

### 3. Outside-model method

- `score_layout_detailed(...)`: canonical replay + policy log-probability + value head ranking
  (`policy + 0.03*pred_score + 1.2*clear_prob`).
- `generate_portfolio_operator_placements(...)`: candidate generation from residual-scale arms
  `(1.0, 0.75, 1.30)`, dedup + canonical rerank. Existing beam search latency is unchanged.

## Evaluation protocol

- **Larger holdout this pass:** 5 stage-disjoint untouched **test** stages
  (`tr_14`, `tr_s_1`, `tr_12`, `tr_10`, `tr_11`) = 78 layouts, 40 3★, 138 expert steps.
- **Validation** for model selection: 2 disjoint stages (`tr_05`, `tr_13`) = 33 layouts, 14 3★.
- **Train:** remaining 11 stages = 150 layouts (includes the 52 fresh self-play layouts).
- Test stages were untouched during training/selection/self-play. Baseline is the warm-start
  `origin/feat/upstream-decision-upgrade` checkpoint loaded through the same v2-compatible loader
  (zero new adapters = old predictions).
- Beam simulation now uses the **Rust native `stonefish_sim`** kernel (built with
  `maturin develop --release`; `is_native_sim_available() == True`), `dt=0.2`.

## Results

### Hold-out test (78 layouts, 5 stages)

| metric | baseline (origin decision) | shipped v2-selected | change |
|---|---:|---:|---:|
| policy top-1 | 0.3768 | **0.4348** | +5.8 pp |
| policy CE | 1.6787 | **1.6506** | −0.028 |
| policy top-1 (motif logits) | **0.3333** | 0.3188 | −1.5 pp |
| policy CE (motif logits) | 1.8739 | **1.8423** | −0.032 |
| value AUC | 0.6316 | **0.6625** | +3.1 pp |
| value Pearson | **0.2431** | 0.1811 | −0.062 |
| value MAE | 46.76 | **44.90** | −1.86 |
| value pairwise decision acc | 0.5868 | **0.6612** | +7.4 pp |
| mean predicted score | 59.51 | **67.67** | +8.16 |

Validation (33 layouts, used for selection, not trained): policy CE 1.6473 → 1.6082, value AUC
0.9098 → 0.9699, Pearson 0.8034 → 0.850, MAE 34.00 → 37.20, pairwise acc 0.5112 → 0.5605.

### Ablation + calibration (trained on same 150-layout train split, eval on test78 / val33)

Test metrics; val in parentheses:

| arm | test top-1 | test CE | test AUC | test Pearson | test MAE | test pairwise |
|---|---:|---:|---:|---:|---:|---:|
| baseline init | 0.3768 | 1.6787 | 0.6316 | **0.2431** | 46.76 | 0.5868 |
| **legacy hidden + sim_grounded** (shipped) | **0.4348** | **1.6506** | **0.6625** | 0.1811 | **44.90** | 0.6612 |
| v2 hidden + legacy objective | 0.4058 | 1.6786 | 0.6474 | 0.1474 | 45.29 | 0.6446 |
| v2 hidden + sim_grounded | 0.4058 | 1.6674 | 0.6592 | 0.1731 | 45.14 | 0.6550 |
| v2 hidden + sim_grounded, value lr ×0.35 | 0.3841 | 1.6759 | 0.6487 | 0.1468 | 45.08 | 0.6550 |
| v2 hidden + sim_grounded, value loss weight 1.1 | 0.4348 | 1.6812 | 0.6434 | 0.1354 | 45.24 | 0.6715 |

Takeaways:
- **Sim-grounding solves most of the problem**; v2 hidden architecture is neutral/negative on this
  corpus and is frozen in the shipped checkpoint.
- Value calibration attempts (`value_lr_multiplier=0.35`, `value_loss_weight=1.1`) did not beat the
  validation-best arm; value Pearson remains below baseline while AUC/MAE/pairwise improve.

### Beam simulation (5 test stages, native Rust kernel)

| method | n beams | cleared | 3★ | avg stars | top-1 3★ | leaks | ally deaths | avg score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline beam-1 | 5 | 2 | 2 | 1.20 | 2/5 | 3 | 5 | 62.0 |
| shipped beam-1 | 5 | 2 | 2 | 1.20 | 2/5 | 3 | 5 | 59.9 |
| baseline beam-4 | 20 | 10 | 10 | 1.50 | 2/5 | 10 | 15 | 70.0 |
| **shipped beam-4** | 20 | **12** | **12** | **1.80** | **3/5** | **8** | **12** | **78.4** |
| shipped portfolio-4 | 22 | 12 | 12 | 1.64 | 3/5 | 10 | 16 | 73.8 |

Portfolio widens the candidate set and preserves top-1 3★ (3/5), but its extra candidates include
failures; no top-1 improvement over beam-4 in this run.

## Caveats

- Test set is 78 layouts / 5 stages; differences are modest and not significance-tested.
- Value Pearson regressed while AUC/MAE/decision-pairwise improved; value discrimination remains the
  weakest metric.
- Beam-1 is a tie; beam-4 improves cleared/3★ 10→12 of 20 and avg score 70.0→78.4.
- The v2 hidden stack is implemented and unit-tested but not active in the shipped checkpoint
  (validation-selected arm); a larger human/sim corpus is needed to see if it earns its capacity.
- Fresh self-play examples were generated with the Python simulator fallback before Rust was built;
  final beam evaluations used the native Rust kernel.
- Held-out test metrics were not used for model selection.

## Reproduce

```bash
# 0) Optional native simulator build (much faster beam/self-play)
export PATH="$HOME/.cargo/bin:$PATH"
python -m pip install maturin
cd rust/stonefish_sim && maturin develop --release && cd ../..

# 1) Extract warm-start checkpoint
git show origin/feat/upstream-decision-upgrade:records/placement_transformer.pt > /tmp/placement_init.pt

# 2) Reproduce the shipped selected checkpoint (train split = 150 layouts; val/test excluded)
python tools/train_placement_v2.py \
  --init-checkpoint /tmp/placement_init.pt \
  --output records/placement_transformer.pt \
  --freeze-v2-hidden --epochs 8 --lr 5e-4 --batch-size 32 \
  --test-stages tr_14,tr_s_1,tr_12,tr_10,tr_11 --val-stages tr_05,tr_13 \
  --report artifacts/placement_v2_report.json

# 3) Evaluate only
python tools/train_placement_v2.py --eval-only \
  --init-checkpoint records/placement_transformer.pt
```

Tests: `tests/test_placement_transformer_v2.py` covers I/O shapes, legacy 92-key checkpoint loading,
v2-module gradients, stage-coverage preservation, frozen-adapters ablation, and portfolio beam
legality/ranking. Existing placement + optimizer tests remain green.
