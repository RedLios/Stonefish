# Placement transformer v2.5: compact active hidden stack, calibrated sim-grounded training, reproducible upstream warm-start

Branch: `feat/placement-transformer-v2` (base: `upstream/main`).

This redesign replaces the previous bloated, frozen-at-zero v2 hidden stack (297,667 params / 1.26 MB,
161,700 dead params) with **4 compact, single-zero-gate LayerScale hidden modules** (+32,530 params,
**168,497 total params / 730 KB**, **1.00× CPU beam-4 latency**). All **92 legacy keys** and all
**7 I/O modules** (`tile_in`, `op_in`, `board_proj`, `action_proj`, `dir_embed`, `policy_out`,
`value_head`) are preserved unchanged.

Every shipped v2.5 parameter is **active and trained** (`28/28` non-zero tensors), reproducible
strictly from `upstream/main:records/placement_transformer.pt` with zero dependency on private fork
branches.

## What changed

### 1. Compact v2.5 hidden stack (135,967 → 168,497 params; 92 → 120 keys)

All 4 modules attach via a **single zero-initialized LayerScale gate** (excluded from AdamW weight
decay). Loading a legacy 92-key checkpoint reproduces legacy policy/value predictions to `atol=1e-6`,
and warm-start runs receive immediate non-zero step-1 gradients across all 4 modules (fixing the
double-zero-init vanishing-gradient bug from the earlier v2 draft).

- **`map_spatial_refiner` (`RouteSpatialGNNRefiner`, 4,129 params)**: low-rank 2D RBF local spatial
  affinity + directional upstream/downstream route-flow message passing (`dg_j > dg_i`, `manh <= 2`,
  with a small `+0.15` base weight so high-ground tiles are never starved).
- **`squad_map_film` (`SquadMapFiLMRefiner`, 9,600 params)**: `O(N+K)` bidirectional masked
  mean+max FiLM conditioning between squad tokens and map tile tokens (inspired by `DeepSetsBlock` in
  `origin/lab/model-training:src/rl_model.py`).
- **`policy_ctx_refiner` (`PolicyContextRefiner`, 6,369 params)**: fuses remaining-squad summary
  (`h_squad[op_idx + 1:]`), placed fraction, and global occupied-minus-uncovered board coverage into
  `legacy_h` before unchanged `policy_out`.
- **`value_ctx_refiner` (`ValueCoverageRefiner`, 12,432 params)**: fuses 8 explicit coverage/deficit
  scalars (ground/fly/threat coverage ratios, melee-healed fraction, occupied fraction, placed-unit
  count, coverage entropy, ranged/healer mean exposure) + placed-unit spread `pl_std` before
  unchanged `value_head`.

### 2. Calibrated `sim_grounded` training objective & portfolio-4

- **Calibration-preserving value pairwise terms**: keeps `BCE(is_3star) + 2*MSE(norm_score)` on all
  mixed layouts, and replaces the saturating combined-score hinge with:
  - pairwise logistic ranking on `clear_logit` **only** for 3★ vs non-3★ pairs (aligned with BCE),
  - score-difference consistency MSE (`score_diff_weight=0.80`) on `norm_score` for distinct-score
    pairs (preserves linear calibration / Pearson correlation).
- **Masked failed-layout unlikelihood (`unlikelihood_weight=0.12`)**: applied only on stages that
  contain verified 3★ anchors, skipping any `(stage, char, row, col, dir)` move that appears in a
  verified 3★ layout, and including the residual `delta^2` regularizer.
- **Optimization controls**: stage-stratified batching, deterministic unit tie-breaking, explicit
  `seed`, `adapter_lr_multiplier`, `freeze_v2_hidden`, and `freeze_v1_backbone` (preserve all 92
  legacy v1 tensors byte-for-byte while training only v2.5 adapters). Default `motif_weight=0.0`.
- **Portfolio decode (`generate_portfolio_operator_placements`)**: defaults to returning at most
  `beam_width` canonically scored diverse layouts (apples-to-apples with `beam-4`), using
  complementary arms `(1.0, bw, 1.0)`, `(0.65, half, 1.0)`, and stochastic top-k sampling
  `(1.0, half, temp=1.35)`.

### 3. Rust-verified dataset (`records/placement_dataset.jsonl`)

- Re-simulated all 261 existing rows on native Rust `stonefish_sim` (`dt=0.20`,
  `compute_default_deploy_order`, `respect_input_order=True`): 22 rows flipped star outcomes
  (mean `|score diff| = 4.86`).
- Verified Rust vs Python parity on 4 real-combat stages (`main_01-07`, `main_04-08`, `main_07-16`,
  `main_14-18`: all matched 3★ and 0 leaks; exact kill counts identical).
- Collected fresh Rust-verified self-play strictly on 12 clean predefined **training** stages
  (using `upstream/main` + cold physics prior) plus 8 real-combat rows from `main_01-07` and
  `main_04-08`, keeping val (`tr_05`, `tr_13`) and test (`tr_10`, `tr_11`, `tr_12`, `tr_14`,
  `tr_s_1`, `tr_17`, `main_07-16`, `main_07-16#f#`, `main_14-18`) strictly untouched.
- Final dataset: **358 unique rows across 21 stages** (197 3★, 18 2★, 143 0★; SHA-256
  `f907ece6ac2458f0999e2e46be06a10c2f447721ffb1fc78a2c98c2d6d87921c`).

## Results

### 1. Contamination-free from-scratch 5-fold CV (19 predefined stages, 3 seeds `[42, 123, 456]`, 6 epochs)

| arm | policy top-1 | policy CE | value AUC | value Pearson | value MAE | value pairwise |
|---|---:|---:|---:|---:|---:|---:|
| `v1_legacy_obj` | 0.2714±0.058 | 2.3196±0.069 | 0.6818±0.135 | 0.4089±0.216 | **45.91±4.48** | 0.5191±0.063 |
| `v1_sim_grounded` | 0.2776±0.059 | 2.2936±0.071 | 0.6879±0.120 | **0.4094±0.177** | 46.74±3.91 | **0.5370±0.052** |
| **`v25_all_active`** | **0.2852±0.066** | **2.2798±0.088** | **0.6901±0.120** | 0.4081±0.179 | 46.54±3.92 | 0.5339±0.058 |

Leave-one-module-out ablation (5 folds, seed 42):

| arm | policy top-1 | policy CE | value AUC | value Pearson | value MAE | value pairwise |
|---|---:|---:|---:|---:|---:|---:|
| `v25_all_s42` | **0.2876** | 2.2735 | 0.7137 | 0.4608 | **46.1148** | 0.5222 |
| `no_map_gnn` | 0.2847 | 2.2740 | **0.7148** | **0.4609** | 46.1245 | 0.5270 |
| `no_film` | 0.2862 | **2.2729** | 0.7133 | 0.4586 | 46.1528 | **0.5290** |
| `no_pol_ctx` | 0.2744 | 2.3100 | 0.7120 | 0.4551 | 46.1558 | 0.5149 |
| `no_val_ctx` | **0.2876** | 2.2740 | 0.7124 | 0.4596 | 46.1645 | 0.5248 |
| `v1_sim_s42` | 0.2729 | 2.3120 | 0.7119 | 0.4559 | 46.2353 | 0.5143 |

`v25_all_s42` beats `v1_sim_s42` across every metric; `policy_ctx_refiner` contributes the largest
single-module drop when ablated (`top-1: -1.32 pp`, `CE: +0.0365`, `pairwise: -0.73 pp`).

### 2. Reproducible warm-start from `upstream/main` (`gentle_v1`: `lr=5e-5`, `adapter_lr_mult=40.0`, best epoch `2/8` on VAL33)

> **Contamination disclosure:** `upstream/main:records/placement_transformer.pt` originally trained
> on all 18 tutorial stages in the base dataset (including `tr_05`, `tr_13`, `tr_10`, `tr_11`,
> `tr_12`, `tr_14`, and `tr_s_1`). Only the from-scratch 5-fold CV above and the unseen stages
> (`tr_17`, `main_07-16#f#`, `main_14-18`) below are strictly uncontaminated.

| metric (TEST78, 5 stages, 149 expert steps) | `upstream/main` (v1) | **shipped v2.5 active** | delta |
|---|---:|---:|---:|
| policy top-1 | 0.4564 | 0.4564 | +0.0 pp |
| policy CE | 1.6312 | **1.6218** | −0.0094 |
| value AUC | 0.6970 | **0.7050** | +0.8 pp |
| value Pearson | **0.3552** | 0.3161 | −0.0391 |
| value MAE | **41.85** | 43.46 | +1.60 |
| value pairwise decision acc | 0.6418 | **0.6648** | +2.3 pp |

VAL33 (`tr_05`, `tr_13`, used for early stopping): CE `1.4564 → 1.4489`, AUC `0.9667 → 0.9667`,
Pearson `0.9784 → 0.9750`, pairwise acc `0.5289 → 0.6000` (+7.1 pp).

Active LayerScale gate magnitudes (`max_abs`): `map_spatial_refiner.gate = 0.0266`,
`squad_map_film.gate_t = 0.0294`, `squad_map_film.gate_s = 0.0264`,
`policy_ctx_refiner.gate = 0.0278`, `value_ctx_refiner.gate = 0.0246`.

### 3. Live native Rust simulation (`danger_map` + `compute_default_deploy_order`, `dt=0.20`)

Predefined 5 test stages (`tr_10`, `tr_11`, `tr_12`, `tr_14`, `tr_s_1`):

| model | beam-1 3★ (avg score) | beam-4 3★ (top-1 / avg score) | portfolio-4 3★ (avg score) |
|---|---:|---:|---:|
| cold (physics prior) | 3/5 (78.0) | 11/20 (3/5 / 74.0) | 11/20 (74.0) |
| `from_scratch_v25` | 3/5 (78.0) | 11/20 (3/5 / 74.0) | 10/20 (69.4) |
| `upstream/main` (v1) | 4/5 (96.3) | 15/20 (4/5 / 92.3) | 15/20 (92.3) |
| `adapter_only_1.5e-3` | 3/5 (77.4) | 15/20 (3/5 / 92.2) | 15/20 (92.2) |
| **shipped v2.5 active** | **4/5 (96.3)** | **15/20 (4/5 / 92.2)** | **15/20 (92.2)** |

Unseen predefined stage `tr_17`: all models achieve `3★` on B1/B4/P4 (`upstream/main` B4 `108.5`,
`gentle_v1` B4 `108.5`).

Unseen real-combat stages (standalone beam-4 avg score / `optimize_placements_with_simulator` 3★):

| stage | `upstream/main` B4 avg | `adapter_only` B4 avg | `gentle_v1` B4 avg | opt result |
|---|---:|---:|---:|---|
| `main_07-16` | 84.5 | **87.6** (top-1 95.3) | **87.0** | 3★, 101.9 (all) |
| `main_07-16#f#` | 90.8 | 90.2 | **91.3** | 3★, 101.3 (`gentle_v1`/`upstream`) |
| `main_14-18` | 78.0 (all 2★) | 78.0 (all 2★) | 78.0 (all 2★) | 3★, 101.5 (all) |

### 4. Footprint & CPU inference latency

| model | params | checkpoint bytes | beam-4 CPU latency (5 test stages) |
|---|---:|---:|---:|
| `upstream/main` (v1) | 135,967 | 589,739 B | 77.47 ms/stage |
| prior frozen v2 (replaced) | 297,667 | 1,264,183 B | — |
| **shipped v2.5 active** | **168,497** | **729,610 B** | **76.54 ms/stage (0.99×)** |

## Reproduce strictly from `upstream/main`

```bash
git show upstream/main:records/placement_transformer.pt > /tmp/upstream_init.pt
.venv/bin/python tools/train_placement_v2.py \
  --init-checkpoint /tmp/upstream_init.pt \
  --output records/placement_transformer.pt \
  --epochs 8 --lr 5e-5 --adapter-lr-multiplier 40.0 --batch-size 32 \
  --objective sim_grounded --motif-weight 0.0 --unlikelihood-weight 0.12 \
  --rank-weight 0.20 --score-diff-weight 0.80 --seed 42 \
  --val-early-stop --eval-beam-sim \
  --test-stages tr_14,tr_s_1,tr_12,tr_10,tr_11 --val-stages tr_05,tr_13 \
  --report artifacts/placement_v2_report.json
```

## Caveats

- Only 31 level JSONs are cached locally; scaling training to hundreds of non-tutorial
  multi-operator stages (using the same Rust-verified pipeline) is the biggest remaining lever.
- From-scratch 5-fold CV differences across 19 stages are modest and not significance-tested.
- Value Pearson on TEST78 (`0.3161`) is much stronger than the prior frozen-v2 branch (`0.1811`) but
  still slightly below `upstream/main`'s memorized value (`0.3552`).
- `adapter_only_lr1.5e-3` achieved the highest TEST78 AUC (`0.7189`) and `main_07-16` B4 score
  (`87.6`) while leaving all 92 v1 weights untouched; `gentle_v1` was shipped because it won the
  pre-specified VAL33 selection rule and matched `upstream/main` on B1/B4/P4 (`4/5`, `15/20`, `15/20`).
