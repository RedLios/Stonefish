# Design: headless core, test cleanup, MAA copilot I/O, scoreboard, model CLI

Status: approved in conversation 2026-12-06 (five items, "measure first" approach B).

## Intent

Stonefish's recommendation formula is hand-tuned and trained on 12 records. Before trying new model
types (CNN, LLM, VLM, diffusion, search) we need: logic that runs without the GUI, an honest test
baseline, a way to move clears in and out in MAA copilot format (MAA will run experiments on a KR alt
account), a scoreboard every model is measured on, and CLI access to the current model.

## Goals

1. **Headless core** — logic modules import without PyQt5.
2. **Test triage** — GUI tests skip cleanly when PyQt5 is absent; every remaining failure is classified
   (real bug / outdated test) in `docs/test-triage.md`; cheap real bugs fixed; CI runs the whole suite.
3. **Copilot I/O** — MAA copilot JSON ⇄ `ClearRecord` (squad, skills, deploy tiles, directions).
4. **Scoreboard** — `python -m src.main eval`: stage-grouped hold-out evaluation of recommenders.
5. **Model CLI** — train / evaluate / inspect / reset the Simplex transformer from the CLI.

## Non-goals

- No change to the formula, gates, sim mechanics, or GUI behaviour beyond named fixes.
- No bulk download from prts.plus/zoot.plus (needs maintainer consent; network blocked here).
- No new model types yet (they come after this, each measured on the scoreboard).
- No splitting of the 4.6k-line `battle_sim.py` or other large-file restructuring.

## Anti-goals

- Marking real failing tests skip/xfail to make CI green. Real failures stay visible.
- Scoreboard numbers presented as meaningful while the dataset is tiny (report sample sizes).

## Constraints

- Python ≥3.12, existing deps only (numpy, pydantic, torch, requests, pytest).
- Existing CLI style: Korean help/output strings, argparse subcommands in `src/main.py`.
- `ClearRecord` stays backward compatible: existing JSONL shards load unchanged; `content_hash` unchanged.
- One commit series per item, in order: headless core → test cleanup → copilot I/O → scoreboard → model CLI.

## Approaches considered

- **A. Clean up first** (full GUI split, file breakup): slow to show value, no safety net. Rejected.
- **B. Measure first** (minimum untangling, then data + scoreboard, fix with evidence): **chosen**.
- **C. Sim first**: no ground truth to know when it is right. Rejected for now.

## Decisions

- Pure geometry helpers (`DIR_VECTORS`, `route_passes_cell`) move to new `src/geometry.py`;
  `gui_map_renderer` re-imports them (no behaviour change).
- `ClearRecord` gains optional `placements: list[ClearPlacement]` (default empty), stored in Stonefish
  top-down coordinates (`row` 0 = top, `col` 0 = left, direction 0=→ 1=↓ 2=← 3=↑).
- MAA `location` convention is undocumented. First guess was `[col, row-from-bottom]`; checked on 3,767 deploys
  from zoot.plus 作业 (prologue to chapter 2), the real convention is `[x, y] = [col, row-from-top]` (98.9% land
  on buildable tiles vs 88.2%). Conversion lives in one function pair (`maa_to_grid` / `grid_to_maa`).
- Copilot operator names are Chinese; `artifacts/operator_names.json` maps `char_id → {kr, en, cn}`,
  built from the CN `character_table.json` at the pinned commit.
- Scoreboard: two tasks.
  - *Outcome prediction* on records (clear/fail): Brier, accuracy, log-loss. Entries: Simplex model
    (retrained per fold), constant base-rate baseline.
  - *Squad ranking* on cleared records: recall@k of true squad operators. Entries: `StageRecommender`,
    global-popularity baseline.
  - *Placement* metric (tile within Manhattan ≤1, direction match) implemented and reported only when
    held-out records have placements.
  - The placement scoreboard entry waits until copilot records with placements exist to evaluate
    against (only the `placement_hit` metric helper ships now).
  - Folds grouped by `stage_id` (leave-one-stage-out when ≤10 stages, else 5 folds).
- Stage-lookup logic used by the GUI training worker moves into `active_learner.build_stage_lookup`
  and is shared by the GUI and CLI.

## Left to the builder

Exact output formatting, helper names inside modules, fixture contents.
