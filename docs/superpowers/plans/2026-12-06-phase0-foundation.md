# Phase 0 Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Headless core, honest tests, MAA copilot I/O, a scoreboard, and CLI model access.

**Architecture:** Small new modules (`geometry`, `copilot`, `operator_names`, `evaluation`) beside the
existing ones; existing modules change only at import sites and one new optional `ClearRecord` field.

**Tech Stack:** Python 3.12+, pydantic v2, numpy, torch (CPU), pytest, argparse.

**Spec:** `docs/superpowers/specs/2026-12-06-phase0-foundation-design.md`

## Global Constraints

- Branches stacked: `refactor/headless-core` → `fix/test-triage` → `feat/copilot-io` → `feat/eval-scoreboard` → `feat/model-cli`. Each branch starts from the previous one. Push each with `git push -u origin <branch>`.
- No skip/xfail on real failures. GUI-only tests may skip when PyQt5 is missing.
- CLI help/output text in Korean, matching `src/main.py`.
- Existing `records/contributors/*.jsonl` must load unchanged.
- Run tests with: `python -m pytest -q -p no:cacheprovider` (no PyQt5 installed in this environment).

## Review Focus

1. Copilot file with an operator name not in the name map → import reports it and skips that record (no crash), listing the unknown name.
2. Copilot `location` outside the stage grid → record rejected with a clear message.
3. Copilot JSON with Chinese `type`/`direction` aliases (`部署`, `左`) → parsed same as English.
4. Eval with a single stage, or zero cleared records → prints "insufficient data" instead of dividing by zero.
5. `model-train` with no records → message, exit code 1, checkpoint untouched.

---

### Task 1: Headless core (`refactor/headless-core`)

**Files:** Create `src/geometry.py`, `tests/test_headless_imports.py`. Modify `src/gui_map_renderer.py` (remove definitions, import from geometry), `src/active_learner.py:25`, `src/danger_zone.py:25`.

**Interfaces — Produces:** `src.geometry.DIR_VECTORS: tuple[tuple[float,float],...]`, `src.geometry.route_passes_cell(route, col: int, row: int) -> bool` (bodies moved verbatim).

- [ ] Test: in a subprocess with `sys.modules['PyQt5'] = None`, `import src.active_learner, src.danger_zone, src.battle_sim, src.squad_transformer, src.recommender, src.main` succeeds. Also `src.gui_map_renderer.route_passes_cell is src.geometry.route_passes_cell` (skip if PyQt5 missing).
- [ ] Run → FAIL (ModuleNotFoundError PyQt5).
- [ ] Move code; update imports.
- [ ] Run test file and full suite; record pass/fail counts (non-GUI tests now collect).
- [ ] Commit `refactor: move pure geometry helpers out of GUI renderer so core runs headless`; push.

### Task 2: Test triage (`fix/test-triage`)

**Files:** Modify GUI tests (`tests/test_contributor_clear_store.py`, `test_danger_zone.py`, `test_manual_and_custom_placement.py`, `test_predefined_and_sim_optimizer.py`, `test_record_audit_and_edit.py`) to `pytest.importorskip("PyQt5")` inside GUI-only tests. Create `docs/test-triage.md`, `.github/workflows/tests.yml`.

- [ ] Add importorskip to GUI-only tests; run suite; list remaining failures.
- [ ] For each remaining failure: run it alone, read the assertion, classify **real bug / outdated test / environment**, with one-line cause. Write table to `docs/test-triage.md`.
- [ ] Fix only failures whose fix is local (≤ ~30 lines, no mechanic redesign), each with its test as proof. Outdated-test fixes must explain why the old expectation was wrong.
- [ ] `tests.yml`: on push/PR, Python 3.12, `pip install -r requirements-data.txt`, `pytest -q`. Not continue-on-error.
- [ ] Commit (one commit per fix + one for triage doc/CI); push.

### Task 3: Copilot I/O (`feat/copilot-io`)

**Files:** Create `src/operator_names.py`, `artifacts/operator_names.json`, `src/copilot.py`, `tests/test_copilot.py`, `tests/fixtures/copilot_sample.json`. Modify `src/clear_records.py` (add `ClearPlacement`, `ClearRecord.placements`), `src/main.py` (subcommands).

**Interfaces — Produces:**
- `ClearPlacement(BaseModel, extra=forbid)`: `char_id: str`, `row: int >=0`, `col: int >=0`, `direction: int 0..3`, `order: int >=0`.
- `ClearRecord.placements: list[ClearPlacement] = []` — excluded from `content_hash`.
- `OperatorNameIndex.load(path=ARTIFACTS_DIR/"operator_names.json")`; `.resolve(name: str) -> str` (char_id; matches cn/kr/en case-insensitively, raises `OperatorLookupError`); `.cn_name(char_id) -> str`.
- `build_operator_names(out_path) -> int` (downloads CN+KR `character_table.json` at lock SHA via `src.sync.download_file`).
- `maa_to_grid(x, y, rows) -> (row, col)` = `(rows-1-y, x)`; `grid_to_maa(row, col, rows) -> [x, y]`. Docstring states the assumption is unverified.
- `parse_copilot(data: dict, *, names, stage_repo) -> ClearRecord` (source=`"copilot"`, cleared=True, stars=3, notes=doc.title; squad from opers + groups' first member + deployed names; skill default 1 when 0; placements from Deploy actions in order).
- `export_copilot(stage: StageProfile, squad: Sequence[ClearSquadMember], placements: Sequence[ClearPlacement], *, names) -> dict` (Deploy actions in `order`, `skill_usage` 1, `minimum_required` "v4.0", direction words Right/Down/Left/Up).
- CLI: `copilot-import <files...> [--records-file]`, `copilot-export <stage> --squad id#S2,... --place char_id@row,col,dir ... [-o out.json]`, `build-names`.

- [ ] Tests (fixture = hand-written copilot JSON for 1-7 with Chinese aliases): parse → expected char_ids/skills/placements; round trip `parse(export(x))` preserves squad & placements; out-of-grid location raises `ValueError`; unknown name raises with name in message; old JSONL line without `placements` loads; `content_hash` unchanged by placements; coordinate functions invert each other.
- [ ] Run → FAIL. Implement. Run → PASS. `build-names` run once, commit artifact.
- [ ] Commit; push.

### Task 4: Scoreboard (`feat/eval-scoreboard`)

**Files:** Create `src/evaluation.py`, `tests/test_evaluation.py`. Modify `src/main.py` (`eval` subcommand).

**Interfaces — Produces:**
- `stage_folds(records, max_folds=5) -> list[tuple[list[ClearRecord], list[ClearRecord]]]` grouped by stage_id (leave-one-stage-out when ≤10 stages).
- `brier(p, y)`, `log_loss(p, y)`, `recall_at_k(ranked_char_ids, true_char_ids, k)`, `placement_hit(pred: ClearPlacement, true: ClearPlacement) -> (tile_ok: bool, dir_ok: bool)` (tile_ok = Manhattan ≤1).
- Protocols: `OutcomeModel.fit(train) / predict(record) -> float`; `SquadRanker.fit(train) / rank(stage_id) -> list[str]`.
- Entries: `BaseRateModel`, `SimplexOutcomeModel` (fresh `SimplexModelManager(model_path=tmp)` per fold, `train_from_records`, `evaluate_custom_squad`), `PopularityRanker`, `StageRecommenderRanker` (temp `ClearRecordStore` with train records).
- `run_scoreboard(records, outcome_models, rankers, k=10) -> ScoreboardReport` (per-entry metrics + n_records/n_stages/n_folds; `insufficient_data` flag when <2 stages).
- CLI `eval [--records-file] [--k 10] [--json out]`.

- [ ] Tests with synthetic records: metric math on known values; folds never share a stage; single-stage input → `insufficient_data`; popularity ranker recall on toy data.
- [ ] Run → FAIL. Implement. Run → PASS. Run `python -m src.main eval` on real records, paste output into commit message body.
- [ ] Commit; push.

### Task 5: Model CLI (`feat/model-cli`)

**Files:** Modify `src/active_learner.py` (add `build_stage_lookup(records, stage_repo) -> dict[str, StageProfile]`, logic moved from the GUI worker), `src/map_viewer_ai_panel.py` (worker calls it), `src/main.py`. Create `tests/test_model_cli.py`.

**CLI:** `model-info`, `model-train [--records-file] [--epochs 80] [--model-file]`, `model-eval <stage> --squad id#S2:phase:level,... [--model-file]` (prints prob, uncertainty, per-gate ratio/margin), `model-reset [--model-file]`.

- [ ] Tests (use `--model-file` in tmp_path): train on fixture records writes checkpoint with `trained_record_count`; train with no records → exit 1, no file; eval prints probability line; `build_stage_lookup` maps both stage_id and code.
- [ ] Run → FAIL. Implement. Run → PASS. Full suite.
- [ ] Commit; push.
