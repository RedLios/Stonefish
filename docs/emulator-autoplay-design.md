# Design: Emulator-Centered Native Auto-Play & Self-Mutating Data Collector

Status: active implementation (emulator / ADB centered, offline-verifiable first).

## Goal

Enable Stonefish to **autonomously vary gameplay (squads, skills, tile placements, facing directions, deploy orders)** on an Android emulator (1280×720 via ADB), run those experiments safely, verify execution integrity, and feed verified results back into Stonefish's training stores (`ClearRecordStore`, `placement_dataset.jsonl`, and `sim_vs_real` diagnostics) — without requiring external MAA runtime dependencies.

Because live emulator testing may not always be available during development, **every layer must be offline-testable via `DryRunController` and synthetic/recorded frames**.

## Architecture (Safe Core vs Optional Addon, Headless-Safe)

### Safe Core (`src/` — 100% Read-Only & Offline, Shipped to All Users)

1. **Action Plan Compiler (`src/action_plan.py`)**
   - Compiles `BattleSimResult` + placements (`TilePlacementHint` or `ClearPlacement`) into a deterministic `BattleActionPlan` (Pydantic JSON-serializable IR).
   - Captures `deploy`, `skill`, and `retreat` steps with live triggers (`min_dp`, `min_kills`, `min_elapsed_sec`, `wait_sp_ready`).
   - Attaches `affects_squad_label: bool` so placement-perturbation failures never contaminate `Simplex` squad feasibility training.
   - Can also be exported to MAA Copilot JSON via `src/copilot.py` (`export_action_plan_to_copilot`) for interoperability.

2. **Autonomous Experiment Mutator (`src/experiment_mutator.py`)**
   - Generates high-information-gain `ExperimentTask` queues strictly within the user's `UserRoster`, deduplicated against existing `ClearRecord` entries and prior experiment signatures.
   - Mutation families:
     - `frontier` / `squad_ablation`: ActiveLearner frontier & 1-unit drop boundary probes.
     - `similar_swap`: Swap one squad member with a similar owned operator via `LoadoutSimilarityEngine`.
     - `skill_swap`: Switch an operator's equipped skill slot (S1/S2/S3).
     - `placement_relocate` / `direction_rotate` / `order_swap`: Mutate tile, facing direction, or deploy order on an existing squad (`affects_squad_label=False`).
     - `sim_disagreement`: Prioritize tasks where `Simplex` prediction and `BattleSim` outcome disagree (highest value for both model training and `battle_sim.py` calibration).

3. **Real-Time Battle Vision (`src/battle_vision.py`)**
   - Reuses `LiveMonitorSession` (`ScreenKind`, battle result) and `BattlePlacementTracker` (`BattleMapHomography.tile_to_screen`, `BattleDeckTracker.identify_visible_deck`).
   - Adds lightweight 1280×720 normalized read-only ROI readers:
     - Live DP (cost) counter (`bottom-right ROI`)
     - Live kill count & objective Life Points (`top-center ROI`)
     - Pause / 2× speed toggle state & operator skill-ready indicator
     - Calibration helper for adjusting ROIs from sample screenshots.

### Optional AutoPlay Addon (`addons/autoplay/` — Excluded from Safe Distributions)

4. **Emulator Control Layer (`addons/autoplay/game_controller.py`)**
   - Abstract `GameController` interface (normalized 1280×720 canonical coordinates automatically scaled to device resolution):
     - `capture_frame() -> np.ndarray`
     - `tap(x, y)`, `drag(x1, y1, x2, y2, duration_ms)`
     - High-level Arknights gestures: `deploy_operator(card_xy, tile_xy, direction)` (pause/slowdown safe drag + directional swipe), `trigger_skill(tile_xy)`, `retreat_unit(tile_xy)`, `toggle_pause()`, `toggle_speed()`.
   - Backends:
     - `AdbController`: Background-capable Android emulator control (`adb exec-out screencap -p`, `adb shell input tap/swipe`, device discovery & health check). Target reference: MuMu Player 12 / LDPlayer at `1280×720`.
     - `DryRunController`: Offline simulator/recorder that logs every gesture, replays scripted frames, and renders visual debug overlay PNGs showing tap circles and deploy/direction arrows.

5. **Autonomous Self-Play Runner (`addons/autoplay/auto_player.py` & `addons/autoplay/cli.py`)**
   - Dynamically registered by `src/main.py` only when `addons/autoplay/` is present. Omitting `addons/autoplay/` produces a 100% read-only Safe edition with zero input-control code and zero merge conflicts.
   - Executes `ExperimentTask` batches with strict guardrails:
     - **Resource Budget**: Practice Plan (`practice_mode=True`) preferred by default, max attempts per run, max sanity spend cap, per-battle timeout.
     - **Circuit Breaker**: Stops automatically after `max_consecutive_errors` execution/vision failures.
     - **Execution Integrity Filter**: Verifies intended deployments succeeded (via deck/placement tracking). Any drag miss, missing card, timeout, or screen desync is recorded as `execution_error` and **never** written to training shards.
     - **Isolated Sharded Storage**:
       - Valid squad-eligible outcomes → `ClearRecordStore` under dedicated contributor shard `auto_selfplay` (reversible via `clear-trust quarantine`).
       - Valid battle placements → appended to `placement_dataset.jsonl` (`source="auto_selfplay"`).
       - All completed runs → `records/sim_vs_real_log.jsonl` comparing `SimExpectation` vs actual outcome to guide `battle_sim.py` accuracy fixes.

## CLI Entry Points

- **Safe Core (`src/main.py`)**:
  - `python -m src.main auto-plan --stage <stage> ...` — Generate mutated experiment queue & compiled action plans offline.
- **Optional Addon (`addons/autoplay/cli.py`, omitted in Safe builds)**:
  - `python -m src.main auto-run --queue ... [--dry-run | --adb <serial>]` — Run experiment queue in Dry-Run (offline) or Emulator ADB mode.
  - `python -m src.main adb-check [--adb <serial>]` — Check connected ADB emulators, resolution, and capture sanity.

## Scope & Policy Boundaries

- **Single-instance opt-in only**: Multi-account parallel farming / automated account raising is explicitly **out of scope**.
- **No client tampering**: Operates strictly via read-only pixel capture and standard ADB input — never modifies game binaries, memory, or network packets.
- **Transparency & user responsibility**: Live emulator control (`--adb`) is explicit opt-in (defaulting safely to offline `--dry-run`) and carries no official endorsement from Yostar or Hypergryph; users are solely responsible for complying with the game's Terms of Service.

