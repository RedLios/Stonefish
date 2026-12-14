"""MAA copilot JSON import/export (clear records <-> copilot battle scripts)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Collection, Sequence

from src.ml.clear_records import ClearPlacement, ClearRecord, ClearSquadMember
from src.core.models import OperatorLookupError
from src.core.operator_names import OperatorNameIndex
from src.sim.stage import StageProfile, StageRepository

# Stonefish direction ints: Right=0, Down=1, Left=2, Up=3.
_DIR_WORDS = ("Right", "Down", "Left", "Up")
_DIR_PARSE = {
    "right": 0, "右": 0,
    "down": 1, "下": 1,
    "left": 2, "左": 2,
    "up": 3, "上": 3,
    "none": 0, "无": 0, "": 0,
}
_DEPLOY_TYPES = {"deploy", "部署"}

DEFAULT_PHASE = 2
DEFAULT_LEVEL = 90
MAX_SQUAD_SIZE = 13


def _infer_difficulty_flags(data: dict, source_path: str | Path | None = None) -> tuple[bool, bool]:
    """Return `(is_challenge_mode, is_story_easy)` from JSON `difficulty` and optional path/title."""
    path_str = str(source_path or "")
    doc = data.get("doc")
    title = str(doc.get("title", "")) if isinstance(doc, dict) else ""
    combined = f"{path_str} {title}"

    is_story_easy = "（简单）" in combined or "(简单)" in combined

    diff_raw = data.get("difficulty")
    try:
        diff_int = int(diff_raw) if diff_raw is not None else 0
    except (TypeError, ValueError):
        diff_int = 0

    # MAA / zoot.plus convention: 0=unspecified, 1=normal, 2=challenge(突袭), 3=both
    if diff_int == 2:
        is_challenge = True
    elif diff_int == 1:
        is_challenge = False
    else:
        has_hard_tag = any(t in combined for t in ("（磨难）", "(磨难)", "（突袭）", "(突袭)", "突袭", "磨难险地"))
        has_std_tag = "（标准）" in combined or "(标准)" in combined
        is_challenge = has_hard_tag and not has_std_tag
    return is_challenge, is_story_easy


def maa_to_grid(x: int, y: int, rows: int) -> tuple[int, int]:
    """Convert an MAA copilot location [x, y] to Stonefish (row, col): ``[col, row-from-top]``.

    Checked empirically (2026-12-07) on 3,767 deploy actions from zoot.plus 作业 for the prologue and
    chapters 1-2: 98.9% land on a buildable tile under this mapping vs 88.2% under the earlier
    row-from-bottom guess. ``rows`` is unused but kept so call sites stay explicit about the grid.
    """
    return int(y), int(x)


def grid_to_maa(row: int, col: int, rows: int) -> list[int]:
    """Inverse of :func:`maa_to_grid`."""
    return [int(col), int(row)]


def _parse_direction(value: Any) -> int:
    key = str(value if value is not None else "").strip().lower()
    if key not in _DIR_PARSE:
        raise ValueError(f"알 수 없는 방향: '{value}'")
    return _DIR_PARSE[key]


def parse_copilot(
    data: dict,
    *,
    names: OperatorNameIndex,
    stage_repo: StageRepository,
    source_path: str | Path | None = None,
    skip_story_mode: bool = False,
    non_playable_names: Collection[str] | None = None,
    verify_tiles: bool = True,
    source_label: str = "copilot",
) -> ClearRecord:
    stage_query = str(data.get("stage_name") or "").strip()
    if not stage_query:
        raise ValueError("copilot JSON에 stage_name이 없습니다.")

    is_challenge, is_story_easy = _infer_difficulty_flags(data, source_path=source_path)
    if skip_story_mode and is_story_easy:
        raise ValueError("스토리(简单) 난이도 작전은 건너뜁니다.")

    stage_repo._ensure_stage_table()
    meta = stage_repo.resolve_stage_meta(stage_query)
    stage_id = str(meta["stageId"])
    stage_code = str(meta.get("code") or stage_id)
    level_id = str(meta.get("levelId") or "")

    rows = 0
    cols = 0
    if verify_tiles and level_id:
        layout = stage_repo.load_stage_layout(stage_id, level_id=level_id, code=stage_code)
        rows = len(layout.tile_grid)
        cols = len(layout.tile_grid[0]) if rows else 0

    if non_playable_names is None:
        non_playable_set: Collection[str] = ()
    elif isinstance(non_playable_names, (set, frozenset)):
        non_playable_set = non_playable_names
    else:
        non_playable_set = set(non_playable_names)

    # (char_id, skill, requirements) in squad-priority order, unique by char_id.
    members: dict[str, ClearSquadMember] = {}

    def _safe_int(val: Any, default: int = 0) -> int:
        try:
            return int(val)
        except (TypeError, ValueError):
            return default

    def add_member(name: str, spec: dict | None) -> str:
        char_id = names.resolve(name)
        if char_id not in members:
            spec = spec or {}
            skill = _safe_int(spec.get("skill"), 0)
            if not (0 <= skill <= 3):
                skill = 1
            req = spec.get("requirements") if isinstance(spec.get("requirements"), dict) else {}
            elite = _safe_int(req.get("elite"), 0)
            level = _safe_int(req.get("level"), 0)
            phase = min(2, max(0, elite)) if elite > 0 else DEFAULT_PHASE
            lvl = min(90, max(1, level)) if level > 0 else DEFAULT_LEVEL
            members[char_id] = ClearSquadMember(
                char_id=char_id,
                skill_slot=skill if skill > 0 else 1,
                phase=phase,
                level=lvl,
            )
        return char_id

    for oper in data.get("opers") or []:
        if not isinstance(oper, dict):
            continue
        raw_name = str(oper.get("name", "")).strip()
        if not raw_name:
            continue
        if raw_name.casefold() in non_playable_set:
            continue
        add_member(raw_name, oper)

    group_first: dict[str, str] = {}
    for group in data.get("groups") or []:
        if not isinstance(group, dict):
            continue
        gname = str(group.get("name", "")).strip()
        for oper in group.get("opers") or []:
            if not isinstance(oper, dict):
                continue
            try:
                group_first[gname] = add_member(str(oper.get("name", "")), oper)
            except OperatorLookupError:
                continue
            break
        else:
            if gname:
                raise OperatorLookupError(f"그룹 '{gname}'의 오퍼레이터를 하나도 찾을 수 없습니다.")

    placements: list[ClearPlacement] = []
    deployed_ids: list[str] = []
    for action in data.get("actions") or []:
        if not isinstance(action, dict):
            continue
        if str(action.get("type", "Deploy")).strip().lower() not in _DEPLOY_TYPES:
            continue
        name = str(action.get("name", "")).strip()
        if not name:
            continue
        if name not in group_first and name.casefold() in non_playable_set:
            continue
        char_id = group_first[name] if name in group_first else add_member(name, None)
        loc = action.get("location")
        if not isinstance(loc, (list, tuple)) or len(loc) != 2:
            raise ValueError(f"'{name}' 배치 동작에 location이 없습니다: {loc!r}")
        row, col = maa_to_grid(loc[0], loc[1], rows)
        if row < 0 or col < 0:
            raise ValueError(f"음수 좌표 {list(loc)} (스테이지 {stage_code})")
        if rows > 0 and cols > 0 and not (0 <= row < rows and 0 <= col < cols):
            raise ValueError(
                f"좌표 {list(loc)}가 맵 범위를 벗어났습니다 (격자 {rows}행 x {cols}열, 스테이지 {stage_code})"
            )
        if char_id not in deployed_ids:
            deployed_ids.append(char_id)
        placements.append(
            ClearPlacement(
                char_id=char_id,
                row=row,
                col=col,
                direction=_parse_direction(action.get("direction")),
                order=len(placements),
            )
        )

    if not members:
        raise ValueError(f"유효한 오퍼레이터 편성이 비어 있습니다 (스테이지 {stage_code}).")

    squad_list = list(members.values())
    if len(squad_list) > MAX_SQUAD_SIZE:
        # Keep deployed operators first if a copilot lists >13 backup operators.
        prioritized = [members[cid] for cid in deployed_ids if cid in members]
        seen_cids = {m.char_id for m in prioritized}
        for m in squad_list:
            if len(prioritized) >= MAX_SQUAD_SIZE:
                break
            if m.char_id not in seen_cids:
                prioritized.append(m)
                seen_cids.add(m.char_id)
        squad_list = prioritized[:MAX_SQUAD_SIZE]
        if len(squad_list) > MAX_SQUAD_SIZE:
            raise ValueError(f"편성 인원 초과: {len(members)}명 (최대 {MAX_SQUAD_SIZE}명)")

    doc = data.get("doc")
    title = str(doc.get("title", "")) if isinstance(doc, dict) else ""
    return ClearRecord(
        stage_id=stage_id,
        stage_code=stage_code,
        squad=squad_list,
        cleared=True,
        stars=3,
        challenge_mode=is_challenge,
        source=source_label,
        notes=title,
        placements=placements,
    )


def export_copilot(
    stage: StageProfile,
    squad: Sequence[ClearSquadMember],
    placements: Sequence[ClearPlacement],
    *,
    names: OperatorNameIndex,
) -> dict:
    rows = len(stage.tile_grid)
    opers = [
        {
            "name": names.cn_name(m.char_id),
            "skill": m.skill_slot,
            "skill_usage": 1,
            "requirements": {"elite": m.phase, "level": m.level},
        }
        for m in squad
    ]
    actions = [
        {
            "type": "Deploy",
            "name": names.cn_name(p.char_id),
            "location": grid_to_maa(p.row, p.col, rows),
            "direction": _DIR_WORDS[p.direction],
        }
        for p in sorted(placements, key=lambda p: p.order)
    ]
    return {
        "stage_name": stage.code,
        "minimum_required": "v4.0",
        "doc": {"title": f"Stonefish {stage.code}", "details": "Stonefish에서 내보낸 MAA 작전 JSON"},
        "opers": opers,
        "actions": actions,
    }


def export_action_plan_to_copilot(
    plan: Any,
    stage: StageProfile,
    *,
    names: OperatorNameIndex,
) -> dict:
    """Export a compiled `BattleActionPlan` (including Deploy, Skill, Retreat & triggers) to MAA JSON."""
    rows = len(stage.tile_grid)
    opers = [
        {
            "name": names.cn_name(m.char_id),
            "skill": m.skill_slot,
            "skill_usage": 0 if any(a.kind == "skill" and a.char_id == m.char_id for a in plan.actions) else 1,
            "requirements": {"elite": m.phase, "level": m.level},
        }
        for m in plan.squad
    ]
    actions: list[dict[str, Any]] = []
    for act in plan.actions:
        if act.kind == "deploy" and act.row is not None and act.col is not None:
            entry: dict[str, Any] = {
                "type": "Deploy",
                "name": names.cn_name(act.char_id),
                "location": grid_to_maa(act.row, act.col, rows),
                "direction": _DIR_WORDS[act.direction],
            }
        elif act.kind == "skill" and act.row is not None and act.col is not None:
            entry = {
                "type": "Skill",
                "name": names.cn_name(act.char_id),
                "location": grid_to_maa(act.row, act.col, rows),
            }
        elif act.kind == "retreat" and act.row is not None and act.col is not None:
            entry = {
                "type": "Retreat",
                "name": names.cn_name(act.char_id),
                "location": grid_to_maa(act.row, act.col, rows),
            }
        else:
            continue
        if act.trigger.min_dp is not None and act.kind == "deploy":
            entry["costs"] = int(act.trigger.min_dp)
        if act.trigger.min_kills is not None and act.trigger.min_kills > 0:
            entry["kills"] = int(act.trigger.min_kills)
        actions.append(entry)

    details = f"Stonefish 자동 변형 작전 ({plan.mutation_kind})"
    if plan.mutation_note:
        details = f"{details} — {plan.mutation_note}"
    return {
        "stage_name": stage.code,
        "minimum_required": "v4.0",
        "doc": {"title": f"Stonefish {stage.code} [{plan.mutation_kind}]", "details": details},
        "opers": opers,
        "actions": actions,
    }
