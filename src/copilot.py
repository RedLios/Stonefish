"""MAA copilot JSON import/export (clear records <-> copilot battle scripts)."""

from __future__ import annotations

from typing import Any, Sequence

from src.clear_records import ClearPlacement, ClearRecord, ClearSquadMember
from src.models import OperatorLookupError
from src.operator_names import OperatorNameIndex
from src.stage import StageProfile, StageRepository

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
    data: dict, *, names: OperatorNameIndex, stage_repo: StageRepository
) -> ClearRecord:
    stage_query = str(data.get("stage_name") or "").strip()
    if not stage_query:
        raise ValueError("copilot JSON에 stage_name이 없습니다.")
    stage = stage_repo.load_stage(stage_query)
    rows = len(stage.tile_grid)
    cols = len(stage.tile_grid[0]) if rows else 0

    # (char_id, skill, requirements) in squad-priority order, unique by char_id.
    members: dict[str, ClearSquadMember] = {}

    def add_member(name: str, spec: dict | None) -> str:
        char_id = names.resolve(name)
        if char_id not in members:
            spec = spec or {}
            skill = int(spec.get("skill") or 0)
            req = spec.get("requirements") or {}
            elite = int(req.get("elite") or 0)
            level = int(req.get("level") or 0)
            members[char_id] = ClearSquadMember(
                char_id=char_id,
                skill_slot=skill if skill > 0 else 1,
                phase=elite if elite > 0 else DEFAULT_PHASE,
                level=level if level > 0 else DEFAULT_LEVEL,
            )
        return char_id

    for oper in data.get("opers") or []:
        add_member(str(oper.get("name", "")), oper)

    group_first: dict[str, str] = {}
    for group in data.get("groups") or []:
        gname = str(group.get("name", "")).strip()
        for oper in group.get("opers") or []:
            try:
                group_first[gname] = add_member(str(oper.get("name", "")), oper)
            except OperatorLookupError:
                continue
            break
        else:
            raise OperatorLookupError(f"그룹 '{gname}'의 오퍼레이터를 하나도 찾을 수 없습니다.")

    placements: list[ClearPlacement] = []
    for action in data.get("actions") or []:
        if str(action.get("type", "Deploy")).strip().lower() not in _DEPLOY_TYPES:
            continue
        name = str(action.get("name", "")).strip()
        char_id = group_first[name] if name in group_first else add_member(name, None)
        loc = action.get("location")
        if not isinstance(loc, (list, tuple)) or len(loc) != 2:
            raise ValueError(f"'{name}' 배치 동작에 location이 없습니다: {loc!r}")
        row, col = maa_to_grid(loc[0], loc[1], rows)
        if not (0 <= row < rows and 0 <= col < cols):
            raise ValueError(
                f"좌표 {list(loc)}가 맵 범위를 벗어났습니다 (격자 {rows}행 x {cols}열, 스테이지 {stage.code})"
            )
        placements.append(
            ClearPlacement(
                char_id=char_id,
                row=row,
                col=col,
                direction=_parse_direction(action.get("direction")),
                order=len(placements),
            )
        )

    doc = data.get("doc")
    title = str(doc.get("title", "")) if isinstance(doc, dict) else ""
    return ClearRecord(
        stage_id=stage.stage_id,
        stage_code=stage.code,
        squad=list(members.values()),
        cleared=True,
        stars=3,
        source="copilot",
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
