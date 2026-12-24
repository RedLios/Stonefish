"""MAA copilot JSON import/export (clear records <-> copilot battle scripts)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Collection, Sequence

from src.ml.clear_records import ClearPlacement, ClearRecord, ClearSquadMember
from src.core.models import OperatorLookupError
from src.core.operator_names import OperatorNameIndex, TokenTrapNameIndex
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
_RETREAT_TYPES = {"retreat", "撤退"}
_SKILL_TYPES = {"skill", "技能"}
_SKILL_USAGE_TYPES = {"skillusage", "技能用法"}
_SKILL_DAEMON_TYPES = {"skilldaemon", "摆完挂机"}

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
            # -1 = not given; an explicit 0 is E0, which the old `elite > 0` check turned into E2
            elite = _safe_int(req.get("elite"), -1)
            level = _safe_int(req.get("level"), 0)
            phase = min(2, elite) if elite >= 0 else DEFAULT_PHASE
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
        # Disambiguate `Mon3tr` (Kal'tsit token vs playable char_4179_monstr): if Kal'tsit is in
        # the declared squad and playable Mon3tr is not, treat `Deploy Mon3tr` as Kal'tsit's summon.
        if (
            name not in group_first
            and name.casefold() == "mon3tr"
            and "char_003_kalts" in members
            and "char_4179_monstr" not in members
        ):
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


# ------------------------------------------------------------------ Full Action Timeline Copilot Parser
@dataclass(frozen=True)
class FullSquadMember:
    char_id: str
    skill_slot: int = 1
    skill_usage: int = 0  # 0=manual, 1=auto when ready, 2=cast skill_times
    skill_times: int = 1
    phase: int = DEFAULT_PHASE
    level: int = DEFAULT_LEVEL


@dataclass(frozen=True)
class CopilotActionStep:
    kind: str  # "deploy" | "retreat" | "skill" | "skill_usage" | "skill_daemon"
    unit_id: str = ""  # char_id | token_id | trap_id | "" (location-only)
    owner_char_id: str = ""  # owner char_id when is_token=True
    is_token: bool = False
    is_trap: bool = False
    row: int | None = None
    col: int | None = None
    direction: int = 0
    kills: int | None = None
    costs: int | None = None
    cost_changes: int | None = None
    pre_delay_sec: float = 0.0
    rear_delay_sec: float = 0.0
    skill_usage: int | None = None
    skill_times: int | None = None


@dataclass(frozen=True)
class FullCopilotRecord:
    stage_id: str
    stage_code: str
    challenge_mode: bool
    squad: list[FullSquadMember]
    actions: list[CopilotActionStep]
    source: str = "copilot"
    notes: str = ""
    has_tokens: bool = False
    has_traps: bool = False
    has_retreat: bool = False
    has_manual_skill: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "stage_code": self.stage_code,
            "challenge_mode": self.challenge_mode,
            "source": self.source,
            "notes": self.notes,
            "has_tokens": self.has_tokens,
            "has_traps": self.has_traps,
            "has_retreat": self.has_retreat,
            "has_manual_skill": self.has_manual_skill,
            "squad": [asdict(m) for m in self.squad],
            "actions": [asdict(a) for a in self.actions],
        }


def _opt_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _delay_ms_to_sec(val: Any) -> float:
    if val is None or val == "":
        return 0.0
    try:
        ms = float(val)
    except (TypeError, ValueError):
        return 0.0
    if ms <= 0.0:
        return 0.0
    # MAA stores pre_delay/rear_delay in milliseconds (e.g. 4000 = 4.0s).
    return round(min(180.0, ms / 1000.0), 3)


def parse_copilot_full(
    data: dict,
    *,
    names: OperatorNameIndex,
    token_index: TokenTrapNameIndex,
    char_to_token_ids: dict[str, list[str]],
    stage_repo: StageRepository,
    source_path: str | Path | None = None,
    skip_story_mode: bool = True,
    verify_tiles: bool = True,
    source_label: str = "zoot_plus_full",
) -> FullCopilotRecord:
    """Parse an MAA Copilot JSON preserving full Deploy (ops + tokens + traps), Retreat, Skill & triggers."""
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

    members: dict[str, FullSquadMember] = {}
    declared_ids: set[str] = set()

    def _safe_int(val: Any, default: int = 0) -> int:
        try:
            return int(val)
        except (TypeError, ValueError):
            return default

    def add_member(name: str, spec: dict | None, *, declared: bool = False) -> str:
        char_id = names.resolve(name)
        if declared:
            declared_ids.add(char_id)
        if char_id not in members:
            spec = spec or {}
            skill = _safe_int(spec.get("skill"), 0)
            if not (0 <= skill <= 3):
                skill = 1
            su_raw = spec.get("skill_usage")
            skill_usage = _safe_int(su_raw, -1) if su_raw is not None else -1
            skill_times = max(1, _safe_int(spec.get("skill_times"), 1))
            req = spec.get("requirements") if isinstance(spec.get("requirements"), dict) else {}
            # -1 = not given; an explicit 0 is E0, which the old `elite > 0` check turned into E2
            elite = _safe_int(req.get("elite"), -1)
            level = _safe_int(req.get("level"), 0)
            phase = min(2, elite) if elite >= 0 else DEFAULT_PHASE
            lvl = min(90, max(1, level)) if level > 0 else DEFAULT_LEVEL
            members[char_id] = FullSquadMember(
                char_id=char_id,
                skill_slot=skill if skill > 0 else 1,
                skill_usage=skill_usage,
                skill_times=skill_times,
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
        try:
            add_member(raw_name, oper, declared=True)
        except OperatorLookupError:
            continue

    group_first: dict[str, str] = {}
    for group in data.get("groups") or []:
        if not isinstance(group, dict):
            continue
        gname = str(group.get("name", "")).strip()
        for oper in group.get("opers") or []:
            if not isinstance(oper, dict):
                continue
            try:
                group_first[gname] = add_member(str(oper.get("name", "")), oper, declared=True)
            except OperatorLookupError:
                continue
            break

    def _resolve_action_unit(raw_name: str, *, allow_add_member: bool) -> tuple[str, str, bool, bool] | None:
        """Return `(unit_id, owner_char_id, is_token, is_trap)` or None if unresolved."""
        if not raw_name:
            return None
        if raw_name in group_first:
            return (group_first[raw_name], "", False, False)

        squad_order = list(members.keys())
        # 1) If raw_name matches a playable operator ALREADY declared in opers/groups, use it first!
        try:
            cand_cid = names.resolve(raw_name)
        except OperatorLookupError:
            cand_cid = None

        if cand_cid is not None and cand_cid in declared_ids:
            return (cand_cid, "", False, False)

        # 2) Check tokens belonging to squad operators BEFORE resolving undeclared playable collisions
        #    (e.g. `Mon3tr` in a Kal'tsit squad -> Kal'tsit's `token_10002_kalts_mon3tr`, not char_4179_monstr).
        tok_hit = token_index.resolve_token_for_squad(raw_name, squad_order, char_to_token_ids)
        if tok_hit is not None:
            owner_cid, tok_id = tok_hit
            return (tok_id, owner_cid, True, False)

        # 3) Check deployable stage traps / crates / mines (e.g. `障碍物`, `干扰地雷`)
        trap_id = token_index.resolve_trap(raw_name)
        if trap_id is not None:
            return (trap_id, "", False, True)

        # 4) Fallback: undeclared playable operator (e.g. support/inline deploy)
        if cand_cid is not None:
            if allow_add_member:
                add_member(raw_name, None, declared=False)
            return (cand_cid, "", False, False)

        return None

    actions: list[CopilotActionStep] = []
    deployed_ids: list[str] = []
    has_tokens = False
    has_traps = False
    has_retreat = False
    has_manual_skill = False

    for act in data.get("actions") or []:
        if not isinstance(act, dict):
            continue
        atype = str(act.get("type", "Deploy")).strip().lower()
        name = str(act.get("name", "")).strip()
        kills = _opt_int(act.get("kills"))
        costs = _opt_int(act.get("costs"))
        cost_changes = _opt_int(act.get("cost_changes"))
        pre_delay = _delay_ms_to_sec(act.get("pre_delay"))
        rear_delay = _delay_ms_to_sec(act.get("rear_delay") or act.get("post_delay"))

        loc = act.get("location")
        row: int | None = None
        col: int | None = None
        if isinstance(loc, (list, tuple)) and len(loc) == 2:
            try:
                r0, c0 = maa_to_grid(loc[0], loc[1], rows)
                if r0 >= 0 and c0 >= 0 and (rows == 0 or (0 <= r0 < rows and 0 <= c0 < cols)):
                    row, col = r0, c0
            except (TypeError, ValueError):
                row, col = None, None

        if atype in _DEPLOY_TYPES:
            if row is None or col is None:
                continue
            resolved = _resolve_action_unit(name, allow_add_member=True)
            if resolved is None:
                continue
            uid_s, owner_cid, is_tok, is_trp = resolved
            try:
                direction = _parse_direction(act.get("direction"))
            except ValueError:
                direction = 0
            if is_tok:
                has_tokens = True
            if is_trp:
                has_traps = True
            if not is_tok and not is_trp and uid_s not in deployed_ids:
                deployed_ids.append(uid_s)
            actions.append(
                CopilotActionStep(
                    kind="deploy",
                    unit_id=uid_s,
                    owner_char_id=owner_cid,
                    is_token=is_tok,
                    is_trap=is_trp,
                    row=row,
                    col=col,
                    direction=direction,
                    kills=kills,
                    costs=costs,
                    cost_changes=cost_changes,
                    pre_delay_sec=pre_delay,
                    rear_delay_sec=rear_delay,
                )
            )
        elif atype in _RETREAT_TYPES:
            resolved = _resolve_action_unit(name, allow_add_member=False) if name else None
            if resolved is None and (row is None or col is None):
                continue
            uid_s, owner_cid, is_tok, is_trp = resolved if resolved else ("", "", False, False)
            has_retreat = True
            actions.append(
                CopilotActionStep(
                    kind="retreat",
                    unit_id=uid_s,
                    owner_char_id=owner_cid,
                    is_token=is_tok,
                    is_trap=is_trp,
                    row=row,
                    col=col,
                    kills=kills,
                    costs=costs,
                    cost_changes=cost_changes,
                    pre_delay_sec=pre_delay,
                    rear_delay_sec=rear_delay,
                )
            )
        elif atype in _SKILL_TYPES:
            resolved = _resolve_action_unit(name, allow_add_member=False) if name else None
            if resolved is None and (row is None or col is None):
                continue
            uid_s, owner_cid, is_tok, is_trp = resolved if resolved else ("", "", False, False)
            has_manual_skill = True
            actions.append(
                CopilotActionStep(
                    kind="skill",
                    unit_id=uid_s,
                    owner_char_id=owner_cid,
                    is_token=is_tok,
                    is_trap=is_trp,
                    row=row,
                    col=col,
                    kills=kills,
                    costs=costs,
                    cost_changes=cost_changes,
                    pre_delay_sec=pre_delay,
                    rear_delay_sec=rear_delay,
                )
            )
        elif atype in _SKILL_USAGE_TYPES:
            resolved = _resolve_action_unit(name, allow_add_member=False) if name else None
            if resolved is None:
                continue
            uid_s, owner_cid, is_tok, is_trp = resolved
            su = _opt_int(act.get("skill_usage"))
            st = _opt_int(act.get("skill_times"))
            if su is None:
                continue
            actions.append(
                CopilotActionStep(
                    kind="skill_usage",
                    unit_id=uid_s,
                    owner_char_id=owner_cid,
                    is_token=is_tok,
                    is_trap=is_trp,
                    kills=kills,
                    costs=costs,
                    cost_changes=cost_changes,
                    pre_delay_sec=pre_delay,
                    rear_delay_sec=rear_delay,
                    skill_usage=su,
                    skill_times=st,
                )
            )
        elif atype in _SKILL_DAEMON_TYPES:
            actions.append(
                CopilotActionStep(
                    kind="skill_daemon",
                    kills=kills,
                    costs=costs,
                    cost_changes=cost_changes,
                    pre_delay_sec=pre_delay,
                    rear_delay_sec=rear_delay,
                )
            )

    if not members or not any(a.kind == "deploy" for a in actions):
        raise ValueError(f"유효한 편성 또는 배치 동작이 없습니다 (스테이지 {stage_code}).")

    squad_list = list(members.values())
    if len(squad_list) > MAX_SQUAD_SIZE:
        prioritized = [members[cid] for cid in deployed_ids if cid in members]
        seen_cids = {m.char_id for m in prioritized}
        for m in squad_list:
            if len(prioritized) >= MAX_SQUAD_SIZE:
                break
            if m.char_id not in seen_cids:
                prioritized.append(m)
                seen_cids.add(m.char_id)
        squad_list = prioritized[:MAX_SQUAD_SIZE]

    doc = data.get("doc")
    title = str(doc.get("title", "")) if isinstance(doc, dict) else ""
    return FullCopilotRecord(
        stage_id=stage_id,
        stage_code=stage_code,
        challenge_mode=is_challenge,
        squad=squad_list,
        actions=actions,
        source=source_label,
        notes=title,
        has_tokens=has_tokens,
        has_traps=has_traps,
        has_retreat=has_retreat,
        has_manual_skill=has_manual_skill,
    )
