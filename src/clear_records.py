"""Persistent clear-record dataset store for supervised/hybrid stage recommendations.

Stores verified clear squads in newline-delimited JSON (`records/clear_records.jsonl`)
so users can easily log, inspect, back up, or bulk-import real stage clear records.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel, ConfigDict, Field

from src.config import CLEAR_RECORDS_FILE


class ClearSquadMember(BaseModel):
    """One `(operator, equipped_skill)` member inside a clear squad."""

    model_config = ConfigDict(extra="forbid")

    char_id: str = Field(min_length=1)
    skill_slot: int = Field(ge=0, le=3)
    phase: int = Field(default=2, ge=0, le=2)
    level: int = Field(default=60, ge=1, le=90)
    is_core: bool = Field(default=False)

    @property
    def loadout_id(self) -> str:
        return f"{self.char_id}#S{self.skill_slot}"


FAIL_REASON_OPTIONS: tuple[str, ...] = (
    "",
    "초반 코스트/누수",
    "대공 누수",
    "고방어/고마저 돌파 부족",
    "탱커/보스 생존 실패",
    "기믹 대응 부족",
    "배치/화력 총량 부족",
)


class ClearRecord(BaseModel):
    """One verified stage clear (or boundary failure) entry used to train recommendations."""

    model_config = ConfigDict(extra="forbid")

    record_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    stage_id: str = Field(min_length=1)
    stage_code: str = Field(min_length=1)
    squad: list[ClearSquadMember] = Field(min_length=1, max_length=13)
    cleared: bool = Field(default=True)
    stars: int = Field(default=3, ge=0, le=3)
    challenge_mode: bool = Field(default=False)
    auto_stable: bool = Field(default=True)
    fail_reason: str = Field(default="")
    query_id: str = Field(default="")
    source: str = Field(default="manual")
    notes: str = Field(default="")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def quality_weight(self) -> float:
        """Empirical reliability weight for this clear or boundary-fail record."""
        if not self.cleared:
            # Boundary failure records strongly anchor the minimum-spec lower bound!
            w = 1.05 if self.fail_reason else 0.90
            if self.challenge_mode:
                w *= 1.10
            return round(w, 4)
        w = 1.0 if self.stars == 3 else (0.65 if self.stars == 2 else 0.35)
        if self.challenge_mode:
            w *= 1.15
        if not self.auto_stable:
            w *= 0.85
        # Low-operator clears carry stronger per-operator signal than bloated 12-op clears
        size_bonus = 1.0 + 0.35 * max(0.0, (12 - len(self.squad)) / 11.0)
        return round(w * size_bonus, 4)


class ClearRecordStore:
    """Append-friendly JSONL store for real stage clear records."""

    def __init__(self, path: Path = CLEAR_RECORDS_FILE):
        self.path = path

    def load_all(self) -> list[ClearRecord]:
        if not self.path.exists():
            return []
        records: list[ClearRecord] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            records.append(ClearRecord.model_validate_json(s))
        return records

    def save_all(self, records: Iterable[ClearRecord]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = [rec.model_dump_json() for rec in records]
        self.path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def add(self, record: ClearRecord) -> ClearRecord:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")
        return record

    def delete(self, record_id: str) -> bool:
        records = self.load_all()
        kept = [r for r in records if r.record_id != record_id]
        if len(kept) == len(records):
            return False
        self.save_all(kept)
        return True

    def filter_by_stage(self, stage_id_or_code: str) -> list[ClearRecord]:
        q = stage_id_or_code.strip().lower()
        return [
            r
            for r in self.load_all()
            if r.stage_id.lower() == q or r.stage_code.lower() == q
        ]

    def import_json(self, json_path: Path) -> int:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else [raw]
        added = 0
        for item in items:
            self.add(ClearRecord.model_validate(item))
            added += 1
        return added
