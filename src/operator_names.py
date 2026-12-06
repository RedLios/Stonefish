"""Multilingual operator name index (cn / kr / en) for resolving copilot names to char_ids."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from src.config import ARTIFACTS_DIR
from src.models import OperatorLookupError
from src.sync import build_raw_url, download_file, load_lock

NAMES_ARTIFACT = ARTIFACTS_DIR / "operator_names.json"
_EXCLUDED_PROFESSIONS = {"TOKEN", "TRAP"}


def _playable(char_id: str, entry: dict) -> bool:
    if not char_id.startswith("char_"):
        return False
    if entry.get("profession") in _EXCLUDED_PROFESSIONS:
        return False
    return not entry.get("isNotObtainable", False)


def build_operator_names(out_path: Path) -> int:
    """Download CN+KR character tables at the lock SHA and write the name map. Returns operator count."""
    lock = load_lock()
    repo, sha = lock["repo"], lock["commit_sha"]
    tables: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for server in ("cn", "kr"):
            url = build_raw_url(repo, sha, f"{server}/gamedata/excel/character_table.json")
            dest = Path(tmp) / server / "character_table.json"
            download_file(url, dest)
            tables[server] = json.loads(dest.read_text(encoding="utf-8"))
    names: dict[str, dict[str, str]] = {}
    for char_id, kr in tables["kr"].items():
        if not _playable(char_id, kr):
            continue
        cn = tables["cn"].get(char_id, {})
        names[char_id] = {
            "kr": kr.get("name", ""),
            "en": kr.get("appellation", ""),
            "cn": cn.get("name", ""),
        }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(dict(sorted(names.items())), ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    return len(names)


class OperatorNameIndex:
    def __init__(self, names: dict[str, dict[str, str]]):
        self._names = names
        self._lookup: dict[str, set[str]] = {}
        for char_id, entry in names.items():
            for lang in ("cn", "kr", "en"):
                value = (entry.get(lang) or "").strip()
                if value:
                    self._lookup.setdefault(value.casefold(), set()).add(char_id)

    @classmethod
    def load(cls, path: Path = NAMES_ARTIFACT) -> "OperatorNameIndex":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def resolve(self, name: str) -> str:
        key = (name or "").strip().casefold()
        ids = sorted(self._lookup.get(key, ()))
        if not ids:
            raise OperatorLookupError(f"알 수 없는 오퍼레이터 이름: '{name}'")
        if len(ids) > 1:
            raise OperatorLookupError(
                f"모호한 오퍼레이터 이름 '{name}': 후보 {', '.join(ids)}"
            )
        return ids[0]

    def cn_name(self, char_id: str) -> str:
        entry = self._names.get(char_id)
        if not entry or not entry.get("cn"):
            raise OperatorLookupError(f"중국어 이름을 찾을 수 없는 char_id: '{char_id}'")
        return entry["cn"]
