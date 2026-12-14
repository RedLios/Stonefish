"""Multilingual operator name index (cn / kr / en / jp / tw) for resolving copilot names to char_ids."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Sequence
from pathlib import Path

from src.core.config import ARTIFACTS_DIR, DATA_DIR, LOCK_FILE, SUPPORTED_SERVERS
from src.core.models import OperatorLookupError
from src.core.sync import build_raw_url, download_file, list_cached_servers, load_lock

NAMES_ARTIFACT = ARTIFACTS_DIR / "operator_names.json"
_EXCLUDED_PROFESSIONS = {"TOKEN", "TRAP"}
_ALL_LANGS = ("cn", "kr", "en", "jp", "tw")


def _playable(char_id: str, entry: dict) -> bool:
    if not char_id.startswith("char_"):
        return False
    if entry.get("profession") in _EXCLUDED_PROFESSIONS:
        return False
    return not entry.get("isNotObtainable", False)


def _load_character_table(
    server: str,
    *,
    data_dir: Path = DATA_DIR,
    lock_path: Path = LOCK_FILE,
    tmp_dir: Path | None = None,
) -> dict:
    cached = data_dir / server / "gamedata" / "excel" / "character_table.json"
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    lock = load_lock(lock_path)
    repo, sha = lock["repo"], lock["commit_sha"]
    url = build_raw_url(repo, sha, f"{server}/gamedata/excel/character_table.json")
    base = tmp_dir if tmp_dir is not None else Path(tempfile.gettempdir())
    dest = base / server / "character_table.json"
    download_file(url, dest)
    return json.loads(dest.read_text(encoding="utf-8"))


def build_operator_names(
    out_path: Path = NAMES_ARTIFACT,
    *,
    servers: Sequence[str] | None = None,
    data_dir: Path = DATA_DIR,
    lock_path: Path = LOCK_FILE,
) -> int:
    """Build a superset multilingual operator name map from CN+KR (plus any cached servers).

    Uses local `data/<server>/gamedata/excel/character_table.json` when available and downloads
    missing required tables at the pinned lock SHA. Includes CN-ahead operators missing from KR.
    """
    if servers is None:
        target_servers: list[str] = ["cn", "kr"]
        for srv in list_cached_servers(data_dir):
            if srv not in target_servers:
                target_servers.append(srv)
    else:
        target_servers = [s.strip().lower() for s in servers if s.strip().lower() in SUPPORTED_SERVERS]
        if not target_servers:
            target_servers = ["cn", "kr"]

    tables: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for server in target_servers:
            tables[server] = _load_character_table(
                server, data_dir=data_dir, lock_path=lock_path, tmp_dir=tmp_path
            )

    all_char_ids: set[str] = set()
    for tbl in tables.values():
        for char_id, entry in tbl.items():
            if isinstance(entry, dict) and _playable(char_id, entry):
                all_char_ids.add(char_id)

    names: dict[str, dict[str, str]] = {}
    for char_id in sorted(all_char_ids):
        cn_entry = tables.get("cn", {}).get(char_id, {})
        kr_entry = tables.get("kr", {}).get(char_id, {})
        en_entry = tables.get("en", {}).get(char_id, {})
        en_name = (
            en_entry.get("name")
            or kr_entry.get("appellation")
            or cn_entry.get("appellation")
            or ""
        )
        row: dict[str, str] = {
            "kr": str(kr_entry.get("name") or ""),
            "en": str(en_name or ""),
            "cn": str(cn_entry.get("name") or ""),
        }
        for extra in ("jp", "tw"):
            if extra in tables:
                val = str(tables[extra].get(char_id, {}).get("name") or "")
                if val:
                    row[extra] = val
        names[char_id] = row

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(names, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    return len(names)


def load_non_playable_unit_names(
    *,
    data_dir: Path = DATA_DIR,
    servers: Sequence[str] = ("cn", "kr"),
) -> set[str]:
    """Collect casefolded names of TOKEN / TRAP / non-obtainable units from cached character tables.

    Used by copilot batch import to distinguish summons/stage devices from unknown operators.
    """
    out: set[str] = set()
    for srv in servers:
        path = data_dir / srv / "gamedata" / "excel" / "character_table.json"
        if not path.exists():
            continue
        tbl = json.loads(path.read_text(encoding="utf-8"))
        for char_id, entry in tbl.items():
            if not isinstance(entry, dict):
                continue
            if _playable(char_id, entry):
                continue
            for field in ("name", "appellation"):
                val = str(entry.get(field) or "").strip()
                if val:
                    out.add(val.casefold())
    return out


class OperatorNameIndex:
    def __init__(self, names: dict[str, dict[str, str]]):
        self._names = names
        self._lookup: dict[str, set[str]] = {}
        for char_id, entry in names.items():
            for lang in _ALL_LANGS:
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

    def display_name(self, char_id: str, *, preferred: Sequence[str] = ("kr", "en", "cn")) -> str:
        entry = self._names.get(char_id) or {}
        for lang in preferred:
            val = (entry.get(lang) or "").strip()
            if val:
                return val
        return char_id
