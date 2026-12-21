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


def _normalize_unit_alias(raw: str) -> str:
    """Casefold and strip decorative Chinese/ASCII quotation marks around token names (e.g. `“弦惊”`)."""
    s = (raw or "").strip()
    if not s:
        return ""
    return s.strip('"\'“”‘’「」『』').strip().casefold()


def load_non_playable_unit_names(
    *,
    data_dir: Path = DATA_DIR,
    servers: Sequence[str] = ("cn", "kr"),
) -> set[str]:
    """Collect casefolded names of TOKEN / TRAP / non-obtainable units from cached character tables.

    Excludes names that collide with genuinely playable operators (e.g. `阿米娅` / `Mon3tr`) so
    playable operator deploys are never accidentally stripped during copilot ingestion.
    """
    playable_names: set[str] = set()
    non_playable: set[str] = set()
    for srv in servers:
        path = data_dir / srv / "gamedata" / "excel" / "character_table.json"
        if not path.exists():
            continue
        tbl = json.loads(path.read_text(encoding="utf-8"))
        for char_id, entry in tbl.items():
            if not isinstance(entry, dict):
                continue
            target = playable_names if _playable(char_id, entry) else non_playable
            for field in ("name", "appellation"):
                val = str(entry.get(field) or "").strip()
                if val:
                    target.add(val.casefold())
    return non_playable - playable_names


# Canonical stage-deployable trap IDs prioritized when multiple event variants share the same CN name
_CANONICAL_TRAP_IDS: tuple[str, ...] = (
    "trap_001_crate",
    "trap_012_mine",
    "trap_018_bomb",
    "trap_020_roadblock",
)


class TokenTrapNameIndex:
    """Multilingual lookup for `token_*` summons and `trap_*` stage devices from `character_table.json`."""

    def __init__(
        self,
        token_names_by_id: dict[str, set[str]],
        trap_id_by_name: dict[str, str],
        token_ids_by_name: dict[str, list[str]],
    ) -> None:
        self.token_names_by_id = token_names_by_id
        self.trap_id_by_name = trap_id_by_name
        self.token_ids_by_name = token_ids_by_name

    @classmethod
    def load(
        cls,
        *,
        data_dir: Path = DATA_DIR,
        servers: Sequence[str] = ("cn", "kr"),
    ) -> "TokenTrapNameIndex":
        token_names_by_id: dict[str, set[str]] = {}
        token_ids_by_name: dict[str, list[str]] = {}
        trap_candidates: dict[str, list[str]] = {}

        for srv in servers:
            path = data_dir / srv / "gamedata" / "excel" / "character_table.json"
            if not path.exists():
                continue
            tbl = json.loads(path.read_text(encoding="utf-8"))
            for unit_id, entry in tbl.items():
                if not isinstance(entry, dict):
                    continue
                prof = str(entry.get("profession") or "").upper()
                is_tok = unit_id.startswith("token_") or prof == "TOKEN"
                is_trp = unit_id.startswith("trap_") or prof == "TRAP"
                if not (is_tok or is_trp):
                    continue
                aliases: set[str] = set()
                for field in ("name", "appellation"):
                    raw = str(entry.get(field) or "").strip()
                    if raw:
                        aliases.add(raw.casefold())
                        norm = _normalize_unit_alias(raw)
                        if norm:
                            aliases.add(norm)
                if is_tok:
                    s = token_names_by_id.setdefault(unit_id, set())
                    s.update(aliases)
                    for a in aliases:
                        lst = token_ids_by_name.setdefault(a, [])
                        if unit_id not in lst:
                            lst.append(unit_id)
                elif is_trp:
                    for a in aliases:
                        lst = trap_candidates.setdefault(a, [])
                        if unit_id not in lst:
                            lst.append(unit_id)

        trap_id_by_name: dict[str, str] = {}
        for alias, cands in trap_candidates.items():
            chosen = next((cid for cid in _CANONICAL_TRAP_IDS if cid in cands), cands[0])
            trap_id_by_name[alias] = chosen

        return cls(
            token_names_by_id=token_names_by_id,
            trap_id_by_name=trap_id_by_name,
            token_ids_by_name=token_ids_by_name,
        )

    def resolve_token_for_squad(
        self,
        raw_name: str,
        squad_char_ids: Sequence[str],
        char_to_token_ids: dict[str, list[str]],
    ) -> tuple[str, str] | None:
        """Resolve a summon deploy name against the tokens owned by operators in `squad_char_ids`."""
        keys = []
        low = (raw_name or "").strip().casefold()
        if low:
            keys.append(low)
        norm = _normalize_unit_alias(raw_name)
        if norm and norm not in keys:
            keys.append(norm)
        if not keys:
            return None

        cand_token_ids: set[str] = set()
        for k in keys:
            for tid in self.token_ids_by_name.get(k, ()):
                cand_token_ids.add(tid)
        if not cand_token_ids:
            return None

        for owner_cid in squad_char_ids:
            owned = char_to_token_ids.get(owner_cid) or ()
            for tid in owned:
                if tid in cand_token_ids:
                    return (owner_cid, tid)
        return None

    def resolve_trap(self, raw_name: str) -> str | None:
        """Resolve a deployable stage device/trap name (e.g. `障碍物`, `干扰地雷`) to a canonical `trap_*` ID."""
        low = (raw_name or "").strip().casefold()
        if low in self.trap_id_by_name:
            return self.trap_id_by_name[low]
        norm = _normalize_unit_alias(raw_name)
        if norm in self.trap_id_by_name:
            return self.trap_id_by_name[norm]
        return None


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
