"""Build the full-action replay dataset from a local zoot-plus-store checkout.

Reads every MAA copilot JSON under the store, parses it with `parse_copilot_full`, and writes
one JSONL line per kept record (the format `sim_to_real_audit` already reads) plus one JSONL line
per excluded file with the reason. Raw files are never copied; both outputs stay gitignored.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from src.core.models import OperatorLookupError
from src.core.operator_names import OperatorNameIndex, TokenTrapNameIndex
from src.ml.copilot import parse_copilot_full
from src.sim.stage import StageRepository

DEFAULT_OUT = Path("records/zoot_full_actions.jsonl")
DEFAULT_EXCLUSIONS = Path("records/zoot_exclusions.jsonl")


def split_group(stage_id: str) -> str:
    """Leakage group for a stage: tough_ (磨难) stages reuse the main_ map, so they share a group."""
    return "main_" + stage_id[len("tough_"):] if stage_id.startswith("tough_") else stage_id


def assign_split(stage_id: str) -> str:
    """Deterministic stage-disjoint split (80/10/10) keyed on the leakage group."""
    b = int(hashlib.sha256(split_group(stage_id).encode("utf-8")).hexdigest(), 16) % 10
    return "test" if b == 9 else "val" if b == 8 else "train"


def _store_commit(store: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(store), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:
        return ""


def _exclusion_reason(exc: Exception) -> str:
    msg = str(exc)
    if isinstance(exc, LookupError) and "스테이지" in msg:
        return "unknown_stage"
    if "404" in msg:  # stage resolves, but its level file is not in the pinned gamedata
        return "level_file_unavailable"
    if "스토리" in msg:
        return "story_mode"
    if "stage_name" in msg:
        return "missing_stage_name"
    if "유효한 편성" in msg:
        return "no_valid_squad_or_deploy"
    return f"parse_error:{type(exc).__name__}"


def char_to_token_ids_from_engine(eng: Any) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for cid, items in eng._char_to_loadouts.items():
        if items:
            first = items[0][1] if isinstance(items[0], tuple) else items[0]
            out[cid] = [t.token_id for t in first.operator.tokens]
    return out


def ingest_zoot_store(
    store: Path | str,
    *,
    out_path: Path | str = DEFAULT_OUT,
    exclusions_path: Path | str = DEFAULT_EXCLUSIONS,
    stage_repo: StageRepository | None = None,
    names: OperatorNameIndex | None = None,
    token_index: TokenTrapNameIndex | None = None,
    char_to_token_ids: dict[str, list[str]] | None = None,
    verify_tiles: bool = True,
) -> dict[str, Any]:
    store = Path(store)
    if char_to_token_ids is None:
        from src.operators.loadout import LoadoutSimilarityEngine

        char_to_token_ids = char_to_token_ids_from_engine(LoadoutSimilarityEngine.from_artifacts())
    names = names or OperatorNameIndex.load()
    token_index = token_index or TokenTrapNameIndex.load()
    stage_repo = stage_repo or StageRepository()
    commit = _store_commit(store)

    files = sorted(p for p in store.rglob("*.json") if ".git" not in p.relative_to(store).parts)
    seen_sha: dict[str, str] = {}
    reasons: Counter[str] = Counter()
    kept = 0
    out_path, exclusions_path = Path(out_path), Path(exclusions_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    exclusions_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as out_f, exclusions_path.open("w", encoding="utf-8") as exc_f:

        def exclude(prov: dict[str, Any], reason: str, detail: str = "") -> None:
            reasons[reason] += 1
            exc_f.write(json.dumps({**prov, "reason": reason, "detail": detail[:300]}, ensure_ascii=False) + "\n")

        for path in files:
            raw = path.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            rel = path.relative_to(store).as_posix()
            prov: dict[str, Any] = {
                # file ids repeat across store folders with different content, so add the hash prefix
                "record_id": f"zoot:{path.stem}:{sha[:8]}",
                "source_path": rel,
                "source_sha256": sha,
                "store_commit": commit,
            }
            if sha in seen_sha:
                exclude(prov, "exact_duplicate", seen_sha[sha])
                continue
            seen_sha[sha] = prov["record_id"]
            try:
                data = json.loads(raw)
                if not isinstance(data, dict):
                    raise ValueError("top-level JSON is not an object")
            except Exception as exc:  # invalid UTF-8 or JSON
                exclude(prov, "malformed_json", str(exc))
                continue
            prov["stage_name"] = str(data.get("stage_name") or "")
            try:
                rec = parse_copilot_full(
                    data,
                    names=names,
                    token_index=token_index,
                    char_to_token_ids=char_to_token_ids,
                    stage_repo=stage_repo,
                    source_path=path,
                    verify_tiles=verify_tiles,
                )
            except Exception as exc:
                exclude(prov, _exclusion_reason(exc), str(exc))
                continue

            # parse_copilot_full skips declared names it cannot resolve; keep them visible here.
            unresolved: list[str] = []
            # squad phase/level fall back to defaults when absent; keep what the author actually declared
            declared_requirements: dict[str, dict[str, Any]] = {}
            for oper in data.get("opers") or []:
                nm = str(oper.get("name", "")).strip() if isinstance(oper, dict) else ""
                if not nm:
                    continue
                try:
                    cid = names.resolve(nm)
                except OperatorLookupError:
                    unresolved.append(nm)
                    continue
                req = oper.get("requirements")
                if isinstance(req, dict) and req:
                    declared_requirements[cid] = req
            doc = data.get("doc")
            if not isinstance(doc, dict):
                doc = {}
            row = {
                **prov,
                **rec.to_dict(),
                "split": assign_split(rec.stage_id),
                "split_group": split_group(rec.stage_id),
                "minimum_required": str(data.get("minimum_required") or ""),
                "copilot_version": data.get("version"),
                "doc_title": str(doc.get("title") or ""),
                "unresolved_opers": unresolved,
                "declared_requirements": declared_requirements,
            }
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1

    return {
        "store": str(store),
        "store_commit": commit,
        "files": len(files),
        "kept": kept,
        "excluded": dict(reasons.most_common()),
        "out": str(out_path),
        "exclusions": str(exclusions_path),
    }
