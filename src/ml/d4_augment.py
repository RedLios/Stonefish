"""D4 (rotation + reflection) augmentation for placement stages, examples and range offsets.

The placement problem is a 2D grid x 4 facing directions x sequential squad decoder. A D4
symmetry transforms the whole map/geometry consistently:

  variant 0: identity                      (R, C)
  variant 1: rotate 90° clockwise          (C, R)
  variant 2: rotate 180°                   (R, C)
  variant 3: rotate 270° clockwise          (C, R)
  variant 4: mirror columns (left-right)   (R, C)   reflection
  variant 5: mirror rows (top-bottom)      (R, C)   reflection
  variant 6: transpose (main diagonal)     (C, R)   reflection
  variant 7: anti-transpose                (C, R)   reflection

Reflections reverse range-shape chirality. `get_loadout_range_offsets` returns canonical
offsets facing RIGHT with `+row_off` = the facing ray's left side; on mirrored stages the
row offset sign is negated (`mirror_range_offsets`) before projecting to the grid.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any, Iterable, Sequence

from src.sim.stage import StageProfile

D4_VARIANTS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)
D4_NON_IDENTITY: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)
D4_REFLECTION_VARIANTS: frozenset[int] = frozenset({4, 5, 6, 7})
D4_STAGE_MARKER = "##d4_"
_D4_STAGE_RE = re.compile(r"##d4_([0-7])$")

# Direction encoding: 0=RIGHT, 1=DOWN, 2=LEFT, 3=UP.
_DIRECTION_MAPS: dict[int, tuple[int, int, int, int]] = {
    0: (0, 1, 2, 3),
    1: (1, 2, 3, 0),
    2: (2, 3, 0, 1),
    3: (3, 0, 1, 2),
    4: (2, 1, 0, 3),
    5: (0, 3, 2, 1),
    6: (1, 0, 3, 2),
    7: (3, 2, 1, 0),
}


def d4_transform_rc(row: int, col: int, rows: int, cols: int, variant: int) -> tuple[int, int]:
    """Transform a top-down `(row, col)` cell under D4 variant `variant` (0..7)."""
    v = int(variant) % 8
    r, c = int(row), int(col)
    if v == 0:
        return r, c
    if v == 1:
        return c, rows - 1 - r
    if v == 2:
        return rows - 1 - r, cols - 1 - c
    if v == 3:
        return cols - 1 - c, r
    if v == 4:
        return r, cols - 1 - c
    if v == 5:
        return rows - 1 - r, c
    if v == 6:
        return c, r
    return cols - 1 - c, rows - 1 - r


def d4_transformed_shape(rows: int, cols: int, variant: int) -> tuple[int, int]:
    v = int(variant) % 8
    if v in (1, 3, 6, 7):
        return int(cols), int(rows)
    return int(rows), int(cols)


def d4_transform_direction(direction: int, variant: int) -> int:
    return _DIRECTION_MAPS[int(variant) % 8][int(direction) % 4]


def is_d4_reflection(variant: int) -> bool:
    return int(variant) % 8 in D4_REFLECTION_VARIANTS


def mirror_range_offsets(
    offsets: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    """Apply chirality reversal required by reflection variants to canonical (row,col) offsets."""
    return tuple((-int(r_off), int(c_off)) for r_off, c_off in offsets)


def make_d4_stage_id(stage_id: str, variant: int) -> str:
    base = d4_base_stage_id(stage_id)
    return f"{base}{D4_STAGE_MARKER}{int(variant) % 8}"


def d4_base_stage_id(stage_id: str) -> str:
    return _D4_STAGE_RE.sub("", str(stage_id))


def d4_variant_from_stage_id(stage_id: str) -> int | None:
    m = _D4_STAGE_RE.search(str(stage_id))
    return int(m.group(1)) if m else None


def d4_stage_is_mirrored(stage_id: str) -> bool:
    v = d4_variant_from_stage_id(stage_id)
    return v is not None and is_d4_reflection(v)


def transform_stage_d4(stage: StageProfile, variant: int, *, stage_id: str | None = None) -> StageProfile:
    """Return a coherent D4-transformed copy of `StageProfile` (grids, routes, devices, units)."""
    v = int(variant) % 8
    rows = int(stage.tiles.rows)
    cols = int(stage.tiles.cols)
    new_rows, new_cols = d4_transformed_shape(rows, cols, v)

    # Tile grid: move each cell and update its cached row/col fields.
    new_grid = [[None] * new_cols for _ in range(new_rows)]
    for r in range(min(rows, len(stage.tile_grid))):
        row_cells = stage.tile_grid[r]
        for c in range(min(cols, len(row_cells))):
            cell = row_cells[c]
            nr, nc = d4_transform_rc(r, c, rows, cols, v)
            new_grid[nr][nc] = cell.model_copy(update={"row": nr, "col": nc})
    for r in range(new_rows):
        for c in range(new_cols):
            if new_grid[r][c] is None:
                # Sparse/partial grids are not expected, but keep a valid cell placeholder.
                new_grid[r][c] = stage.tile_grid[0][0].model_copy(update={"row": r, "col": c})

    # Routes use (col, row) point tuples.
    new_routes = []
    for rt in stage.routes_preview:
        pts = []
        for col, row in rt.points:
            nr, nc = d4_transform_rc(int(row), int(col), rows, cols, v)
            pts.append((nc, nr))
        new_routes.append(rt.model_copy(update={"points": pts}))

    def _t_dev(dev: Any) -> Any:
        if dev.row >= 0 and dev.col >= 0:
            nr, nc = d4_transform_rc(int(dev.row), int(dev.col), rows, cols, v)
        else:
            nr, nc = int(dev.row), int(dev.col)
        return dev.model_copy(
            update={"row": nr, "col": nc, "direction": d4_transform_direction(dev.direction, v)}
        )

    new_units = []
    for u in stage.predefined_units:
        if u.row >= 0 and u.col >= 0:
            nr, nc = d4_transform_rc(int(u.row), int(u.col), rows, cols, v)
        else:
            nr, nc = int(u.row), int(u.col)
        new_units.append(
            u.model_copy(
                update={"row": nr, "col": nc, "direction": d4_transform_direction(u.direction, v)}
            )
        )

    tiles = stage.tiles.model_copy(update={"rows": new_rows, "cols": new_cols})
    sid = stage_id if stage_id is not None else make_d4_stage_id(stage.stage_id, v)
    return stage.model_copy(
        update={
            "stage_id": sid,
            "tiles": tiles,
            "tile_grid": new_grid,
            "routes_preview": new_routes,
            "predefined_devices": [_t_dev(d) for d in stage.predefined_devices],
            "predefined_units": new_units,
        }
    )


def transform_example_d4(example: Any, stage: StageProfile, variant: int, *, stage_id: str | None = None) -> Any:
    """Transform a `PlacementExample` layout under the same D4 symmetry as `stage`."""
    v = int(variant) % 8
    rows = int(stage.tiles.rows)
    cols = int(stage.tiles.cols)
    sid = stage_id if stage_id is not None else make_d4_stage_id(example.stage_id, v)
    new_units = []
    for u in example.units:
        if u.row >= 0 and u.col >= 0:
            nr, nc = d4_transform_rc(int(u.row), int(u.col), rows, cols, v)
        else:
            nr, nc = int(u.row), int(u.col)
        new_units.append(
            dataclasses.replace(
                u,
                row=nr,
                col=nc,
                direction=d4_transform_direction(u.direction, v),
            )
        )
    source = example.source if not example.source else f"{example.source}:d4_{v}"
    return dataclasses.replace(
        example,
        stage_id=sid,
        units=tuple(new_units),
        source=source,
    )


def augment_examples_d4(
    examples: Sequence[Any],
    stage_lookup: dict[str, StageProfile],
    *,
    variants: Iterable[int] = D4_NON_IDENTITY,
    include_original: bool = True,
) -> tuple[list[Any], dict[str, StageProfile]]:
    """Build a D4-augmented dataset + stage lookup (identity + requested variants).

    Synthetic augmented stages use a `##d4_<variant>` suffix on their stage_id; all downstream
    training metadata must map back with `d4_base_stage_id`.
    """
    variants = tuple(sorted({int(v) % 8 for v in variants}))
    stage_cache: dict[tuple[str, int], StageProfile] = {}
    out_lookup: dict[str, StageProfile] = dict(stage_lookup)
    out_examples: list[Any] = []
    for ex in examples:
        base_stage = stage_lookup.get(ex.stage_id) or stage_lookup.get(str(ex.stage_code).lower())
        if base_stage is None:
            if include_original:
                out_examples.append(ex)
            continue
        base_key = base_stage.stage_id
        if include_original:
            out_examples.append(ex)
        for v in variants:
            key = (base_key, v)
            tstage = stage_cache.get(key)
            if tstage is None:
                sid = make_d4_stage_id(base_key, v)
                tstage = transform_stage_d4(base_stage, v, stage_id=sid)
                stage_cache[key] = tstage
                out_lookup[sid] = tstage
                out_lookup[sid.lower()] = tstage
            out_examples.append(transform_example_d4(ex, base_stage, v, stage_id=f"{base_key}{D4_STAGE_MARKER}{v}"))
    return out_examples, out_lookup
