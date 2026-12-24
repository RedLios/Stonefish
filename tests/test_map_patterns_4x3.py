"""Unit & integration tests for 3x3 + 4x3 multi-scale tile pattern analysis (`src/map_patterns.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.sim.map_patterns import (
    NUM_CHANNELS,
    PATCH_4X3_DIM,
    PATCH_4X3_SHAPE,
    PATCH_DIM,
    MapPatternCodebook,
    build_pattern_codebook_from_cached_maps,
    canonicalize_patch_4x3_d4,
    canonicalize_patch_d4,
    extract_map_patches,
    extract_map_patches_4x3,
    get_or_build_pattern_codebook,
)
from src.sim.stage import StageMapLayout, StageRepository, StageTileCell


def _make_straight_corridor_map() -> StageMapLayout:
    """Create a 6x8 synthetic map featuring a 4-tile straight corridor flanked by highland ranged tiles."""
    rows, cols = 6, 8
    grid: list[list[StageTileCell]] = []
    for r in range(rows):
        row_cells: list[StageTileCell] = []
        for c in range(cols):
            if r in (0, rows - 1) or c in (0, cols - 1):
                tk, bt, ht, pm = "tile_forbidden", "NONE", "HIGHLAND", "NONE"
            elif r == 2:
                tk, bt, ht, pm = "tile_road", "MELEE", "LOWLAND", "ALL"
            elif r in (1, 3):
                tk, bt, ht, pm = "tile_wall", "RANGED", "HIGHLAND", "FLY_ONLY"
            else:
                tk, bt, ht, pm = "tile_road", "MELEE", "LOWLAND", "ALL"
            row_cells.append(
                StageTileCell(
                    row=r, col=c, tile_key=tk, buildable_type=bt, height_type=ht, passable_mask=pm
                )
            )
        grid.append(row_cells)
    return StageMapLayout(
        stage_id="test_4x3_corridor",
        code="C-4X3",
        name="4x3 직선 회랑 테스트",
        rows=rows,
        cols=cols,
        tile_grid=grid,
        routes_preview=[],
    )


def test_4x3_patch_full_d4_rotation_and_reflection_invariance():
    """All 8 D4 symmetries (both horizontal 3x4 and rotated vertical 4x3) collapse to one vector."""
    rng = np.random.default_rng(77)
    patch_3x4 = rng.uniform(0.0, 1.0, size=(3, 4, NUM_CHANNELS)).astype(np.float32)
    c0 = canonicalize_patch_4x3_d4(patch_3x4)
    assert c0.shape == (PATCH_4X3_DIM,)

    for k in range(4):
        rot = np.rot90(patch_3x4, k, axes=(0, 1))
        # k=0,2 -> (3, 4, 9), k=1,3 -> (4, 3, 9)
        assert rot.shape[:2] in ((3, 4), (4, 3))
        assert np.allclose(c0, canonicalize_patch_4x3_d4(rot), atol=1e-6)
        assert np.allclose(c0, canonicalize_patch_4x3_d4(np.flip(rot, axis=1)), atol=1e-6)
        assert np.allclose(c0, canonicalize_patch_4x3_d4(np.flip(rot, axis=0)), atol=1e-6)


def test_extract_map_patches_4x3_extracts_both_orientations_and_rot90_equivalence():
    """A 90-degree rotated map produces the exact same multiset of canonical 4x3 patches."""
    layout = _make_straight_corridor_map()
    fps, p4 = extract_map_patches_4x3(layout.tile_grid)
    assert len(fps) == p4.shape[0] and p4.shape[1] == PATCH_4X3_DIM
    # Both horizontal (3, 4) and vertical (4, 3) footprints must be present
    shapes = {(h, w) for (_, _, h, w) in fps}
    assert (3, 4) in shapes
    assert (4, 3) in shapes

    # Rotate the tile grid 90 degrees and verify identical sorted canonical patch multiset!
    rows, cols = layout.rows, layout.cols
    rot_grid: list[list[StageTileCell]] = []
    for nr in range(cols):
        row_cells: list[StageTileCell] = []
        for nc in range(rows):
            orig = layout.tile_grid[nc][cols - 1 - nr]
            row_cells.append(orig.model_copy(update={"row": nr, "col": nc}))
        rot_grid.append(row_cells)

    _, p4_rot = extract_map_patches_4x3(rot_grid)
    assert p4_rot.shape == p4.shape
    rows_a = sorted(tuple(np.round(v, 5)) for v in p4)
    rows_b = sorted(tuple(np.round(v, 5)) for v in p4_rot)
    assert rows_a == rows_b


def test_multiscale_codebook_build_save_load_and_reconstruct(tmp_path: Path):
    """Codebook builds both 3x3 and 4x3 motifs, persists v2 artifacts cleanly, and reconstructs both scales."""
    repo = StageRepository()
    # save=False: the round trip below uses tmp_path, so the committed artifacts stay untouched
    cb = build_pattern_codebook_from_cached_maps(repo, save=False)

    assert cb.has_4x3 is True
    assert cb.k_3x3 >= 8
    assert cb.k_4x3 >= 8
    assert cb.k == cb.k_3x3 + cb.k_4x3
    assert cb.centroids_3x3.shape == (cb.k_3x3, PATCH_DIM)
    assert cb.centroids_4x3.shape == (cb.k_4x3, PATCH_4X3_DIM)
    assert cb.corpus_tfidf.shape[1] == cb.k

    # Verify motif shapes and preview grid dimensions
    for m in cb.motifs[: cb.k_3x3]:
        assert m.patch_shape == (3, 3)
        assert m.scale_label == "3×3"
        assert len(m.preview_grid) == 3 and len(m.preview_grid[0]) == 3
    for m in cb.motifs[cb.k_3x3 :]:
        assert m.patch_shape == PATCH_4X3_SHAPE
        assert m.scale_label == "4×3"
        assert len(m.preview_grid) == 3 and len(m.preview_grid[0]) == 4

    # Save & load roundtrip in an isolated temp path
    npz_p = tmp_path / "cb.npz"
    json_p = tmp_path / "cb.json"
    cb.save(npz_p, json_p)
    meta = json.loads(json_p.read_text(encoding="utf-8"))
    assert meta["schema_version"] == 2
    assert meta["k_3x3"] == cb.k_3x3
    assert meta["k_4x3"] == cb.k_4x3

    reloaded = MapPatternCodebook.load(npz_p, json_p)
    assert reloaded is not None
    assert reloaded.k == cb.k
    assert reloaded.k_3x3 == cb.k_3x3
    assert reloaded.k_4x3 == cb.k_4x3
    assert np.allclose(reloaded.centroids_3x3, cb.centroids_3x3)
    assert np.allclose(reloaded.centroids_4x3, cb.centroids_4x3)

    # Reconstruct synthetic 4x3 corridor map
    layout = _make_straight_corridor_map()
    recon = reloaded.reconstruct_map(layout, top_motifs=10, top_similar_stages=5)
    assert recon.total_patches_3x3 > 0
    assert recon.total_patches_4x3 > 0
    assert recon.total_patches == recon.total_patches_3x3 + recon.total_patches_4x3
    assert recon.fidelity_3x3 > 0.45
    assert recon.fidelity_4x3 > 0.45
    assert recon.reconstruction_fidelity > 0.45
    assert len(recon.patch_assignments_4x3) == recon.total_patches_4x3
    # Both 3x3 and 4x3 motifs should appear among dominant motifs with valid matched cells
    dom_scales = {d.motif.scale_label for d in recon.dominant_motifs}
    assert "3×3" in dom_scales
    assert "4×3" in dom_scales
    for d in recon.dominant_motifs:
        cells = d.matched_cells()
        assert len(cells) >= (12 if d.motif.scale_label == "4×3" else 9)
        for r, c in cells:
            assert 0 <= r < layout.rows and 0 <= c < layout.cols


def test_legacy_v1_codebook_loads_gracefully(tmp_path: Path):
    """A legacy v1 (3x3-only) codebook file still loads cleanly with `has_4x3 == False`."""
    repo = StageRepository()
    cb = get_or_build_pattern_codebook(repo, force_rebuild=False)

    # Write a legacy v1 file (only `centroids`, no `centroids_3x3`/`centroids_4x3`/`patch_shape`)
    npz_v1 = tmp_path / "v1.npz"
    json_v1 = tmp_path / "v1.json"
    k3 = cb.k_3x3
    np.savez_compressed(
        npz_v1,
        centroids=cb.centroids_3x3,
        idf=cb.idf_3x3,
        axis_matrix=cb.axis_matrix[:k3],
        corpus_tfidf=cb.corpus_tfidf[:, :k3],
    )
    meta_v1 = {
        "k": k3,
        "motifs": [
            {
                "motif_id": m.motif_id,
                "name_kr": m.name_kr,
                "description_kr": m.description_kr,
                "tactical_role_hint": m.tactical_role_hint,
                "idf_weight": m.idf_weight,
                "corpus_count": m.corpus_count,
                "preview_grid": m.preview_grid,
            }
            for m in cb.motifs[:k3]
        ],
        "corpus_stage_ids": cb.corpus_stage_ids,
        "corpus_stage_codes": cb.corpus_stage_codes,
        "corpus_stage_names": cb.corpus_stage_names,
    }
    json_v1.write_text(json.dumps(meta_v1, ensure_ascii=False), encoding="utf-8")

    loaded = MapPatternCodebook.load(npz_v1, json_v1)
    assert loaded is not None
    assert loaded.has_4x3 is False
    assert loaded.k == k3
    layout = _make_straight_corridor_map()
    recon = loaded.reconstruct_map(layout)
    assert recon.total_patches_3x3 > 0
    assert recon.total_patches_4x3 == 0
