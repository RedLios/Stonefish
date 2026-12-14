"""Pure geometry helpers shared by the GUI and the headless core (no Qt imports)."""

from __future__ import annotations

from src.sim.stage import StageRoutePreview

DIR_VECTORS: tuple[tuple[float, float], ...] = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))


def route_passes_cell(route: StageRoutePreview, col: int, row: int) -> bool:
    """Return True if a route polyline vertex or orthogonal/diagonal lattice segment passes through `(col, row)`."""
    pts = route.points
    if not pts:
        return False
    for px, py in pts:
        if px == col and py == row:
            return True
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        if x1 == x2 == col and min(y1, y2) <= row <= max(y1, y2):
            return True
        if y1 == y2 == row and min(x1, x2) <= col <= max(x1, x2):
            return True
        # Exact 45-degree diagonal lattice segment (from Arknights allowDiagonalMove pathfinding)
        dx, dy = x2 - x1, y2 - y1
        if abs(dx) == abs(dy) and dx != 0:
            if min(x1, x2) <= col <= max(x1, x2) and min(y1, y2) <= row <= max(y1, y2):
                if (col - x1) * dy == (row - y1) * dx:
                    return True
    return False
