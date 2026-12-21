use crate::types::{DamageType, BLOCK_ENGAGE_RADIUS, BLOCK_STOP_OFFSET};

pub const SHIFT_DIR_VECTORS: [(f64, f64); 4] = [
    (1.0, 0.0),  // 0: RIGHT (+col)
    (0.0, 1.0),  // 1: DOWN (+row)
    (-1.0, 0.0), // 2: LEFT (-col)
    (0.0, -1.0), // 3: UP (-row)
];

/// Final Force (-2..=+3) -> (push_dist, push_v0, push_duration)
#[inline]
pub fn shift_push_params(ff: i32) -> (f64, f64, f64) {
    match ff.clamp(-2, 3) {
        -2 => (0.102, 1.00, 0.20),
        -1 => (0.406, 2.00, 0.41),
        0 => (1.633, 4.00, 0.82),
        1 => (2.066, 4.50, 0.92),
        2 => (2.866, 5.30, 1.08),
        _ => (3.433, 5.80, 1.18),
    }
}

/// Final Force (-2..=+3) -> (pull_max_dist, pull_speed, min_dur)
#[inline]
pub fn shift_pull_params(ff: i32) -> (f64, f64, f64) {
    match ff.clamp(-2, 3) {
        -2 => (0.03, 0.30, 0.20),
        -1 => (0.35, 1.00, 0.40),
        0 => (99.0, 2.60, 0.25),
        1 => (99.0, 3.40, 0.25),
        2 => (99.0, 4.40, 0.25),
        _ => (99.0, 5.40, 0.25),
    }
}

#[inline]
pub fn calc_damage(atk: f64, dmg_type: DamageType, target_def: f64, target_res: f64) -> f64 {
    match dmg_type {
        DamageType::True => atk.max(0.0),
        DamageType::Arts => {
            let res_clamped = target_res.clamp(0.0, 95.0);
            (atk * (1.0 - res_clamped / 100.0)).max(atk * 0.05)
        }
        DamageType::Physical | DamageType::Heal => (atk - target_def.max(0.0)).max(atk * 0.05),
    }
}

#[inline]
pub fn enemy_tile_rc(row: f64, col: f64) -> (i32, i32) {
    ((row + 0.5).floor() as i32, (col + 0.5).floor() as i32)
}

#[inline]
pub fn segment_circle_entry(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    cx: f64,
    cy: f64,
) -> Option<(f64, f64, f64)> {
    let radius = BLOCK_ENGAGE_RADIUS;
    let stop_offset = BLOCK_STOP_OFFSET;
    let sx = x0 - cx;
    let sy = y0 - cy;
    let vx = x1 - x0;
    let vy = y1 - y0;
    let d0_sq = sx * sx + sy * sy;
    let r_sq = radius * radius;

    if d0_sq <= r_sq + 1e-9 {
        let d0 = d0_sq.sqrt();
        if d0 > 1e-4 {
            return Some((0.0, cx + (sx / d0) * stop_offset, cy + (sy / d0) * stop_offset));
        }
        let vlen = vx.hypot(vy);
        if vlen > 1e-6 {
            return Some((0.0, cx - (vx / vlen) * stop_offset, cy - (vy / vlen) * stop_offset));
        }
        return Some((0.0, cx, cy));
    }

    let a_q = vx * vx + vy * vy;
    if a_q <= 1e-12 {
        return None;
    }
    let b_q = 2.0 * (sx * vx + sy * vy);
    let c_q = d0_sq - r_sq;
    let disc = b_q * b_q - 4.0 * a_q * c_q;
    if disc < 0.0 {
        return None;
    }
    let u = (-b_q - disc.sqrt()) / (2.0 * a_q);
    if (0.0..=1.0).contains(&u) {
        let mut hx = x0 + u * vx;
        let mut hy = y0 + u * vy;
        let rx = hx - cx;
        let ry = hy - cy;
        let rlen = rx.hypot(ry);
        if rlen > 1e-6 {
            hx = cx + (rx / rlen) * stop_offset;
            hy = cy + (ry / rlen) * stop_offset;
        }
        return Some((u, hx, hy));
    }
    None
}
