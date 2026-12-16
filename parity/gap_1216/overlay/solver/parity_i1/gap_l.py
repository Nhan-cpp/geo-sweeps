"""Direction L: Local destroy-and-repack inside individual blocks to shorten block length.

Algorithm (strictly bounded in trials and time; never inserts an entire kit into a hole):
  1. Identify large internal voids inside a block `[0, w] x [0, W]` using a fast rasterized
     Euclidean distance transform (`scipy.ndimage.distance_transform_edt`).
  2. Select a small related group (`2..6` pieces): rightmost frontier pieces defining `w`
     plus pieces bordering the largest internal void. Keep all remaining pieces fixed.
  3. Attempt to repack the removed group strictly left of `w - min_gain` using candidate
     void anchors and left-slide binary search over discrete rigid rotations (`0/90/180/270`
     plus `orig_rot + {0, 180, +-30}`), enforcing exact pairwise distance >= SEP.
  4. Verify full piece counts, proper rotations, `[0, W]` boundary, and unchanged checker
     + margin >= 1.0001 mm before accepting any shortened block.
"""
from __future__ import annotations

import copy
import math
import time
from typing import Any, Callable

import numpy as np
from scipy.ndimage import distance_transform_edt
from shapely import affinity
from shapely.geometry import Point, Polygon, box
from shapely.strtree import STRtree

import parity
import sblocks as sb

L_GRID_STEP_MM = 12.0
L_MAX_TRIALS_PER_BLOCK = 4
L_PER_BLOCK_BUDGET_S = 0.65
L_TOTAL_BUDGET_S = 2.5
L_MIN_GAIN_MM = 0.5


def _item_geom(data: dict[str, Any], item: dict[str, Any]) -> Any:
    return sb.shape_at(data, item)


def _piece_geom_at(data: dict[str, Any], item_id: int, rotation: float, translation: list[float]) -> Any:
    p = data["pieces"][int(item_id)]
    if "radius" in p:
        return Point(float(translation[0]), float(translation[1])).buffer(float(p["radius"]), quad_segs=16)
    pts = parity.core.transform(p["vertices"], float(rotation), translation)
    return Polygon(pts)


def find_block_voids(
    geoms: list[Any],
    block_w: float,
    strip_h: float,
    grid_step: float = L_GRID_STEP_MM,
    top_k: int = 8,
) -> list[tuple[float, float, float]]:
    """Return top_k largest internal void centers as (radius_mm, cx, cy) inside [0, block_w] x [0, strip_h]."""
    if block_w <= grid_step or strip_h <= grid_step or not geoms:
        return []
    nx = max(4, min(260, int(math.ceil(block_w / grid_step))))
    ny = max(4, min(160, int(math.ceil(strip_h / grid_step))))
    dx = block_w / nx
    dy = strip_h / ny

    occ = np.zeros((ny, nx), dtype=bool)
    # Mark occupied cells conservatively via polygon bounding-box + centroid/sample check
    for g in geoms:
        x0, y0, x1, y1 = g.bounds
        ix0 = max(0, int(math.floor(x0 / dx)))
        ix1 = min(nx - 1, int(math.floor(x1 / dx)))
        iy0 = max(0, int(math.floor(y0 / dy)))
        iy1 = min(ny - 1, int(math.floor(y1 / dy)))
        if ix1 < ix0 or iy1 < iy0:
            continue
        # Fast exact check for cells inside piece bbox
        for iy in range(iy0, iy1 + 1):
            cy = (iy + 0.5) * dy
            for ix in range(ix0, ix1 + 1):
                if occ[iy, ix]:
                    continue
                cx = (ix + 0.5) * dx
                if g.contains(Point(cx, cy)):
                    occ[iy, ix] = True

    free = ~occ
    if not np.any(free):
        return []
    # Distance to nearest occupied cell OR top/bottom sheet wall
    padded = np.pad(free, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    dist = distance_transform_edt(padded, sampling=(dy, dx))[1:-1, 1:-1]

    # Pick well-separated local maxima in the interior (x <= 0.96 * block_w)
    max_ix = max(1, int(0.96 * nx))
    work_dist = dist.copy()
    work_dist[:, max_ix:] = 0.0

    voids: list[tuple[float, float, float]] = []
    min_sep_cells = max(2, int(round(40.0 / max(dx, dy))))
    for _ in range(top_k):
        flat_idx = int(np.argmax(work_dist))
        iy, ix = divmod(flat_idx, nx)
        rad = float(work_dist[iy, ix])
        if rad < max(dx, dy) * 0.75:
            break
        voids.append((rad, (ix + 0.5) * dx, (iy + 0.5) * dy))
        y_lo, y_hi = max(0, iy - min_sep_cells), min(ny, iy + min_sep_cells + 1)
        x_lo, x_hi = max(0, ix - min_sep_cells), min(nx, ix + min_sep_cells + 1)
        work_dist[y_lo:y_hi, x_lo:x_hi] = 0.0
    return voids


def select_destroy_group(
    geoms: list[Any],
    block_w: float,
    void_center: tuple[float, float],
    max_group: int = 5,
) -> list[int]:
    """Choose a small related group: rightmost frontier pieces + pieces adjacent to the target void."""
    n = len(geoms)
    if n < 2:
        return []
    cap = min(max_group, max(2, n - 1))
    bounds = [g.bounds for g in geoms]
    # 1. Rightmost frontier pieces (defining block_w)
    by_right = sorted(range(n), key=lambda i: -bounds[i][2])
    group: list[int] = [by_right[0]]
    for idx in by_right[1:]:
        if len(group) >= max(2, cap - 2):
            break
        if bounds[idx][2] >= block_w - max(25.0, 0.06 * block_w):
            group.append(idx)

    # 2. Pieces closest to the target void center
    vpt = Point(void_center[0], void_center[1])
    by_void = sorted(range(n), key=lambda i: geoms[i].distance(vpt))
    for idx in by_void:
        if len(group) >= cap:
            break
        if idx not in group:
            group.append(idx)

    return group[:cap]


def _min_distance_to_set(cand_geom: Any, fixed_geoms: list[Any], tree: STRtree | None, query_pad: float) -> float:
    if not fixed_geoms:
        return math.inf
    x0, y0, x1, y1 = cand_geom.bounds
    if tree is not None:
        idxs = tree.query(box(x0 - query_pad, y0 - query_pad, x1 + query_pad, y1 + query_pad))
    else:
        idxs = range(len(fixed_geoms))
    best_d = math.inf
    for j in idxs:
        d = float(cand_geom.distance(fixed_geoms[int(j)]))
        if d < best_d:
            best_d = d
            if best_d == 0.0:
                return 0.0
    return best_d


def _find_best_placement_for_piece(
    data: dict[str, Any],
    orig_item: dict[str, Any],
    fixed_geoms: list[Any],
    target_max_x: float,
    strip_h: float,
    sep: float,
    anchor_ys: list[float],
    anchor_pts: list[tuple[float, float]],
    deadline: float,
) -> tuple[dict[str, Any] | None, Any | None]:
    """Find a valid rigid placement for one piece minimizing max_x <= target_max_x."""
    iid = int(orig_item["item_id"])
    p = data["pieces"][iid]
    is_circle = "radius" in p
    orig_rot = float(orig_item["transformation"]["rotation"])

    if is_circle:
        rotations = [0.0]
        base_r = float(p["radius"])
        base_shapes = [(0.0, Point(0.0, 0.0).buffer(base_r, quad_segs=16), -base_r, -base_r, base_r, base_r)]
    else:
        raw_rots = [
            orig_rot % 360.0,
            (orig_rot + 180.0) % 360.0,
            0.0,
            90.0,
            180.0,
            270.0,
            (orig_rot + 30.0) % 360.0,
            (orig_rot - 30.0) % 360.0,
        ]
        rotations = []
        for r in raw_rots:
            if not any(abs(((r - rr + 180.0) % 360.0) - 180.0) < 1e-3 for rr in rotations):
                rotations.append(r)
        base_shapes = []
        verts = np.asarray(p["vertices"], dtype=float)
        for r in rotations:
            pts = parity.core.transform(verts, r, (0.0, 0.0))
            poly = Polygon(pts)
            x0, y0, x1, y1 = poly.bounds
            if (y1 - y0) <= strip_h + 1e-6 and (x1 - x0) <= target_max_x + 1e-6:
                base_shapes.append((r, poly, float(x0), float(y0), float(x1), float(y1)))

    if not base_shapes:
        return None, None

    tree = STRtree(fixed_geoms) if fixed_geoms else None
    qpad = sep + 0.5
    best_max_x = target_max_x + 1e-6
    best_item: dict[str, Any] | None = None
    best_geom: Any | None = None

    for rot, base_geom, bx0, by0, bx1, by1 in base_shapes:
        if time.perf_counter() >= deadline:
            break
        pw = bx1 - bx0
        ph = by1 - by0
        if pw > best_max_x + 1e-6 or ph > strip_h + 1e-6:
            continue

        # 1. Try direct void centers first (fast hit when piece fits inside a void!)
        for vx, vy in anchor_pts:
            if time.perf_counter() >= deadline:
                break
            tx = vx - 0.5 * (bx0 + bx1)
            ty = vy - 0.5 * (by0 + by1)
            tx = max(-bx0, min(best_max_x - bx1, tx))
            ty = max(-by0, min(strip_h - by1, ty))
            if tx + bx1 > best_max_x + 1e-6 or tx + bx0 < -1e-6:
                continue
            cand_g = affinity.translate(base_geom, xoff=tx, yoff=ty)
            if _min_distance_to_set(cand_g, fixed_geoms, tree, qpad) >= sep:
                # Slide left with binary search from tx down to -bx0
                lo_x, hi_x = -bx0, tx
                for _ in range(10):
                    mid = 0.5 * (lo_x + hi_x)
                    mg = affinity.translate(base_geom, xoff=mid, yoff=ty)
                    if _min_distance_to_set(mg, fixed_geoms, tree, qpad) >= sep:
                        hi_x = mid
                    else:
                        lo_x = mid
                cur_max_x = hi_x + bx1
                if cur_max_x < best_max_x - 1e-4:
                    best_max_x = cur_max_x
                    best_geom = affinity.translate(base_geom, xoff=hi_x, yoff=ty)
                    best_item = {
                        "item_id": iid,
                        "transformation": {"rotation": float(rot), "translation": [float(hi_x), float(ty)]},
                    }

        # 2. Scan a few y-levels from left to right looking for leftmost valid x < best_max_x - pw
        for y_target in anchor_ys:
            if time.perf_counter() >= deadline:
                break
            ty = max(-by0, min(strip_h - by1, y_target - 0.5 * (by0 + by1)))
            max_tx = best_max_x - bx1
            if max_tx < -bx0 - 1e-6:
                continue
            # Coarse sweep along x
            n_steps = 10
            xs = np.linspace(-bx0, max_tx, n_steps)
            for x_try in xs:
                if float(x_try) + bx1 >= best_max_x:
                    break
                cg = affinity.translate(base_geom, xoff=float(x_try), yoff=ty)
                if _min_distance_to_set(cg, fixed_geoms, tree, qpad) >= sep:
                    # Refine left
                    lo_x = max(-bx0, float(x_try) - (max_tx + bx0) / max(1, n_steps - 1))
                    hi_x = float(x_try)
                    for _ in range(8):
                        mid = 0.5 * (lo_x + hi_x)
                        mg = affinity.translate(base_geom, xoff=mid, yoff=ty)
                        if _min_distance_to_set(mg, fixed_geoms, tree, qpad) >= sep:
                            hi_x = mid
                        else:
                            lo_x = mid
                    cur_max_x = hi_x + bx1
                    if cur_max_x < best_max_x - 1e-4:
                        best_max_x = cur_max_x
                        best_geom = affinity.translate(base_geom, xoff=hi_x, yoff=ty)
                        best_item = {
                            "item_id": iid,
                            "transformation": {"rotation": float(rot), "translation": [float(hi_x), float(ty)]},
                        }
                    break

    return best_item, best_geom


def shorten_block_local(
    data: dict[str, Any],
    block: dict[str, Any],
    validate_fn: Callable,
    max_trials: int = L_MAX_TRIALS_PER_BLOCK,
    budget_s: float = L_PER_BLOCK_BUDGET_S,
    min_gain_mm: float = L_MIN_GAIN_MM,
    sep: float = parity.SEP,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Try local destroy-and-repack on one block; return (best_valid_block, stats)."""
    t0 = time.perf_counter()
    deadline = t0 + float(budget_s)
    orig_w = float(block["length"])
    strip_h = float(data["W"])
    k = int(block["k"])
    items = block.get("items") or []

    stats: dict[str, Any] = {
        "k": k,
        "before_len": round(orig_w, 3),
        "after_len": round(orig_w, 3),
        "improved": False,
        "trials": 0,
        "voids_found": 0,
    }
    if len(items) < 2 or orig_w <= 0.0:
        return block, stats

    best_block = block
    best_w = orig_w
    geoms = [_item_geom(data, it) for it in items]
    voids = find_block_voids(geoms, orig_w, strip_h, top_k=max(6, max_trials * 2))
    stats["voids_found"] = len(voids)
    if not voids:
        stats["elapsed_s"] = round(time.perf_counter() - t0, 3)
        return block, stats

    anchor_pts = [(cx, cy) for (_, cx, cy) in voids[:6]]
    anchor_ys = [0.0, strip_h] + [cy for (_, _, cy) in voids[:4]]
    # Deduplicate y levels within 15 mm
    uniq_ys: list[float] = []
    for y in anchor_ys:
        if not any(abs(y - uy) < 15.0 for uy in uniq_ys):
            uniq_ys.append(float(y))

    for trial in range(min(max_trials, len(voids))):
        if time.perf_counter() >= deadline:
            break
        stats["trials"] += 1
        _, vx, vy = voids[trial]
        group = select_destroy_group(geoms, best_w, (vx, vy), max_group=5)
        if len(group) < 2:
            continue
        group_set = set(group)
        fixed_items = [copy.deepcopy(items[i]) for i in range(len(items)) if i not in group_set]
        fixed_geoms = [geoms[i] for i in range(len(items)) if i not in group_set]

        # Order removed pieces largest-area first (alternate reverse on odd trials)
        ordered_group = sorted(group, key=lambda i: -float(geoms[i].area))
        if trial % 2 == 1 and len(ordered_group) >= 2:
            ordered_group[0], ordered_group[1] = ordered_group[1], ordered_group[0]

        target_w = best_w - min_gain_mm
        cur_items = list(fixed_items)
        cur_geoms = list(fixed_geoms)
        all_placed = True
        for idx in ordered_group:
            if time.perf_counter() >= deadline:
                all_placed = False
                break
            placed_it, placed_g = _find_best_placement_for_piece(
                data,
                items[idx],
                cur_geoms,
                target_max_x=target_w,
                strip_h=strip_h,
                sep=sep,
                anchor_ys=uniq_ys,
                anchor_pts=anchor_pts,
                deadline=deadline,
            )
            if placed_it is None or placed_g is None:
                all_placed = False
                break
            cur_items.append(placed_it)
            cur_geoms.append(placed_g)

        if not all_placed or len(cur_items) != len(items):
            continue

        # Verify exact piece multiset before full checker validation
        orig_ids = sorted(int(it["item_id"]) for it in items)
        new_ids = sorted(int(it["item_id"]) for it in cur_items)
        if orig_ids != new_ids:
            continue

        cand_max_x = max(float(g.bounds[2]) for g in cur_geoms)
        if cand_max_x >= best_w - min_gain_mm:
            continue

        res = {
            "name": "kit",
            "min_item_separation": float(sep),
            "strip_height": strip_h,
            "solution": {"strip_width": float(cand_max_x), "layout": {"placed_items": cur_items}},
        }
        cand_blk, _ = validate_fn(data, k, res)
        if cand_blk is not None and float(cand_blk["length"]) < best_w - min_gain_mm:
            best_block = cand_blk
            best_w = float(cand_blk["length"])
            items = best_block["items"]
            geoms = [_item_geom(data, it) for it in items]
            stats["improved"] = True
            stats["after_len"] = round(best_w, 3)

    stats["saved_mm"] = round(orig_w - best_w, 3)
    stats["elapsed_s"] = round(time.perf_counter() - t0, 3)
    return best_block, stats


def refine_blocks_local(
    data: dict[str, Any],
    blocks_by_k: dict[int, dict[str, Any]],
    validate_fn: Callable,
    work_deadline: float,
    total_budget_s: float = L_TOTAL_BUDGET_S,
    pool_by_k: dict[int, list[dict[str, Any]]] | None = None,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Run bounded local destroy-and-repack across C1 blocks (and optionally add to B's pool)."""
    t0 = time.perf_counter()
    rem = float(work_deadline) - t0
    if rem < 3.0 or not blocks_by_k:
        return blocks_by_k, {"ran": False, "reason": "insufficient_time_or_blocks"}

    l_deadline = min(float(work_deadline) - 2.0, t0 + float(total_budget_s))
    out_by_k = dict(blocks_by_k)
    per_block_logs: list[dict[str, Any]] = []
    # Prioritize largest / densest k first
    order_ks = sorted(out_by_k.keys(), key=lambda k: -(float(k) / max(1e-6, float(out_by_k[k]["length"]))))

    improved_count = 0
    total_saved = 0.0
    for idx, k in enumerate(order_ks):
        left = l_deadline - time.perf_counter()
        if left < 0.15:
            break
        slot = min(L_PER_BLOCK_BUDGET_S, left / max(1, len(order_ks) - idx))
        new_blk, st_blk = shorten_block_local(
            data, out_by_k[k], validate_fn=validate_fn, budget_s=slot
        )
        per_block_logs.append(st_blk)
        if st_blk.get("improved"):
            improved_count += 1
            total_saved += float(st_blk.get("saved_mm", 0.0))
            out_by_k[k] = new_blk
            if pool_by_k is not None:
                pool_by_k.setdefault(k, []).append(new_blk)

    return out_by_k, {
        "ran": True,
        "blocks_tried": len(per_block_logs),
        "blocks_improved": improved_count,
        "total_saved_mm": round(total_saved, 3),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "details": per_block_logs,
    }
