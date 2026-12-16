"""Parity I1 solver: parity.py + 4 individually toggleable changes (I1a, I1b, I1c, I1d) + ROBUST1 fixes.

Does NOT modify parity.py, checker/, or safety.py.

Flags (all ON by default, individually toggleable via kwargs or CLI --[no-]i1a..d):
- I1a: STEP3 tuned Sparrow parameters (e2e26/tune_configs/selected.json) applied ONLY to C1 block building.
- I1b: Pad strip_height = W + 2*sep (and warm items by +sep) during C1 block building, unpad by -sep on readback,
       verify all pieces lie within [0, W] via unchanged checker + margin >= 1.0001 mm.
- I1c: Full-budget utilization targeting ~105s wall (internal_budget <= 107s, C3 cap 103s, hard cap 107s),
       giving all extra seconds to C3 compression while preserving early atomic output writes.
- I1d: New C3 compression using the Part A winner (V2p-s1005: compress-only -e 0, pad_warm, min_item_separation=1.005,
       micro-jitter when gap < 1.0001 mm), keeping excess <= 2% trigger and using all remaining time.

ROBUST1 additions:
- Part A: C1 rejection reason logging, outer-proxy retry when C1 r1 produces no blocks (>= 25s left),
          and legacy solver_v2 fallback when still no blocks (or < 25s left).
- Part B: crash-proof main()/C2/C3 + safe SIGINT fallback on Windows, fast unplaceable check,
          W > L axis swap with original-input validation, early exit at upper bound U,
          cgroup/affinity CPU core detection (--threads override), and Sparrow binary self-check.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from typing import Any, Callable

import numpy as np
from shapely import affinity
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient as orient_polygon
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))
import gap_b  # noqa: E402
import gap_e  # noqa: E402
import gap_l  # noqa: E402
import gap_t  # noqa: E402
import parity  # noqa: E402
import safety  # noqa: E402
import sblocks as sb  # noqa: E402
import sparrow_tile as st  # noqa: E402
import sparrow_warm as sw  # noqa: E402

core, judge = sw.core, sw.judge

SEP = parity.SEP
SHRINK = parity.SHRINK
C3_MAX_EXCESS = parity.C3_MAX_EXCESS
C3_MIN_SECONDS = parity.C3_MIN_SECONDS
C3_N2_MIN_SECONDS = parity.C3_N2_MIN_SECONDS
DEFAULT_C1_MODE = parity.DEFAULT_C1_MODE
I1D_SEP = 1.005
C3_HARD_END_S = 103.0
C3_MIN_RUN_S = 5.0
FINAL_HARD_END_S = 107.0
PROXY_DEFAULT_DELTA = 0.25
PROXY_MIN_REMAINING_S = 25.0
PROXY_RESERVE_S = 20.0
SMALLKIT_TOTAL_PIECES_THRESHOLD = 1800  # U * npk >= 1800 with U >= 50 (BTC790 max is 1428, U <= 44)
SMALLKIT_MIN_U_FOR_TOTAL = 50
SMALLKIT_TINY_KIT_MIN_U = 64  # or U >= 64 with U * npk >= 400 and default 4 * npk < 32
SMALLKIT_TINY_KIT_MIN_PIECES = 400
SMALLKIT_TARGET_PIECES: tuple[int, ...] = (32, 64, 96, 160)
SMALLKIT_PAIR_SEP = max(SEP + 0.005, 1.026)
SMALLKIT_PAIR_BUDGET_S = 4.0

# Exact STEP3 selected parameter set (e2e26/tune_configs/selected.json, sha256 d392e806...)
STEP3_TUNE_PARAMS: dict[str, int | float] = {
    "expl_patience": 200,
    "expl_strikes": 3,
    "expl_samples": 50,
    "expl_focused": 45,
    "expl_descents": 3,
    "cmpr_patience": 45,
    "cmpr_strikes": 5,
    "cmpr_samples": 50,
    "cmpr_focused": 25,
    "cmpr_descents": 3,
    "shrink_step": 0.001,
    "cmpr_shrink_max": 0.00188030155,
    "cmpr_shrink_min": 1e-05,
    "pool_stddev": 0.25,
    "large_cutoff": 0.75,
    "poles0": 64,
    "poles1": 16,
    "poles2": 8,
    "pole_area": 0.5,
    "proxy_epsilon": 0.005,
    "gls_max_inc": 1.60227785,
    "gls_min_inc": 1.1149717,
    "gls_decay": 0.95,
}


def _sparrow_exe(for_grow: bool = False) -> str:
    if for_grow:
        for env_key in ("SPARROW_I1_EXE", "SPARROW_PARITY_EXE", "SPARROW_GROW_EXE", "SPARROW_BLOCK_EXE"):
            val = os.environ.get(env_key)
            if val and Path(val).exists():
                return val
    else:
        for env_key in ("SPARROW_I1_EXE", "SPARROW_PARITY_EXE", "SPARROW_BLOCK_EXE", "SPARROW_GROW_EXE"):
            val = os.environ.get(env_key)
            if val and Path(val).exists():
                return val
    return str(ROOT / "bin" / "sparrow_i1")


# ---------------------------------------------------------------------------
# ROBUST1 Part B helpers: core detection (B5), binary self-check (B6),
# piece-fit precheck (B2), and W > L axis rotation (B3)
# ---------------------------------------------------------------------------

def detect_available_cpus(cgroup_cpu_max_path: str | Path = "/sys/fs/cgroup/cpu.max") -> int:
    """Detect usable CPU count via sched_getaffinity (or cpu_count), bounded by cgroup cpu.max if readable."""
    avail: int | None = None
    if hasattr(os, "sched_getaffinity"):
        try:
            avail = len(os.sched_getaffinity(0))
        except OSError:
            avail = None
    if not avail or avail < 1:
        avail = os.cpu_count() or 1

    try:
        p = Path(cgroup_cpu_max_path)
        if p.is_file():
            parts = p.read_text(encoding="utf-8").strip().split()
            if len(parts) >= 2 and parts[0] != "max":
                quota = int(parts[0])
                period = int(parts[1])
                if quota > 0 and period > 0:
                    cg_cpus = max(1, quota // period)
                    avail = min(avail, cg_cpus)
    except (OSError, ValueError):
        pass

    return max(1, int(avail))


def resolve_workers(
    threads: int | None = None,
    cgroup_cpu_max_path: str | Path = "/sys/fs/cgroup/cpu.max",
) -> int:
    """Resolve Sparrow/legacy worker count: explicit --threads wins; otherwise max(1, min(3, available_cpus))."""
    if threads is not None:
        return max(1, int(threads))
    return max(1, min(3, detect_available_cpus(cgroup_cpu_max_path)))


def check_sparrow_binary(exe: str | None = None, timeout: float = 3.0) -> tuple[bool, str]:
    """Quick startup self-check of the Sparrow binary (`--help`, timeout 3s)."""
    target = exe or _sparrow_exe(for_grow=False)
    if not target or not Path(target).exists():
        return False, f"binary_not_found:{target}"
    try:
        proc = subprocess.run(
            [target, "--help"],
            capture_output=True,
            text=True,
            timeout=float(timeout),
        )
        if proc.returncode == 0:
            return True, "ok"
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = detail[0][:160] if detail else f"rc={proc.returncode}"
        return False, f"rc={proc.returncode}:{msg}"
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return False, f"{type(exc).__name__}:{exc}"


def piece_fits_sheet(piece: dict[str, Any], L: float, W: float, tol: float = 1e-6) -> bool:
    """Return True iff piece fits inside L x W at some integer rotation in 0..179 deg (step 1 deg)."""
    if "radius" in piece:
        return 2.0 * float(piece["radius"]) <= min(float(L), float(W)) + tol
    verts = np.asarray(piece["vertices"], dtype=float)
    if verts.ndim != 2 or verts.shape[0] < 3:
        return False
    angles = np.deg2rad(np.arange(180, dtype=float))
    c = np.cos(angles)
    s = np.sin(angles)
    xs = np.outer(c, verts[:, 0]) - np.outer(s, verts[:, 1])
    ys = np.outer(s, verts[:, 0]) + np.outer(c, verts[:, 1])
    widths = xs.max(axis=1) - xs.min(axis=1)
    heights = ys.max(axis=1) - ys.min(axis=1)
    return bool(np.any((widths <= float(L) + tol) & (heights <= float(W) + tol)))


def all_pieces_fit_sheet(data: dict[str, Any]) -> tuple[bool, list[str]]:
    """Check every piece type in data fits sheet L x W; return (all_fit, unplaceable_ids)."""
    L = float(data["L"])
    W = float(data["W"])
    bad: list[str] = []
    for p in data.get("pieces", []):
        if not piece_fits_sheet(p, L, W):
            bad.append(str(p.get("id", "?")))
    return len(bad) == 0, bad


def rotate_instance_w_gt_l(data: dict[str, Any]) -> dict[str, Any]:
    """Map [0, L] x [0, W] -> [0, W] x [0, L] via proper -90 deg rotation (preserves CCW & rigid geometry)."""
    out = copy.deepcopy(data)
    out["L"] = data["W"]
    out["W"] = data["L"]
    for p in out.get("pieces", []):
        if "vertices" in p:
            # Proper -90 deg rotation: (x, y) -> (y, -x), det = +1, CCW preserved
            p["vertices"] = [[float(y), -float(x)] for x, y in p["vertices"]]
    return out


def unrotate_output_w_gt_l(output: dict[str, Any], orig_L: float) -> dict[str, Any]:
    """Inverse proper +90 deg map from [0, W] x [0, L] back to [0, L] x [0, W]: (u, v) -> (orig_L - v, u)."""
    L = float(orig_L)
    out = copy.deepcopy(output)
    for pl in out.get("placements", []):
        if "center" in pl:
            u, v = float(pl["center"][0]), float(pl["center"][1])
            pl["center"] = [L - v, u]
        elif "vertices" in pl:
            pl["vertices"] = [[L - float(v), float(u)] for u, v in pl["vertices"]]
    return out


def rotate_output_w_gt_l(output: dict[str, Any], orig_L: float) -> dict[str, Any]:
    """Forward proper -90 deg map from [0, L] x [0, W] to [0, W] x [0, L]: (x, y) -> (y, orig_L - x)."""
    L = float(orig_L)
    out = copy.deepcopy(output)
    for pl in out.get("placements", []):
        if "center" in pl:
            x, y = float(pl["center"][0]), float(pl["center"][1])
            pl["center"] = [y, L - x]
        elif "vertices" in pl:
            pl["vertices"] = [[float(y), L - float(x)] for x, y in pl["vertices"]]
    return out


# ---------------------------------------------------------------------------
# ROBUST1 Part A2 helper: outer-containment polygon proxy for Sparrow
# ---------------------------------------------------------------------------

def build_outer_proxy_polygon(
    vertices: list[list[float]],
    delta: float = PROXY_DEFAULT_DELTA,
    max_attempts: int = 4,
) -> tuple[list[list[float]], float, float]:
    """Build a simplified CCW outer-proxy polygon containing the original polygon.

    Uses buffer(d) then Douglas-Peucker simplify(tol < d). Verifies proxy.contains(orig),
    increasing d if containment fails. Returns (ccw_vertices, d_used, min_clearance_mm).
    """
    orig = Polygon(vertices)
    d = float(delta)
    for _ in range(max_attempts):
        tol = 0.9 * d  # strictly < d
        buf = orig.buffer(d, join_style=2, mitre_limit=10.0)
        if not isinstance(buf, Polygon):
            buf = buf.convex_hull
        simp = buf.simplify(tol, preserve_topology=True)
        if isinstance(simp, Polygon) and simp.interiors:
            simp = Polygon(simp.exterior)
        if isinstance(simp, Polygon) and simp.is_valid and simp.contains(orig):
            simp = orient_polygon(simp, sign=1.0)
            coords = [[float(x), float(y)] for x, y in list(simp.exterior.coords)[:-1]]
            min_clr = float(simp.exterior.distance(orig))
            if len(coords) >= 3:
                return coords, d, min_clr
        d *= 1.5
    # Guaranteed safe fallback: unsimplified mitre buffer(d)
    buf = orig.buffer(d, join_style=2, mitre_limit=10.0)
    if not isinstance(buf, Polygon):
        buf = buf.convex_hull
    if buf.interiors:
        buf = Polygon(buf.exterior)
    buf = orient_polygon(buf, sign=1.0)
    coords = [[float(x), float(y)] for x, y in list(buf.exterior.coords)[:-1]]
    min_clr = float(buf.exterior.distance(orig))
    return coords, d, min_clr


def build_proxy_instance_doc(
    data: dict[str, Any],
    k: int,
    delta: float = PROXY_DEFAULT_DELTA,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a Sparrow instance_doc where polygons are replaced by outer proxies and circles inflated by delta.

    Sets min_item_separation = max(1.02 - 2*delta, 1.02 - 2*min_clearance) so that valid proxy
    layouts maintain >= 1.02 mm true clearance between original shapes.
    """
    items = []
    min_clearance = float(delta)
    max_delta_used = float(delta)
    orig_verts_total = 0
    proxy_verts_total = 0

    for idx, p in enumerate(data["pieces"]):
        if "radius" in p:
            rot: dict[str, Any] = {"mode": "discrete", "angles": [0.0]}
            r_proxy = float(p["radius"]) + float(delta)
            pts = core.shape_polygon({"radius": r_proxy})
            shape_pts = [list(map(float, v)) for v in pts]
            # Approximate inscribed polygon chord error vs true circle of radius r
            orig_c = Point(0.0, 0.0).buffer(float(p["radius"]), quad_segs=32)
            p_poly = Polygon(shape_pts)
            clr = float(p_poly.exterior.distance(orig_c)) if p_poly.contains(orig_c) else 0.0
            min_clearance = min(min_clearance, clr)
        else:
            if sw.ROT_STEP:
                rot = {"mode": "stepped", "step": float(sw.ROT_STEP)}
            else:
                rot = {"mode": "continuous"}
            orig_verts_total += len(p["vertices"])
            shape_pts, d_used, clr = build_outer_proxy_polygon(p["vertices"], delta=delta)
            proxy_verts_total += len(shape_pts)
            max_delta_used = max(max_delta_used, d_used)
            min_clearance = min(min_clearance, clr)

        items.append(
            dict(
                id=idx,
                orientation={"rotation": rot},
                shape={"type": "simple_polygon", "data": shape_pts},
                min_quality=None,
                demand=int(k) * int(p["quantity"]),
            )
        )

    base_sep = max(0.02, 1.02 - 2.0 * float(delta))
    safe_sep = max(base_sep, 1.02 - 2.0 * max(0.0, min_clearance))
    doc = dict(
        name="kit",
        min_item_separation=float(safe_sep),
        items=items,
        strip_height=float(data["W"]),
    )
    info = {
        "delta": float(delta),
        "max_delta_used": round(max_delta_used, 4),
        "min_clearance_mm": round(min_clearance, 4),
        "min_item_separation": round(safe_sep, 4),
        "orig_verts_total": orig_verts_total,
        "proxy_verts_total": proxy_verts_total,
    }
    return doc, info


# ---------------------------------------------------------------------------
# I1b & I1d padding / unpadding helpers (pure geometry, no Sparrow call)
# ---------------------------------------------------------------------------

def pad_doc_warm(doc: dict[str, Any], sep: float) -> dict[str, Any]:
    """Expand strip_height by +2*sep and (if solution exists) shift items by (+sep, +sep) and strip_width by +2*sep."""
    out = copy.deepcopy(doc)
    s = float(sep)
    if "strip_height" in out:
        out["strip_height"] = float(out["strip_height"]) + 2.0 * s
    sol = out.get("solution")
    if isinstance(sol, dict):
        if "strip_width" in sol:
            sol["strip_width"] = float(sol["strip_width"]) + 2.0 * s
        layout = sol.get("layout")
        if isinstance(layout, dict) and isinstance(layout.get("placed_items"), list):
            for item in layout["placed_items"]:
                tr = item["transformation"]["translation"]
                tr[0] = float(tr[0]) + s
                tr[1] = float(tr[1]) + s
    return out


def unpad_placed_items(placed_items: list[dict[str, Any]], sep: float) -> list[dict[str, Any]]:
    """Inverse of pad_doc_warm on placed_items: shift every item translation by (-sep, -sep)."""
    s = float(sep)
    out = []
    for item in placed_items:
        it2 = copy.deepcopy(item)
        tr = it2["transformation"]["translation"]
        tr[0] = float(tr[0]) - s
        tr[1] = float(tr[1]) - s
        out.append(it2)
    return out


def unpad_sparrow_result(res: dict[str, Any] | None, strip_h: float, sep: float) -> dict[str, Any] | None:
    """Shift a padded Sparrow result back by (-sep, -sep) and restore real strip_height = W."""
    if res is None or "solution" not in res:
        return None
    out = copy.deepcopy(res)
    out["strip_height"] = float(strip_h)
    sol = out["solution"]
    if "strip_width" in sol:
        sol["strip_width"] = max(0.0, float(sol["strip_width"]) - 2.0 * float(sep))
    layout = sol.get("layout")
    if isinstance(layout, dict) and isinstance(layout.get("placed_items"), list):
        layout["placed_items"] = unpad_placed_items(layout["placed_items"], sep)
    return out


def check_items_within_y_bounds(
    data: dict[str, Any],
    placed_items: list[dict[str, Any]],
    tol: float = 1e-6,
) -> tuple[bool, float, float]:
    """Return (all_within_0_W, min_y, max_y) for placed_items in unpadded coordinates."""
    if not placed_items:
        return False, math.inf, -math.inf
    pieces = data["pieces"]
    min_y = math.inf
    max_y = -math.inf
    for it in placed_items:
        p = pieces[int(it["item_id"])]
        tr = it["transformation"]
        if "radius" in p:
            cy, r = float(tr["translation"][1]), float(p["radius"])
            min_y = min(min_y, cy - r)
            max_y = max(max_y, cy + r)
        else:
            pts = core.transform(p["vertices"], float(tr["rotation"]), tr["translation"])
            min_y = min(min_y, float(np.min(pts[:, 1])))
            max_y = max(max_y, float(np.max(pts[:, 1])))
    strip_h = float(data["W"])
    ok = bool(math.isfinite(min_y) and math.isfinite(max_y) and min_y >= -tol and max_y <= strip_h + tol)
    return ok, float(min_y), float(max_y)


def _normalize_x_and_align_y(
    data: dict[str, Any],
    placed_items: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], float, float, float]:
    """Shift x so min_x == 0 and rigidly align y into [0, W] when total height <= W + 1e-6."""
    items = copy.deepcopy(placed_items)
    pieces = data["pieces"]
    min_x, max_x = math.inf, -math.inf
    min_y, max_y = math.inf, -math.inf
    for it in items:
        p = pieces[int(it["item_id"])]
        tr = it["transformation"]
        if "radius" in p:
            cx, cy, r = float(tr["translation"][0]), float(tr["translation"][1]), float(p["radius"])
            min_x, max_x = min(min_x, cx - r), max(max_x, cx + r)
            min_y, max_y = min(min_y, cy - r), max(max_y, cy + r)
        else:
            pts = core.transform(p["vertices"], float(tr["rotation"]), tr["translation"])
            min_x, max_x = min(min_x, float(np.min(pts[:, 0]))), max(max_x, float(np.max(pts[:, 0])))
            min_y, max_y = min(min_y, float(np.min(pts[:, 1]))), max(max_y, float(np.max(pts[:, 1])))

    if not math.isfinite(min_x):
        return items, math.inf, min_y, max_y

    dx = -min_x
    strip_h = float(data["W"])
    dy = 0.0
    if (max_y - min_y) <= strip_h + 1e-6:
        if min_y < 0.0:
            dy = -min_y
        elif max_y > strip_h:
            dy = strip_h - max_y
    if dx != 0.0 or dy != 0.0:
        for it in items:
            tr = it["transformation"]["translation"]
            tr[0] = float(tr[0]) + dx
            tr[1] = float(tr[1]) + dy
        min_x += dx
        max_x += dx
        min_y += dy
        max_y += dy
    return items, float(max_x - min_x), float(min_y), float(max_y)


# ---------------------------------------------------------------------------
# Sparrow subprocess runner (adds --tune-file, safe SIGINT/ValueError fallback)
# ---------------------------------------------------------------------------

def run_sparrow_deadline(
    doc: dict[str, Any],
    folder: Path,
    seconds: float,
    seed: int,
    workers: int = 1,
    target_width: float | None = None,
    shrink_step: float | None = None,
    compress_only: bool = False,
    exact_geom: bool = False,
    tune_params: dict[str, Any] | None = None,
    compress_io_reserve: int = 2,
    startup_reserve: int = 2,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Run Sparrow in an isolated folder with strict SIGINT -> terminate/kill deadline enforcement."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "input.json").write_text(json.dumps(doc), encoding="utf-8")

    env = {k: v for k, v in os.environ.items() if not k.startswith("SPARROW_")}
    if target_width is not None:
        env["SPARROW_TARGET_WIDTH"] = repr(float(target_width))
    if shrink_step is not None:
        env["SPARROW_SHRINK_STEP"] = repr(float(shrink_step))
    if exact_geom:
        env["SPARROW_EXACT_GEOM"] = "1"

    exe = _sparrow_exe(for_grow=(target_width is not None))
    run_s = max(1.0, float(seconds))
    if target_width is not None:
        e_arg = max(1, int(run_s) - 4)
        c_arg = 0
    elif compress_only:
        e_arg = 0
        c_arg = max(1, int(run_s) - int(compress_io_reserve))
    else:
        usable = max(2, int(run_s) - int(startup_reserve))
        e_arg = max(1, int(round(0.8 * usable)))
        c_arg = max(1, usable - e_arg)

    cmd = [
        exe,
        "-i",
        "input.json",
        "-e",
        str(e_arg),
        "-c",
        str(c_arg),
        "-s",
        str(int(seed)),
        "--workers",
        str(max(1, int(workers))),
    ]
    if tune_params is not None:
        tune_path = folder / "tune.json"
        tune_path.write_text(json.dumps(tune_params, sort_keys=True), encoding="utf-8")
        cmd.extend(["--tune-file", str(tune_path.resolve())])

    t0 = time.perf_counter()
    sent_sig = False
    hard_killed = False
    rc: int | str = -1
    with (folder / "process.log").open("w", encoding="utf-8") as logf:
        proc = subprocess.Popen(cmd, cwd=folder, env=env, stdout=logf, stderr=subprocess.STDOUT)
        try:
            proc.wait(timeout=max(0.5, run_s - 1.5))
            rc = int(proc.returncode)
        except subprocess.TimeoutExpired:
            sent_sig = True
            try:
                proc.send_signal(signal.SIGINT)
            except (OSError, ValueError):
                try:
                    proc.terminate()
                except OSError:
                    pass
            rem = max(0.2, min(2.0, run_s - (time.perf_counter() - t0)))
            try:
                proc.wait(timeout=rem)
                rc = int(proc.returncode)
            except subprocess.TimeoutExpired:
                hard_killed = True
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
                rc = "timeout"

    inst_name = str(doc.get("name", "kit"))
    out_file = folder / "output" / f"final_{inst_name}.json"
    result = None
    if out_file.exists() and not hard_killed:
        try:
            result = st.unnest(json.loads(out_file.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            result = None

    info = {
        "cli_seconds": round(time.perf_counter() - t0, 3),
        "returncode": rc,
        "stop_signal_sent": sent_sig,
        "hard_killed": hard_killed,
        "output_exists": out_file.exists(),
        "exact_geom": exact_geom,
        "tuned": tune_params is not None,
    }
    return result, info


# ---------------------------------------------------------------------------
# C1 block construction with reason tracking (A1), I1a/I1b, and proxy support (A2)
# ---------------------------------------------------------------------------

def _validate_and_wrap_block_reason(
    data: dict[str, Any],
    k: int,
    res: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate block on original shapes via original checker + margin >= 1.0001 mm; return (block, reject_reason)."""
    if res is None:
        return None, "res_none"
    try:
        tile, w, h = st.tile_from_result(data, res)
    except Exception:  # noqa: BLE001
        return None, "tile_from_result_error"
    if h > float(data["W"]) + 1e-6:
        return None, "block_height_exceeds_W"
    if w <= 0.0 or not math.isfinite(w):
        return None, "block_width_invalid"
    wide = dict(data, L=int(math.ceil(max(float(data["L"]), w + 20.0))))
    doc = st.warm_doc(wide, tile, k)
    out = sb.to_output(wide, doc)
    ok, verdict, audit = parity.check_with_margin(wide, out)
    if not verdict.get("valid"):
        return None, "checker_invalid"
    if not audit.get("margin_ok"):
        return None, "margin_fail"
    if not ok or verdict.get("n") != k:
        return None, "kit_count_mismatch"
    return {"k": int(k), "items": tile, "length": float(w), "raw_solution": res}, None


def _classify_sparrow_none_reason(info: dict[str, Any] | None) -> str:
    if not isinstance(info, dict):
        return "sparrow_no_result"
    if info.get("hard_killed") or info.get("returncode") == "timeout":
        return "sparrow_timeout"
    rc = info.get("returncode")
    if rc not in (0, None):
        return f"sparrow_error_rc_{rc}"
    if info.get("output_exists"):
        return "sparrow_output_parse_error"
    return "sparrow_no_output"


def _make_one_block_i1_with_reason(
    data: dict[str, Any],
    k: int,
    seconds: float,
    seed: int,
    folder: Path,
    workers: int = 1,
    warm_doc: dict[str, Any] | None = None,
    compress_only: bool = False,
    use_i1a: bool = True,
    use_i1b: bool = True,
    base_doc_override: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    if seconds < 4.0:
        return None, "budget_too_small"
    if base_doc_override is not None:
        base_doc = copy.deepcopy(base_doc_override)
    elif warm_doc is not None:
        base_doc = copy.deepcopy(warm_doc)
    else:
        base_doc = sw.instance_doc(data, k)
    sep = float(base_doc.get("min_item_separation", SEP))
    call_doc = pad_doc_warm(base_doc, sep) if use_i1b else base_doc
    call_kwargs: dict[str, Any] = {
        "seconds": seconds,
        "seed": seed,
        "workers": workers,
        "compress_only": compress_only,
        "tune_params": STEP3_TUNE_PARAMS if use_i1a else None,
    }
    if base_doc_override is not None:
        # Leave extra room for Sparrow preprocessing on simplified high-vertex proxy instances
        call_kwargs["startup_reserve"] = 5 if seconds >= 9.0 else 3
    res, info = run_sparrow_deadline(call_doc, folder, **call_kwargs)
    if res is None:
        return None, _classify_sparrow_none_reason(info)
    if use_i1b:
        res = unpad_sparrow_result(res, strip_h=float(data["W"]), sep=sep)
        if res is None:
            return None, "unpad_failed"
        raw_items = res.get("solution", {}).get("layout", {}).get("placed_items") or []
        if not raw_items:
            return None, "empty_placed_items"
        norm_items, _, _, _ = _normalize_x_and_align_y(data, raw_items)
        y_ok, _, _ = check_items_within_y_bounds(data, norm_items, tol=1e-6)
        if not y_ok:
            return None, "y_bounds_exceeded"
        res["solution"]["layout"]["placed_items"] = norm_items
    return _validate_and_wrap_block_reason(data, k, res)


def _make_one_block_i1(
    data: dict[str, Any],
    k: int,
    seconds: float,
    seed: int,
    folder: Path,
    workers: int = 1,
    warm_doc: dict[str, Any] | None = None,
    compress_only: bool = False,
    use_i1a: bool = True,
    use_i1b: bool = True,
) -> dict[str, Any] | None:
    blk, _ = _make_one_block_i1_with_reason(
        data,
        k,
        seconds,
        seed,
        folder,
        workers=workers,
        warm_doc=warm_doc,
        compress_only=compress_only,
        use_i1a=use_i1a,
        use_i1b=use_i1b,
    )
    return blk


# ---------------------------------------------------------------------------
# Small-kit mode: ks scaling (~32/64/96/160 pieces) & 1-type 0+180 pair unit
# ---------------------------------------------------------------------------

def is_smallkit_instance(ub: int, npk: int) -> bool:
    """Return True iff the instance qualifies for small-kit mode.

    Threshold (explicit, zero overlap with BTC790 where U <= 44 and U * npk <= 1428):
      - U * npk >= 1800 and U >= 50, OR
      - U >= 64, U * npk >= 400, and 4 * npk < 32 (default k <= 4 yields < 32 pieces/block).
    """
    ub_i = int(ub)
    npk_i = int(npk)
    if ub_i <= 0 or npk_i <= 0:
        return False
    total_pieces = ub_i * npk_i
    if total_pieces >= SMALLKIT_TOTAL_PIECES_THRESHOLD and ub_i >= SMALLKIT_MIN_U_FOR_TOTAL:
        return True
    if ub_i >= SMALLKIT_TINY_KIT_MIN_U and total_pieces >= SMALLKIT_TINY_KIT_MIN_PIECES and 4 * npk_i < 32:
        return True
    return False


def select_block_ks(ub: int, npk: int, max_pieces: int) -> tuple[list[int], bool]:
    """Select C1 block kit counts ks; preserve legacy path verbatim outside small-kit mode."""
    ub_i = int(ub)
    npk_i = max(1, int(npk))
    if not is_smallkit_instance(ub_i, npk_i):
        ks = [k for k in range(1, 5) if k * npk_i <= max_pieces and k <= ub_i] or [1]
        return ks, False

    picked: list[int] = []
    for target in SMALLKIT_TARGET_PIECES:
        k = max(1, int(round(target / npk_i)))
        if k > ub_i:
            k = ub_i
        if k >= 1 and k not in picked:
            picked.append(k)
    return (sorted(picked) if picked else [1]), True


def _pair_min_x_clearance(fixed: Any, moving: Any, dy: float, sep: float) -> float:
    """Smallest x-shift placing moving + (dx, dy) right of fixed with distance >= sep."""
    fx0, fy0, fx1, fy1 = fixed.bounds
    mx0, my0, mx1, my1 = moving.bounds
    if my0 + dy >= fy1 + sep or my1 + dy <= fy0 - sep:
        return 0.0
    hi = fx1 - mx0 + sep + 0.5
    mw = max(1.0, mx1 - mx0)
    step = max(1.0, 0.12 * mw)
    x = hi
    lo_lim = fx0 - mx1 - sep
    lo = lo_lim
    hit = False
    while x > lo_lim:
        nx = x - step
        if fixed.distance(affinity.translate(moving, xoff=nx, yoff=dy)) < sep:
            lo = nx
            hi = x
            hit = True
            break
        x = nx
    if not hit:
        return 0.0
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        if fixed.distance(affinity.translate(moving, xoff=mid, yoff=dy)) >= sep:
            hi = mid
        else:
            lo = mid
    return float(hi)


def _pair_min_y_period(u_geom: Any, u_h: float, sep: float) -> float:
    """Smallest positive vertical period step_y so copies at r*step_y clear each other by >= sep."""
    hi = u_h + sep + 0.5
    step = max(1.0, 0.12 * max(1.0, u_h))
    y = hi
    lo = 0.0
    while y > 0.0:
        ny = max(0.0, y - step)
        if ny <= 0.0 or u_geom.distance(affinity.translate(u_geom, xoff=0.0, yoff=ny)) < sep:
            lo = ny
            hi = y
            break
        y = ny
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        if mid > 0.0 and u_geom.distance(affinity.translate(u_geom, xoff=0.0, yoff=mid)) >= sep:
            hi = mid
        else:
            lo = mid
    step_y = float(hi)
    # Guard against non-adjacent row collisions for deeply concave shapes
    max_r = max(1, int(math.ceil((u_h + sep) / max(step_y, 1e-3))))
    for r in range(2, min(max_r + 1, 12)):
        if u_geom.distance(affinity.translate(u_geom, xoff=0.0, yoff=r * step_y)) < sep:
            lo2, hi2 = step_y, u_h + sep + 0.5
            for _ in range(14):
                mid = 0.5 * (lo2 + hi2)
                if u_geom.distance(affinity.translate(u_geom, xoff=0.0, yoff=r * mid)) >= sep:
                    hi2 = mid
                else:
                    lo2 = mid
            step_y = float(hi2)
    return step_y


def build_single_type_pair_blocks(
    data: dict[str, Any],
    ub: int,
    deadline: float | None = None,
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    """For 1-piece-type small kits, build validated column block(s) from a tight (piece + 180-deg piece) unit."""
    pieces = data.get("pieces") or []
    if len(pieces) != 1 or int(ub) < 2:
        return {}, []

    p = pieces[0]
    q = max(1, int(p["quantity"]))
    L = float(data["L"])
    W = float(data["W"])
    sep = float(SMALLKIT_PAIR_SEP)
    is_circle = "radius" in p
    step_r = q // math.gcd(2, q)

    if is_circle:
        r = float(p["radius"])
        if 2.0 * r > min(L, W):
            return {}, []
        angles = [0.0]
        fracs = (0.0, 0.5, 0.52)
        verts = None
    else:
        verts = np.asarray(p["vertices"], dtype=float)
        n_v = len(verts)
        edge_items: list[tuple[float, float]] = []
        for i in range(n_v):
            vx, vy = verts[(i + 1) % n_v] - verts[i]
            elen = float(math.hypot(vx, vy))
            if elen > 1e-9:
                ang = math.degrees(math.atan2(vy, vx)) % 180.0
                edge_items.append((elen, ang))
        edge_items.sort(reverse=True)
        edge_angles = set()
        for _, ang in edge_items[:16]:
            edge_angles.add(round(ang, 3))
            edge_angles.add(round((ang + 90.0) % 180.0, 3))
        grid_step = 10 if n_v <= 48 else 15
        angles = sorted(set(float(a) for a in range(0, 180, grid_step)) | edge_angles)
        fracs = (-0.5, -0.25, 0.0, 0.25, 0.5)

    def _eval_candidate(ang: float, frac: float) -> tuple[Any, ...] | None:
        if is_circle:
            rad = float(p["radius"])
            A = Point(rad, rad).buffer(rad, quad_segs=24)
            B = A
            ang0, ang1 = 0.0, 0.0
            lo0 = np.array([-rad, -rad], dtype=float)
            lo1 = lo0
        else:
            assert verts is not None
            ang0 = float(ang % 360.0)
            ang1 = float((ang + 180.0) % 360.0)
            v0 = core.transform(verts, ang0, (0.0, 0.0))
            lo0 = v0.min(axis=0)
            A = Polygon(v0 - lo0)
            v1 = core.transform(verts, ang1, (0.0, 0.0))
            lo1 = v1.min(axis=0)
            B = Polygon(v1 - lo1)

        ah = float(A.bounds[3] - A.bounds[1])
        dy = float(frac * ah)
        dx = _pair_min_x_clearance(A, B, dy, sep)
        B_pos = affinity.translate(B, xoff=dx, yoff=dy)
        ux0 = min(A.bounds[0], B_pos.bounds[0])
        uy0 = min(A.bounds[1], B_pos.bounds[1])
        A2 = affinity.translate(A, xoff=-ux0, yoff=-uy0)
        B2 = affinity.translate(B_pos, xoff=-ux0, yoff=-uy0)
        u_w = float(max(A2.bounds[2], B2.bounds[2]))
        u_h = float(max(A2.bounds[3], B2.bounds[3]))
        if not (math.isfinite(u_w) and math.isfinite(u_h)) or u_h > W + 1e-9 or u_w > L + 1e-9:
            return None

        u_geom = unary_union([A2, B2])
        step_y = _pair_min_y_period(u_geom, u_h, sep)
        if not math.isfinite(step_y) or step_y <= 1e-6:
            return None
        rows_raw = 1 + int(math.floor((W - u_h) / step_y))
        rows_valid = (rows_raw // step_r) * step_r
        if rows_valid < 1:
            return None

        col_sample = unary_union([affinity.translate(u_geom, yoff=r_i * step_y) for r_i in range(min(3, rows_valid))])
        step_x = _pair_min_x_clearance(col_sample, col_sample, 0.0, sep)
        if not math.isfinite(step_x) or step_x <= 1e-6:
            return None
        cols = 1 + int(math.floor((L - u_w) / step_x))
        if cols < 1:
            return None

        est_kits = (2 * rows_valid * cols) // q
        tA = [float(-lo0[0] - ux0), float(-lo0[1] - uy0)]
        tB = [float(-lo1[0] + dx - ux0), float(-lo1[1] + dy - uy0)]
        return (est_kits, ang0, ang1, frac, u_w, u_h, step_x, step_y, rows_valid, cols, tA, tB)

    best: tuple[Any, ...] | None = None
    for ang in angles:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        for frac in fracs:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            cand = _eval_candidate(ang, frac)
            if cand is not None and (best is None or cand[0] > best[0]):
                best = cand

    if best is None:
        return {}, []

    # Local angle/offset refinement around winning polygon candidate
    if not is_circle and (deadline is None or time.perf_counter() < deadline):
        a0, f0 = float(best[1]), float(best[3])
        for da in (-6.0, -4.0, -2.0, -1.0, 1.0, 2.0, 4.0, 6.0):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            for df in (-0.15, -0.075, 0.0, 0.075, 0.15):
                if deadline is not None and time.perf_counter() >= deadline:
                    break
                cand = _eval_candidate((a0 + da) % 180.0, f0 + df)
                if cand is not None and cand[0] > best[0]:
                    best = cand

    _, ang0, ang1, _, u_w, _, step_x, step_y, rows_valid, cols, tA, tB = best
    k_col = (2 * rows_valid) // q
    if k_col < 1 or k_col > int(ub):
        return {}, []

    pieces_per_col = 2 * rows_valid
    max_nc = min(cols, 4, max(1, 260 // max(1, pieces_per_col)), max(1, int(ub) // k_col))
    col_counts = [1] if max_nc <= 1 else [1, max_nc]

    out_blocks: dict[int, dict[str, Any]] = {}
    events: list[dict[str, Any]] = []
    for nc in col_counts:
        k_blk = k_col * nc
        est_w = u_w + (nc - 1) * step_x
        if k_blk > int(ub) or est_w > L + 1e-6:
            continue
        placed = []
        for c_i in range(nc):
            ox = c_i * step_x
            for r_i in range(rows_valid):
                oy = r_i * step_y
                placed.append(
                    {"item_id": 0, "transformation": {"rotation": ang0, "translation": [tA[0] + ox, tA[1] + oy]}}
                )
                placed.append(
                    {"item_id": 0, "transformation": {"rotation": ang1, "translation": [tB[0] + ox, tB[1] + oy]}}
                )
        res = {
            "name": "kit",
            "min_item_separation": sep,
            "strip_height": W,
            "solution": {"strip_width": float(est_w), "layout": {"placed_items": placed}},
        }
        blk, reason = _validate_and_wrap_block_reason(data, k_blk, res)
        if blk is not None:
            blk["raw_solution"] = None
            out_blocks[k_blk] = blk
            events.append({"tag": "smallkit_pair180", "k": k_blk, "ok": True, "length": round(blk["length"], 2)})
        else:
            events.append({"tag": "smallkit_pair180", "k": k_blk, "ok": False, "reason": reason or "invalid"})

    return out_blocks, events


def build_blocks_c1_i1(
    data: dict[str, Any],
    ks: list[int],
    c1_deadline: float,
    seed: int,
    folder: Path,
    mode: str = DEFAULT_C1_MODE,
    existing_blocks: dict[int, dict[str, Any]] | None = None,
    round_tag: str = "r1",
    use_i1a: bool = True,
    use_i1b: bool = True,
    workers: int = 3,
    reject_reasons: Counter[str] | None = None,
    proxy_delta: float | None = None,
    proxy_meta_out: list[dict[str, Any]] | None = None,
    slot_weights: list[float] | None = None,
    pool_by_k: dict[int, list[dict[str, Any]]] | None = None,
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    """Run C1 block construction with I1a/I1b options, reason tracking, and optional outer-proxy mode."""
    best_by_k: dict[int, dict[str, Any]] = dict(existing_blocks or {})
    events: list[dict[str, Any]] = []
    remaining = c1_deadline - time.perf_counter()
    if remaining < 5.0 or not ks:
        return best_by_k, events

    eff_workers = max(1, int(workers))

    def record(blk: dict[str, Any] | None, k: int, tag: str, reason: str | None = None) -> None:
        if blk is None:
            rkey = reason or "unknown_reject"
            events.append({"tag": tag, "k": k, "ok": False, "reason": rkey})
            if reject_reasons is not None:
                reject_reasons[rkey] += 1
            return
        events.append({"tag": tag, "k": k, "ok": True, "length": round(blk["length"], 2)})
        if pool_by_k is not None:
            pool_by_k.setdefault(int(k), []).append(blk)
        prev = best_by_k.get(k)
        if prev is None or blk["length"] < prev["length"]:
            best_by_k[k] = blk

    def _make_base_doc(k: int) -> dict[str, Any] | None:
        if proxy_delta is None:
            return None
        pdoc, pinfo = build_proxy_instance_doc(data, k, delta=proxy_delta)
        if proxy_meta_out is not None:
            proxy_meta_out.append({"k": int(k), **pinfo})
        return pdoc

    if mode == "A":
        seed_off = 0 if round_tag == "r1" else (200 if round_tag == "proxy" else 100)
        use_w = slot_weights is not None and len(slot_weights) == len(ks)
        for idx, k in enumerate(ks):
            left = c1_deadline - time.perf_counter()
            if use_w:
                rem_w = sum(slot_weights[idx:])
                per = left * (slot_weights[idx] / rem_w) if rem_w > 0 else (left / (len(ks) - idx))
            else:
                per = left / (len(ks) - idx)
            if per < 4.0:
                if reject_reasons is not None:
                    reject_reasons["budget_too_small"] += 1
                events.append({"tag": f"{round_tag}_A", "k": k, "ok": False, "reason": "budget_too_small"})
                break
            warm = best_by_k[k].get("raw_solution") if (round_tag not in ("r1", "proxy") and k in best_by_k) else None
            try:
                base_override = _make_base_doc(k)
                blk, reason = _make_one_block_i1_with_reason(
                    data,
                    k,
                    per,
                    seed + seed_off + idx,
                    folder / f"c1_{round_tag}_A_k{k}",
                    workers=eff_workers,
                    warm_doc=warm,
                    use_i1a=use_i1a,
                    use_i1b=use_i1b,
                    base_doc_override=base_override,
                )
                record(blk, k, f"{round_tag}_A", reason)
            except Exception as exc:  # noqa: BLE001
                record(None, k, f"{round_tag}_A", f"exception:{type(exc).__name__}")
    elif mode == "B":
        seed_off = 0 if round_tag == "r1" else (200 if round_tag == "proxy" else 100)
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = {}
            for k in ks[:eff_workers]:
                try:
                    base_override = _make_base_doc(k)
                except Exception as exc:  # noqa: BLE001
                    record(None, k, f"{round_tag}_B", f"exception:{type(exc).__name__}")
                    continue
                fut = pool.submit(
                    _make_one_block_i1_with_reason,
                    data,
                    k,
                    max(4.0, c1_deadline - time.perf_counter()),
                    seed + seed_off + k,
                    folder / f"c1_{round_tag}_B_k{k}",
                    1,
                    best_by_k[k].get("raw_solution") if (round_tag not in ("r1", "proxy") and k in best_by_k) else None,
                    False,
                    use_i1a,
                    use_i1b,
                    base_override,
                )
                futs[fut] = k
            for fut in as_completed(futs):
                k = futs[fut]
                try:
                    blk, reason = fut.result()
                    record(blk, k, f"{round_tag}_B", reason)
                except Exception as exc:  # noqa: BLE001
                    record(None, k, f"{round_tag}_B", f"exception:{type(exc).__name__}")
    else:
        raise ValueError(f"Unsupported C1 mode: {mode}")

    return best_by_k, events


# ---------------------------------------------------------------------------
# C3 compression: I1d (V2p-s1005) when use_i1d=True, legacy parity C3 when False
# ---------------------------------------------------------------------------

def _validate_and_jitter_candidate(
    data: dict[str, Any],
    placed_items: list[dict[str, Any]],
    target_n: int,
    seed: int,
    deadline: float | None = None,
    required_margin: float = 1.0001,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Validate unpadded candidate on exact sheet L x W; run safety.micro_jitter if gap < 1.0001."""
    if deadline is not None and time.perf_counter() >= deadline:
        return None, {"fit": False, "valid": False, "reason": "final_deadline_exceeded"}

    L = float(data["L"])
    norm_items, end_len, _, _ = _normalize_x_and_align_y(data, placed_items)
    if end_len > L + 1e-6:
        return None, {"fit": False, "valid": False, "end_width": round(end_len, 3)}

    y_ok, _, _ = check_items_within_y_bounds(data, norm_items, tol=1e-6)
    if not y_ok:
        return None, {"fit": True, "valid": False, "end_width": round(end_len, 3), "reason": "y_boundary"}

    if deadline is not None and time.perf_counter() >= deadline:
        return None, {"fit": True, "valid": False, "end_width": round(end_len, 3), "reason": "final_deadline_exceeded"}

    sdoc = st.warm_doc(data, norm_items, target_n)
    out = sb.to_output(data, sdoc)
    ok0, v0, aud0 = parity.check_with_margin(data, out, required_margin=required_margin)
    if deadline is not None and time.perf_counter() >= deadline:
        return None, {"fit": True, "valid": False, "end_width": round(end_len, 3), "reason": "final_deadline_exceeded"}
    if ok0 and int(v0.get("n", 0)) >= target_n:
        return out, {
            "fit": True,
            "valid": True,
            "n": int(v0["n"]),
            "end_width": round(end_len, 3),
            "jitter_rescued": False,
            "min_gap_lb": aud0.get("minimum_gap_lower_bound_mm"),
        }

    # If checker valid (gap >= 1.0000) but margin < 1.0001, call safety.micro_jitter
    if v0.get("valid") and int(v0.get("n", 0)) >= target_n:
        if deadline is not None and time.perf_counter() >= deadline:
            return None, {"fit": True, "valid": False, "end_width": round(end_len, 3), "reason": "final_deadline_exceeded"}
        try:
            cand_j, jmeta = safety.micro_jitter(data, out, seed=seed, deadline=deadline)
            if deadline is not None and time.perf_counter() >= deadline:
                return None, {"fit": True, "valid": False, "end_width": round(end_len, 3), "reason": "final_deadline_exceeded"}
            ok_j, vj, aud_j = parity.check_with_margin(data, cand_j, required_margin=required_margin)
            if deadline is not None and time.perf_counter() >= deadline:
                return None, {"fit": True, "valid": False, "end_width": round(end_len, 3), "reason": "final_deadline_exceeded"}
            if ok_j and int(vj.get("n", 0)) >= target_n:
                return cand_j, {
                    "fit": True,
                    "valid": True,
                    "n": int(vj["n"]),
                    "end_width": round(end_len, 3),
                    "jitter_rescued": bool(jmeta.get("applied", True)),
                    "min_gap_lb": aud_j.get("minimum_gap_lower_bound_mm"),
                }
        except Exception as exc:  # noqa: BLE001
            return None, {"fit": True, "valid": False, "end_width": round(end_len, 3), "jitter_error": str(exc)}

    return None, {
        "fit": True,
        "valid": False,
        "n": int(v0.get("n", 0)),
        "end_width": round(end_len, 3),
        "checker_errors": (v0.get("errors") or [])[:2],
    }


def _run_c3_attempt_i1(
    data: dict[str, Any],
    blocks: list[dict[str, Any]],
    variants: list[dict[str, Any]],
    target_n: int,
    seconds: float,
    seed: int,
    folder: Path,
    deadline: float,
    final_deadline: float | None = None,
    use_i1d: bool = True,
    use_i1c: bool = True,
    workers: int = 3,
    use_gap_e: bool = False,
    placed_override: tuple[list[dict[str, Any]] | None, float, int, str] | None = None,
    max_excess: float = C3_MAX_EXCESS,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Run C3 compression: V2p-s1005 (or gap_e two-stage when use_gap_e) if use_i1d else legacy parity C3."""
    try:
        L = float(data["L"])
        if placed_override is not None:
            placed, length, n_kits, c2_method = placed_override
        else:
            placed, length, n_kits, c2_method = parity.compose_blocks_c2(
                data, blocks, variants, target_n=target_n, fallback_budget=3.0, deadline=deadline
            )
        if placed is None or n_kits != target_n:
            return None, {"target": target_n, "ran": False, "reason": "cannot_compose_target"}

        run_ok, excess = parity.should_run_c3(length, L, max_excess=max_excess)
        event: dict[str, Any] = {
            "target": target_n,
            "start_width": round(length, 3),
            "excess": round(excess, 6),
            "c2_method": c2_method,
            "ran": False,
            "mode": ("gap_e_two_stage" if use_gap_e else "v2p_s1005") if use_i1d else "parity_c3_c4",
            "exact_geom": not use_i1d,
        }

        if length <= L + 1e-6:
            sdoc = st.warm_doc(data, placed, target_n)
            out = sb.to_output(data, sdoc)
            ok, verdict, _ = parity.check_with_margin(data, out)
            if ok and verdict.get("n") == target_n:
                event.update(ran=False, direct_profile_fit=True, fit=True, valid=True, n=target_n)
                return out, event

        if not run_ok:
            event["reason"] = f"excess>{max_excess:.2%}"
            return None, event

        # Enforce hard C3 deadline (<= 103.0s): never open a Sparrow run with < C3_MIN_RUN_S left
        rem_sparrow = min(float(seconds), float(deadline) - time.perf_counter())
        if rem_sparrow < C3_MIN_RUN_S:
            event["reason"] = "c3_deadline_reached"
            return None, event

        eff_workers = max(1, int(workers))

        if use_i1d and use_gap_e:
            out_e, ev_e = gap_e.run_two_stage_c3(
                data=data,
                placed=placed,
                start_length=length,
                target_n=target_n,
                rem_sparrow=rem_sparrow,
                seed=seed,
                folder=folder,
                deadline=deadline,
                final_deadline=final_deadline,
                workers=eff_workers,
                sep=I1D_SEP,
                pad_fn=pad_doc_warm,
                unpad_items_fn=unpad_placed_items,
                normalize_fn=_normalize_x_and_align_y,
                y_bounds_fn=check_items_within_y_bounds,
                validate_jitter_fn=_validate_and_jitter_candidate,
                run_sparrow_fn=run_sparrow_deadline,
            )
            ev_e["c2_method"] = c2_method
            return out_e, ev_e

        if not use_i1d:
            # Exact parity.py C3 behavior
            sdoc = st.warm_doc(data, placed, target_n)
            res, info = run_sparrow_deadline(
                sdoc,
                folder,
                seconds=rem_sparrow,
                seed=seed,
                workers=eff_workers,
                target_width=L,
                shrink_step=SHRINK,
                exact_geom=True,
                tune_params=None,
            )
            event["ran"] = True
            event.update(info)
            if res is None:
                event.update(fit=False, end_width=None)
                return None, event
            if final_deadline is not None and time.perf_counter() >= final_deadline:
                event.update(fit=False, valid=False, reason="final_deadline_exceeded")
                return None, event
            end_w = float(res["solution"]["strip_width"])
            event["end_width"] = round(end_w, 3)
            if end_w > L + 1e-6:
                event["fit"] = False
                return None, event
            out = sb.to_output(data, res)
            ok, verdict, _ = parity.check_with_margin(data, out)
            if final_deadline is not None and time.perf_counter() >= final_deadline:
                event.update(fit=True, valid=False, reason="final_deadline_exceeded")
                return None, event
            event.update(fit=True, valid=ok, n=int(verdict.get("n", 0)))
            if ok and verdict.get("n", 0) >= target_n:
                return out, event
            return None, event

        # I1d: V2p-s1005 (compress-only -e 0, pad_warm with sep=1.005, NO --tune-file, micro-jitter rescue)
        sdoc = st.warm_doc(data, placed, target_n)
        sdoc["solution"]["strip_width"] = float(max(length, float(sdoc["solution"]["strip_width"])))
        sdoc["min_item_separation"] = I1D_SEP
        padded_doc = pad_doc_warm(sdoc, sep=I1D_SEP)

        res, info = run_sparrow_deadline(
            padded_doc,
            folder,
            seconds=rem_sparrow,
            seed=seed,
            workers=eff_workers,
            target_width=None,
            shrink_step=None,
            compress_only=True,
            exact_geom=False,
            tune_params=None,
            compress_io_reserve=2,
        )
        event["ran"] = True
        event["min_item_separation"] = I1D_SEP
        event.update(info)
        if res is None or "solution" not in res:
            event.update(fit=False, end_width=None)
            return None, event
        if final_deadline is not None and time.perf_counter() >= final_deadline:
            event.update(fit=False, valid=False, reason="final_deadline_exceeded")
            return None, event

        unpadded_items = unpad_placed_items(res["solution"]["layout"]["placed_items"], sep=I1D_SEP)
        out, vinfo = _validate_and_jitter_candidate(
            data,
            unpadded_items,
            target_n=target_n,
            seed=seed,
            deadline=final_deadline,
        )
        event.update(vinfo)
        return out, event
    except Exception as exc:  # noqa: BLE001
        return None, {"target": target_n, "ran": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Legacy fallback helper (A3 / B6 / zero-kit)
# ---------------------------------------------------------------------------

def run_legacy_fallback(
    data: dict[str, Any],
    budget: float,
    seed: int,
    workdir: Path,
    threads: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Invoke legacy solver_v2 (solve_legacy path) bounded by remaining budget.

    Compensates for solver_v2 (5s) + PS_DEEP (8s) internal reserves so actual wall time
    tracks the requested budget without leaving ~13s unused, while never exceeding 105s.
    """
    import solver_v2 as default_solver  # noqa: E402

    fb_budget = min(105.0, float(budget) + 11.0)
    return default_solver.solve(
        data,
        profile="gap102",
        budget=fb_budget,
        seed=seed,
        workdir=workdir,
        threads=max(1, int(threads)),
        rot_mode="hybrid",
    )


# ---------------------------------------------------------------------------
# Budget helper (pure, unit-testable)
# ---------------------------------------------------------------------------

def compute_deadlines(start: float, budget: float, use_i1c: bool) -> tuple[float, float, float, float]:
    """Return (internal_budget, hard_deadline, work_deadline, c1_target_end).

    With I1c=True on a 120s budget:
      - C3/I1d Sparrow runs MUST finish before work_deadline = start + 103.0s (C3_HARD_END_S);
      - Finalization (readback, jitter, checker, atomic write) MUST finish before hard_deadline = start + 107.0s (FINAL_HARD_END_S);
      - C1 target end remains at start + 60.0s.
    """
    b = float(budget)
    if use_i1c:
        internal_budget = min(FINAL_HARD_END_S, b - 2.0) if b > FINAL_HARD_END_S else b
        c3_cap = min(C3_HARD_END_S, internal_budget - 4.0) if internal_budget >= 15.0 else internal_budget * 0.8
        hard_deadline = start + internal_budget
        work_deadline = start + c3_cap
    else:
        # Exact parity.py budget schedule
        internal_budget = min(105.0, b - 2.0) if b > 105.0 else b
        final_reserve = 5.0 if internal_budget >= 15.0 else min(1.0, internal_budget * 0.2)
        hard_deadline = start + internal_budget
        work_deadline = hard_deadline - final_reserve
    c3_reserve = C3_MIN_SECONDS if internal_budget >= 80.0 else internal_budget * 0.35
    c1_cap = 60.0 if use_i1c else min(60.0, internal_budget * 0.57)
    c1_target_end = min(start + min(c1_cap, internal_budget * 0.57), work_deadline - c3_reserve - 5.0)
    return internal_budget, hard_deadline, work_deadline, c1_target_end


# ---------------------------------------------------------------------------
# Full parity_i1.py solve pipeline (with ROBUST1 Part A + Part B)
# ---------------------------------------------------------------------------

def _solve_core(
    data: dict[str, Any],
    budget: float = 120.0,
    seed: int = 42,
    workdir: Path | str | None = None,
    output_path: Path | str | None = None,
    c1_mode: str = DEFAULT_C1_MODE,
    max_pieces: int = 96,
    use_i1a: bool = True,
    use_i1b: bool = True,
    use_i1c: bool = True,
    use_i1d: bool = True,
    threads: int | None = None,
    early_exit_excess: float | None = None,
    use_gap_b: bool = False,
    use_gap_e: bool = False,
    use_gap_t: bool = False,
    use_gap_l: bool = False,
    output_transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if early_exit_excess is not None:
        early_exit_excess = float(early_exit_excess)
        if not math.isfinite(early_exit_excess) or early_exit_excess < 0.0:
            raise ValueError(f"early_exit_excess must be finite and >= 0, got {early_exit_excess!r}")
    start = time.perf_counter()
    internal_budget, hard_deadline, work_deadline, c1_target_end = compute_deadlines(start, budget, use_i1c=use_i1c)

    folder = Path(workdir or "work")
    folder.mkdir(parents=True, exist_ok=True)
    out_p = Path(output_path) if output_path is not None else None

    workers = resolve_workers(threads)
    flags = {"i1a": bool(use_i1a), "i1b": bool(use_i1b), "i1c": bool(use_i1c), "i1d": bool(use_i1d)}
    gap_flags = {"b": bool(use_gap_b), "e": bool(use_gap_e), "t": bool(use_gap_t), "l": bool(use_gap_l)}
    timings: dict[str, float] = {}
    reject_reasons: Counter[str] = Counter()
    proxy_reject_reasons: Counter[str] = Counter()
    log: dict[str, Any] = {
        "c1_mode": c1_mode,
        "flags": flags,
        "gap_flags": gap_flags,
        "workers": workers,
        "c4_exact_geom": not use_i1d,
        "early_exit_excess": early_exit_excess,
    }

    def write_atomic(cand: dict[str, Any]) -> None:
        if out_p is None:
            return
        to_write = output_transform(cand) if output_transform is not None else cand
        parity.atomic_write_json(out_p, to_write)

    # 1. Phase 0: safe baseline + immediate atomic write
    t_base0 = time.perf_counter()
    best, best_v, best_audit = parity.safe_baseline(data)
    best_n = int(best_v.get("n", 0))
    src = "baseline"
    write_atomic(best)
    t_base_end = time.perf_counter()
    timings["baseline_s"] = round(t_base_end - t_base0, 3)
    t_reach_final_n = round(t_base_end - start, 3)
    log["baseline"] = {"n": best_n, "valid": bool(best_v.get("valid")), "margin_ok": bool(best_audit.get("margin_ok"))}

    def update_incumbent(cand: dict[str, Any], cand_src: str) -> bool:
        nonlocal best, best_v, best_audit, best_n, src, t_reach_final_n
        ok, v, aud = parity.check_with_margin(data, cand)
        if ok and int(v.get("n", 0)) > best_n:
            best, best_v, best_audit = cand, v, aud
            best_n = int(v["n"])
            src = cand_src
            write_atomic(best)
            t_reach_final_n = round(time.perf_counter() - start, 3)
            return True
        return False

    npk = sum(int(p["quantity"]) for p in data["pieces"])
    ub = math.floor(float(data["L"]) * float(data["W"]) / core.kit_area(data))
    ks, smallkit_used = select_block_ks(ub, npk, max_pieces)
    log["ks"] = ks
    log["ub"] = int(ub)
    log["smallkit_used"] = bool(smallkit_used)

    blocks_by_k: dict[int, dict[str, Any]] = {}
    blocks: list[dict[str, Any]] = []
    variants: list[dict[str, Any]] = []
    c1_events: list[dict[str, Any]] = []
    c2_info: dict[str, Any] = {}
    c3_events: list[dict[str, Any]] = []
    c3_ran = False
    c1_extended = False
    legacy_fallback_ran = False
    n_after_c2r1: int | None = None
    excess_n1_after_c2r1: float | None = None
    next_branch = "none"
    early_exit_triggered = False

    def _invoke_legacy(tag: str) -> None:
        nonlocal legacy_fallback_ran
        if legacy_fallback_ran:
            return
        rem_fb = hard_deadline - time.perf_counter() - 3.0
        if rem_fb <= 5.0:
            log[f"{tag}_skipped"] = f"rem_fb={round(rem_fb, 2)}<=5.0"
            return
        legacy_fallback_ran = True
        t_fb0 = time.perf_counter()
        try:
            cand_fb, _ = run_legacy_fallback(
                data,
                budget=rem_fb,
                seed=seed,
                workdir=folder / f"legacy_{tag}",
                threads=workers,
            )
            adopted = update_incumbent(cand_fb, tag)
            log[tag] = {"ran": True, "adopted": adopted, "n": best_n, "budget": round(rem_fb, 2)}
        except Exception as exc:  # noqa: BLE001
            log[f"{tag}_error"] = f"{type(exc).__name__}: {exc}"
        timings[f"{tag}_s"] = round(time.perf_counter() - t_fb0, 3)

    # B4: Early exit if baseline already reached upper bound U (or U == 0)
    reached_ub = bool(ub == 0 or (ub >= 1 and best_n >= ub))
    if reached_ub:
        log["reached_ub"] = True
        log["sparrow_ok"] = True
    else:
        # B6: Sparrow binary startup self-check
        sparrow_ok, sparrow_msg = check_sparrow_binary()
        log["sparrow_ok"] = bool(sparrow_ok)
        if not sparrow_ok:
            log["sparrow_check_error"] = sparrow_msg
            print(
                f"[parity_i1] WARNING: sparrow binary check failed ({sparrow_msg}); "
                "using legacy solver_v2 fallback directly",
                file=sys.stderr,
                flush=True,
            )
            _invoke_legacy("sparrow_check_fallback")
        else:
            # 2. Phase C1 (~60s mark): block building with optional I1a + I1b + A1 reason logging
            c1_slot_weights: list[float] | None = None
            if use_gap_t:
                c1_target_end, c1_slot_weights, gap_t_sched = gap_t.choose_c1_schedule(
                    npk, ub, ks, start, work_deadline, c1_target_end
                )
                log["gap_t"] = {"c1_schedule": gap_t_sched}

            raw_pool_by_k: dict[int, list[dict[str, Any]]] = {}
            diverse_pool_by_k: dict[int, list[dict[str, Any]]] = {}

            t_c1_0 = time.perf_counter()
            if c1_target_end - t_c1_0 >= 5.0:
                if use_gap_b and (c1_target_end - t_c1_0) >= 24.0:
                    # Keep exact same C1 budget: 80% primary (3-worker) + 20% parallel diverse wave (3x1-worker)
                    primary_end = t_c1_0 + 0.80 * (c1_target_end - t_c1_0)
                else:
                    primary_end = c1_target_end
                blocks_by_k, ev1 = build_blocks_c1_i1(
                    data,
                    ks,
                    primary_end,
                    seed,
                    folder,
                    mode=c1_mode,
                    round_tag="r1",
                    use_i1a=use_i1a,
                    use_i1b=use_i1b,
                    workers=workers,
                    reject_reasons=reject_reasons,
                    slot_weights=c1_slot_weights,
                    pool_by_k=raw_pool_by_k if use_gap_b else None,
                )
                c1_events.extend(ev1)

                # Direction B: parallel diverse wave within the remaining C1 budget (zero extra time)
                rem_div = c1_target_end - time.perf_counter()
                if use_gap_b and blocks_by_k and rem_div >= 6.0:
                    ranked_ks = sorted(
                        blocks_by_k.keys(),
                        key=lambda kk: (-(float(kk) / max(1e-6, float(blocks_by_k[kk]["length"]))), -kk),
                    )
                    div_targets = [ranked_ks[0]]
                    if len(ranked_ks) >= 2:
                        div_targets.append(ranked_ks[1])
                    while len(div_targets) < max(1, workers):
                        div_targets.append(ranked_ks[len(div_targets) % len(ranked_ks)])
                    div_targets = div_targets[: max(1, workers)]
                    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                        futs = {
                            pool.submit(
                                _make_one_block_i1_with_reason,
                                data,
                                dk,
                                max(4.0, c1_target_end - time.perf_counter()),
                                seed + 301 + d_i * 17,
                                folder / f"c1_div_i{d_i}_k{dk}",
                                1,
                                None,
                                False,
                                use_i1a,
                                use_i1b,
                                None,
                            ): (d_i, dk)
                            for d_i, dk in enumerate(div_targets)
                        }
                        for fut in as_completed(futs):
                            d_i, dk = futs[fut]
                            try:
                                dblk, dreason = fut.result()
                                if dblk is not None:
                                    c1_events.append({"tag": "r1_div", "k": dk, "ok": True, "length": round(dblk["length"], 2)})
                                    raw_pool_by_k.setdefault(int(dk), []).append(dblk)
                                    if dblk["length"] < blocks_by_k[dk]["length"]:
                                        blocks_by_k[dk] = dblk
                                else:
                                    c1_events.append({"tag": "r1_div", "k": dk, "ok": False, "reason": dreason or "div_fail"})
                            except Exception as exc:  # noqa: BLE001
                                c1_events.append({"tag": "r1_div", "k": dk, "ok": False, "reason": f"exception:{type(exc).__name__}"})
            timings["c1_r1_s"] = round(time.perf_counter() - t_c1_0, 3)

            if smallkit_used and len(data["pieces"]) == 1 and work_deadline - time.perf_counter() >= 3.0:
                try:
                    pair_deadline = min(work_deadline - 2.0, time.perf_counter() + SMALLKIT_PAIR_BUDGET_S)
                    pair_blocks, pair_events = build_single_type_pair_blocks(data, ub, deadline=pair_deadline)
                    c1_events.extend(pair_events)
                    for pk, pblk in pair_blocks.items():
                        if use_gap_b:
                            raw_pool_by_k.setdefault(int(pk), []).append(pblk)
                        prev = blocks_by_k.get(pk)
                        if prev is None or pblk["length"] < prev["length"]:
                            blocks_by_k[pk] = pblk
                except Exception as exc:  # noqa: BLE001
                    c1_events.append({"tag": "smallkit_pair180", "ok": False, "reason": f"exception:{type(exc).__name__}"})

            # Part A2 & A3: rescue ONLY when C1 r1 produced no blocks at all
            if not blocks_by_k:
                rem_after_c1 = work_deadline - time.perf_counter()
                if rem_after_c1 >= PROXY_MIN_REMAINING_S:
                    t_px0 = time.perf_counter()
                    proxy_ks = [k for k in (1, 2) if k <= ub and k * npk <= max_pieces] or [1]
                    proxy_deadline = work_deadline - PROXY_RESERVE_S
                    proxy_meta: list[dict[str, Any]] = []
                    blocks_by_k, ev_px = build_blocks_c1_i1(
                        data,
                        proxy_ks,
                        proxy_deadline,
                        seed,
                        folder,
                        mode=c1_mode,
                        round_tag="proxy",
                        use_i1a=False,
                        use_i1b=use_i1b,
                        workers=workers,
                        reject_reasons=proxy_reject_reasons,
                        proxy_delta=PROXY_DEFAULT_DELTA,
                        proxy_meta_out=proxy_meta,
                        pool_by_k=raw_pool_by_k if use_gap_b else None,
                    )
                    c1_events.extend(ev_px)
                    timings["c1_proxy_s"] = round(time.perf_counter() - t_px0, 3)
                    log["c1_proxy"] = {
                        "ran": True,
                        "ks": proxy_ks,
                        "blocks_found": sorted(blocks_by_k.keys()),
                        "meta": proxy_meta,
                    }
                else:
                    log["c1_proxy"] = {"ran": False, "reason": f"rem_s={round(rem_after_c1, 2)}<{PROXY_MIN_REMAINING_S}"}

                # A3: if still no blocks after proxy (or < 25s left), fall back to legacy solver_v2
                if not blocks_by_k:
                    _invoke_legacy("legacy_fallback")

            # Direction L: bounded local destroy-and-repack inside individual blocks
            if use_gap_l and blocks_by_k:
                t_l0 = time.perf_counter()
                try:
                    blocks_by_k, gap_l_info = gap_l.refine_blocks_local(
                        data,
                        blocks_by_k,
                        validate_fn=_validate_and_wrap_block_reason,
                        work_deadline=work_deadline,
                        pool_by_k=raw_pool_by_k if use_gap_b else None,
                    )
                    log["gap_l"] = gap_l_info
                except Exception as exc:  # noqa: BLE001
                    log["gap_l"] = {"ran": False, "error": f"{type(exc).__name__}:{exc}"}
                timings["gap_l_s"] = round(time.perf_counter() - t_l0, 3)

            # Direction B: build deduplicated diverse pool (<= 3 candidates/k, always keeping shortest)
            def _refresh_diverse_pool() -> None:
                nonlocal diverse_pool_by_k
                if not use_gap_b or not blocks_by_k:
                    diverse_pool_by_k = {}
                    return
                for kk, blk in blocks_by_k.items():
                    raw_pool_by_k.setdefault(int(kk), []).append(blk)
                with_comp = gap_b.build_composite_subblocks(
                    data, {k: [v] for k, v in blocks_by_k.items()}, ks, _validate_and_wrap_block_reason
                )
                merged: dict[int, list[dict[str, Any]]] = {}
                for kk in set(raw_pool_by_k) | set(with_comp):
                    merged[kk] = list(raw_pool_by_k.get(kk, [])) + list(with_comp.get(kk, []))
                diverse_pool_by_k = gap_b.select_diverse_pool(data, merged, max_per_k=gap_b.MAX_CANDIDATES_PER_K)

            if use_gap_b and blocks_by_k:
                _refresh_diverse_pool()

            # 3. Phase C2: edge-profile block composition (wrapped in try per B1)
            t_c2_0 = time.perf_counter()
            blocks = [blocks_by_k[k] for k in sorted(blocks_by_k)]

            def _compose_c2(target_n: int | None, fallback_budget: float) -> tuple[list[dict[str, Any]] | None, float, int, str, dict[str, Any] | None]:
                if use_gap_b and diverse_pool_by_k:
                    p, l_val, n_k, m_used, b_diag = gap_b.compose_with_diversity(
                        data,
                        diverse_pool_by_k,
                        blocks,
                        variants,
                        target_n=target_n,
                        ub=ub,
                        fallback_budget=fallback_budget,
                        deadline=work_deadline,
                    )
                    return p, l_val, n_k, m_used, b_diag
                p, l_val, n_k, m_used = parity.compose_blocks_c2(
                    data, blocks, variants, target_n=target_n, fallback_budget=fallback_budget, deadline=work_deadline
                )
                return p, l_val, n_k, m_used, None

            def run_c2_and_adopt(tag: str) -> list[dict[str, Any]]:
                nonlocal blocks, variants
                try:
                    blocks = [blocks_by_k[k] for k in sorted(blocks_by_k)]
                    if not blocks:
                        return []
                    variants = parity._prepare_block_variants(data, blocks)
                    placed, comp_len, comp_n, method, b_diag_fit = _compose_c2(target_n=None, fallback_budget=5.0)
                    c2_info[tag] = {
                        "n": comp_n,
                        "length": round(comp_len, 2) if math.isfinite(comp_len) else None,
                        "method": method,
                    }
                    if b_diag_fit is not None:
                        log.setdefault("gap_b", {})[f"{tag}_fit"] = b_diag_fit
                    if placed is not None and comp_len <= float(data["L"]) + 1e-6:
                        doc = st.warm_doc(data, placed, comp_n)
                        update_incumbent(sb.to_output(data, doc), "c2_blocks")
                    if best_n + 1 <= ub:
                        p_plus, len_plus, n_plus, m_plus, b_diag_p1 = _compose_c2(target_n=best_n + 1, fallback_budget=2.0)
                        if b_diag_p1 is not None:
                            log.setdefault("gap_b", {})[f"{tag}_plus1"] = b_diag_p1
                        if p_plus is not None and n_plus == best_n + 1 and len_plus <= float(data["L"]) + 1e-6:
                            doc_p = st.warm_doc(data, p_plus, n_plus)
                            if update_incumbent(sb.to_output(data, doc_p), "c2_profile_plus1"):
                                c2_info[f"{tag}_plus1"] = {"n": n_plus, "length": round(len_plus, 2), "method": m_plus}
                    return variants
                except Exception as exc:  # noqa: BLE001
                    c2_info[f"{tag}_error"] = f"{type(exc).__name__}: {exc}"
                    return variants

            if blocks and best_n < ub:
                run_c2_and_adopt("r1")
            timings["c2_s"] = round(time.perf_counter() - t_c2_0, 3)
            log["c2"] = c2_info
            n_after_c2r1 = int(best_n)

            # B4: check if C2 reached U
            if ub >= 1 and best_n >= ub:
                reached_ub = True
                log["reached_ub"] = True

            # 4. Phase C3: conditional compression (or adaptive T / two-stage E)
            t_c3_0 = time.perf_counter()
            if blocks and best_n + 1 <= ub and not reached_ub:
                try:
                    rem = work_deadline - time.perf_counter()
                    t_ex0 = time.perf_counter()
                    p_n1, len_n1, n_n1, m_n1, b_diag_n1 = _compose_c2(target_n=best_n + 1, fallback_budget=2.0)
                    timings["excess_check_s"] = round(time.perf_counter() - t_ex0, 3)
                    can_c3, excess_n1 = parity.should_run_c3(len_n1, float(data["L"]))
                    excess_n1_after_c2r1 = float(excess_n1) if math.isfinite(excess_n1) else None
                    log["c3_initial_excess"] = round(excess_n1, 6) if math.isfinite(excess_n1) else None
                    if b_diag_n1 is not None:
                        L_f = float(data["L"])
                        orig_l = b_diag_n1.get("orig_len")
                        after_l = b_diag_n1.get("after_len")
                        log.setdefault("gap_b", {})["n1_strip"] = {
                            **b_diag_n1,
                            "excess_before": round(orig_l / L_f - 1.0, 6) if orig_l is not None else None,
                            "excess_after": round(after_l / L_f - 1.0, 6) if after_l is not None else None,
                        }

                    def _run_c3_loop(initial_override: tuple[list[dict[str, Any]] | None, float, int, str] | None, max_ex: float) -> None:
                        nonlocal c3_ran, reached_ub
                        attempt_idx = 0
                        while best_n + 1 <= ub:
                            rem_now = work_deadline - time.perf_counter()
                            min_needed = C3_MIN_RUN_S if attempt_idx == 0 else max(C3_MIN_RUN_S, C3_N2_MIN_SECONDS)
                            if rem_now < min_needed:
                                break
                            target = best_n + 1
                            ov = initial_override if (attempt_idx == 0 and initial_override is not None and initial_override[2] == target) else None
                            if ov is None and use_gap_b and diverse_pool_by_k:
                                pp, ll, nn, mm, _ = _compose_c2(target_n=target, fallback_budget=2.0)
                                ov = (pp, ll, nn, mm)
                            out_c3, ev = _run_c3_attempt_i1(
                                data,
                                blocks,
                                variants,
                                target,
                                seconds=rem_now,
                                seed=seed + 500 + attempt_idx,
                                folder=folder / f"c3_{attempt_idx}",
                                deadline=work_deadline,
                                final_deadline=hard_deadline,
                                use_i1d=use_i1d,
                                use_i1c=use_i1c,
                                workers=workers,
                                use_gap_e=use_gap_e,
                                placed_override=ov,
                                max_excess=max_ex,
                            )
                            c3_events.append(ev)
                            if ev.get("ran"):
                                c3_ran = True
                            attempt_idx += 1
                            cand_src = ("c3_gap_e" if use_gap_e else "c3_i1d") if use_i1d else "c3_grow"
                            if out_c3 is not None and time.perf_counter() < hard_deadline and update_incumbent(out_c3, cand_src):
                                if ub >= 1 and best_n >= ub:
                                    reached_ub = True
                                    log["reached_ub"] = True
                                    break
                                continue
                            break

                    n1_ov = (p_n1, len_n1, n_n1, m_n1) if use_gap_b else None

                    if use_gap_t:
                        c1_prog = gap_t.compute_c1_progress(blocks_by_k)
                        t_dec = gap_t.decide_post_c2_action(
                            npk=npk,
                            ub=ub,
                            best_n=best_n,
                            excess_n1=excess_n1,
                            c1_progress=c1_prog,
                            rem_work_s=rem,
                            early_exit_excess=early_exit_excess,
                        )
                        log.setdefault("gap_t", {}).update({"c1_progress": c1_prog, "decision": t_dec})
                        act = t_dec["action"]
                        if act == "early_exit":
                            early_exit_triggered = True
                            next_branch = "none"
                            log["early_exit"] = {"triggered": True, "reason": t_dec["reason"], "excess": float(excess_n1) if math.isfinite(excess_n1) else None}
                            c3_events.append({"target": best_n + 1, "ran": False, "early_exit": True, "gap_t_reason": t_dec["reason"], "excess": round(excess_n1, 6) if math.isfinite(excess_n1) else None})
                        elif act == "c3":
                            next_branch = "c3"
                            _run_c3_loop(n1_ov, max_ex=float(t_dec.get("c3_max_excess", C3_MAX_EXCESS)))
                        elif act == "focused_r2":
                            next_branch = "r2"
                            c1_extended = True
                            t_ext0 = time.perf_counter()
                            r2_end = min(work_deadline - 4.0, time.perf_counter() + float(t_dec["r2_budget_s"]))
                            r2_ks = [k for k in t_dec["r2_ks"] if k in ks] or ks[:2]
                            blocks_by_k, ev2 = build_blocks_c1_i1(
                                data,
                                r2_ks,
                                r2_end,
                                seed,
                                folder,
                                mode=c1_mode,
                                existing_blocks=blocks_by_k,
                                round_tag="r2",
                                use_i1a=use_i1a,
                                use_i1b=use_i1b,
                                workers=workers,
                                reject_reasons=reject_reasons,
                                pool_by_k=raw_pool_by_k if use_gap_b else None,
                            )
                            c1_events.extend(ev2)
                            timings["c1_r2_s"] = round(time.perf_counter() - t_ext0, 3)
                            if use_gap_b:
                                _refresh_diverse_pool()
                            t_c2r2_0 = time.perf_counter()
                            run_c2_and_adopt("r2")
                            timings["c2_r2_s"] = round(time.perf_counter() - t_c2r2_0, 3)
                            if ub >= 1 and best_n >= ub:
                                reached_ub = True
                                log["reached_ub"] = True
                            elif best_n + 1 <= ub:
                                p_r2, len_r2, n_r2, m_r2, _ = _compose_c2(target_n=best_n + 1, fallback_budget=2.0)
                                _, ex_r2 = parity.should_run_c3(len_r2, float(data["L"]))
                                log.setdefault("gap_t", {})["excess_after_focused_r2"] = round(ex_r2, 6) if math.isfinite(ex_r2) else None
                                post_cap = float(t_dec.get("post_r2_c3_max_excess", 0.011))
                                if math.isfinite(ex_r2) and ex_r2 <= post_cap + 1e-12 and (work_deadline - time.perf_counter()) >= C3_MIN_RUN_S:
                                    next_branch = "r2+c3"
                                    _run_c3_loop((p_r2, len_r2, n_r2, m_r2) if use_gap_b else None, max_ex=post_cap)
                    elif (
                        early_exit_excess is not None
                        and math.isfinite(excess_n1)
                        and excess_n1 > early_exit_excess + 1e-12
                    ):
                        early_exit_triggered = True
                        next_branch = "none"
                        log["early_exit"] = {
                            "triggered": True,
                            "threshold": early_exit_excess,
                            "excess": float(excess_n1),
                        }
                        c3_events.append(
                            {
                                "target": best_n + 1,
                                "ran": False,
                                "early_exit": True,
                                "threshold": early_exit_excess,
                                "excess": round(excess_n1, 6),
                            }
                        )
                    elif not can_c3 and rem >= 12.0:
                        next_branch = "r2"
                        c1_extended = True
                        t_ext0 = time.perf_counter()
                        ext_deadline = work_deadline - 4.0
                        blocks_by_k, ev2 = build_blocks_c1_i1(
                            data,
                            ks,
                            ext_deadline,
                            seed,
                            folder,
                            mode=c1_mode,
                            existing_blocks=blocks_by_k,
                            round_tag="r2",
                            use_i1a=use_i1a,
                            use_i1b=use_i1b,
                            workers=workers,
                            reject_reasons=reject_reasons,
                            pool_by_k=raw_pool_by_k if use_gap_b else None,
                        )
                        c1_events.extend(ev2)
                        timings["c1_r2_s"] = round(time.perf_counter() - t_ext0, 3)
                        if use_gap_b:
                            _refresh_diverse_pool()
                        t_c2r2_0 = time.perf_counter()
                        run_c2_and_adopt("r2")
                        timings["c2_r2_s"] = round(time.perf_counter() - t_c2r2_0, 3)
                        c3_events.append(
                            {
                                "target": best_n + 1,
                                "ran": False,
                                "reallocated_to_c1": True,
                                "excess": round(excess_n1, 6) if math.isfinite(excess_n1) else None,
                            }
                        )
                        if ub >= 1 and best_n >= ub:
                            reached_ub = True
                            log["reached_ub"] = True
                    elif can_c3 and rem >= C3_MIN_RUN_S:
                        next_branch = "c3"
                        _run_c3_loop(n1_ov, max_ex=C3_MAX_EXCESS)
                except Exception as exc:  # noqa: BLE001
                    c3_events.append({"target": best_n + 1, "ran": False, "error": f"{type(exc).__name__}: {exc}"})

            timings["c3_s"] = round(time.perf_counter() - t_c3_0, 3)

            # Fallback when baseline + C1/C2/C3 still produced 0 kits
            if not best.get("placements") and not reached_ub:
                _invoke_legacy("timed_original_default")

    log["c1_events"] = c1_events
    log["c1_reject_reasons"] = dict(reject_reasons)
    if proxy_reject_reasons:
        log["c1_proxy_reject_reasons"] = dict(proxy_reject_reasons)
    log["c1_extended"] = c1_extended
    log["blocks"] = [
        {"k": b["k"], "length": round(b["length"], 2), "kits_per_m": round(1000.0 * b["k"] / b["length"], 4)}
        for b in blocks
    ]
    log["c3"] = c3_events
    log["c3_ran"] = c3_ran

    # 5. Final reserve (hard stop at hard_deadline = 107.0s):
    t_fin0 = time.perf_counter()
    jitter_info: dict[str, Any] = {"applied": False}
    if src not in ("baseline", "legacy_fallback", "sparrow_check_fallback", "timed_original_default") and best.get("placements") and time.perf_counter() < hard_deadline - 1.5:
        try:
            cand_j, jmeta = safety.micro_jitter(data, best, seed, deadline=hard_deadline - 0.5)
            if time.perf_counter() < hard_deadline:
                ok_j, vj, aud_j = parity.check_with_margin(data, cand_j)
                if ok_j and int(vj.get("n", 0)) == best_n and time.perf_counter() < hard_deadline:
                    best, best_v, best_audit = cand_j, vj, aud_j
                    jitter_info = jmeta
                    write_atomic(best)
                else:
                    jitter_info = {"applied": False, "discarded_after_final_deadline": True}
            else:
                jitter_info = {"applied": False, "discarded_after_final_deadline": True}
        except Exception as exc:  # noqa: BLE001
            jitter_info = {"applied": False, "error": str(exc)}

    if time.perf_counter() < hard_deadline:
        ok_final, best_v, best_audit = parity.check_with_margin(data, best)
        if not ok_final:
            best, best_v, best_audit = parity.safe_baseline(data)
            best_n = int(best_v.get("n", 0))
            t_reach_final_n = round(time.perf_counter() - start, 3)
            src = "baseline_fallback"
        write_atomic(best)
    elif out_p is not None and not out_p.exists():
        write_atomic(best)
    timings["final_s"] = round(time.perf_counter() - t_fin0, 3)
    elapsed = time.perf_counter() - start
    timings["total_s"] = round(elapsed, 3)
    n_final = int(best_v.get("n", 0))

    meta = dict(
        best_v,
        source=src,
        c1_mode=c1_mode,
        smallkit_used=bool(smallkit_used),
        flags=flags,
        gap_flags=gap_flags,
        workers=workers,
        sparrow_ok=log.get("sparrow_ok", True),
        c1_reject_reasons=dict(reject_reasons),
        c3_ran=c3_ran,
        c1_extended=c1_extended,
        c4_exact_geom=not use_i1d,
        n_after_c2r1=n_after_c2r1,
        excess_n1_after_c2r1=excess_n1_after_c2r1,
        next_branch=next_branch,
        n_final=n_final,
        t_reach_final_n=t_reach_final_n,
        early_exit_excess=early_exit_excess,
        early_exit_triggered=early_exit_triggered,
        internal_budget=internal_budget,
        timings=timings,
        jitter=jitter_info,
        margin=best_audit,
        elapsed=elapsed,
        log=log,
    )
    return best, meta


def solve(
    data: dict[str, Any],
    budget: float = 120.0,
    seed: int = 42,
    workdir: Path | str | None = None,
    output_path: Path | str | None = None,
    c1_mode: str = DEFAULT_C1_MODE,
    max_pieces: int = 96,
    use_i1a: bool = True,
    use_i1b: bool = True,
    use_i1c: bool = True,
    use_i1d: bool = True,
    threads: int | None = None,
    early_exit_excess: float | None = None,
    use_gap_b: bool = False,
    use_gap_e: bool = False,
    use_gap_t: bool = False,
    use_gap_l: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if early_exit_excess is not None:
        early_exit_excess = float(early_exit_excess)
        if not math.isfinite(early_exit_excess) or early_exit_excess < 0.0:
            raise ValueError(f"early_exit_excess must be finite and >= 0, got {early_exit_excess!r}")
    start = time.perf_counter()
    out_p = Path(output_path) if output_path is not None else None
    folder = Path(workdir or "work")
    folder.mkdir(parents=True, exist_ok=True)

    # B2: Fast check for pieces that cannot fit the sheet in any rotation
    fits_all, bad_ids = all_pieces_fit_sheet(data)
    if not fits_all:
        empty: dict[str, Any] = {"placements": []}
        parity.atomic_write_json(out_p, empty)
        _, v_empty, aud_empty = parity.check_with_margin(data, empty)
        elapsed = time.perf_counter() - start
        meta = dict(
            v_empty,
            source="unplaceable_fast_exit",
            c1_mode=c1_mode,
            smallkit_used=False,
            flags={"i1a": bool(use_i1a), "i1b": bool(use_i1b), "i1c": bool(use_i1c), "i1d": bool(use_i1d)},
            workers=resolve_workers(threads),
            sparrow_ok=True,
            c1_reject_reasons={},
            c3_ran=False,
            c1_extended=False,
            c4_exact_geom=not use_i1d,
            n_after_c2r1=None,
            excess_n1_after_c2r1=None,
            next_branch="none",
            n_final=int(v_empty.get("n", 0)),
            t_reach_final_n=round(elapsed, 3),
            early_exit_excess=early_exit_excess,
            early_exit_triggered=False,
            internal_budget=float(budget),
            timings={"total_s": round(elapsed, 3)},
            jitter={"applied": False},
            margin=aud_empty,
            elapsed=elapsed,
            log={"unplaceable_pieces": bad_ids, "c1_reject_reasons": {}, "sparrow_ok": True, "early_exit_excess": early_exit_excess},
        )
        return empty, meta

    # B3: When W > L, solve on swapped W x L (proper -90 deg rotation) and transform output back
    if float(data["W"]) > float(data["L"]):
        orig_L = float(data["L"])
        swapped_data = rotate_instance_w_gt_l(data)
        best_rot, meta_rot = _solve_core(
            swapped_data,
            budget=budget,
            seed=seed,
            workdir=folder / "swapped",
            output_path=out_p,
            c1_mode=c1_mode,
            max_pieces=max_pieces,
            use_i1a=use_i1a,
            use_i1b=use_i1b,
            use_i1c=use_i1c,
            use_i1d=use_i1d,
            threads=threads,
            early_exit_excess=early_exit_excess,
            use_gap_b=use_gap_b,
            use_gap_e=use_gap_e,
            use_gap_t=use_gap_t,
            use_gap_l=use_gap_l,
            output_transform=lambda cand: unrotate_output_w_gt_l(cand, orig_L),
        )
        best_orig = unrotate_output_w_gt_l(best_rot, orig_L)
        ok_orig, v_orig, aud_orig = parity.check_with_margin(data, best_orig)
        if ok_orig:
            parity.atomic_write_json(out_p, best_orig)
            meta_out = dict(meta_rot)
            meta_out.update(v_orig)
            meta_out["n_final"] = int(v_orig.get("n", 0))
            meta_out["margin"] = aud_orig
            meta_out["w_gt_l_swapped"] = True
            meta_out.setdefault("log", {})["w_gt_l_swapped"] = True
            return best_orig, meta_out

        # Swapped result failed original checker -> fall back to unswapped path with remaining budget
        rem_budget = max(1.0, float(budget) - (time.perf_counter() - start))
        best_fb, meta_fb = _solve_core(
            data,
            budget=rem_budget,
            seed=seed,
            workdir=folder / "unswapped_fallback",
            output_path=out_p,
            c1_mode=c1_mode,
            max_pieces=max_pieces,
            use_i1a=use_i1a,
            use_i1b=use_i1b,
            use_i1c=use_i1c,
            use_i1d=use_i1d,
            threads=threads,
            early_exit_excess=early_exit_excess,
            use_gap_b=use_gap_b,
            use_gap_e=use_gap_e,
            use_gap_t=use_gap_t,
            use_gap_l=use_gap_l,
        )
        meta_fb["w_gt_l_swapped"] = False
        meta_fb.setdefault("log", {})["w_gt_l_swap_failed_original_checker"] = True
        return best_fb, meta_fb

    return _solve_core(
        data,
        budget=budget,
        seed=seed,
        workdir=folder,
        output_path=out_p,
        c1_mode=c1_mode,
        max_pieces=max_pieces,
        use_i1a=use_i1a,
        use_i1b=use_i1b,
        use_i1c=use_i1c,
        use_i1d=use_i1d,
        threads=threads,
        early_exit_excess=early_exit_excess,
        use_gap_b=use_gap_b,
        use_gap_e=use_gap_e,
        use_gap_t=use_gap_t,
        use_gap_l=use_gap_l,
    )


def _extract_output_arg(argv: list[str]) -> Path | None:
    for i, tok in enumerate(argv):
        if tok == "--output" and i + 1 < len(argv):
            return Path(argv[i + 1])
        if tok.startswith("--output="):
            return Path(tok.split("=", 1)[1])
    return None


def _has_valid_existing_output(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(obj, dict) and isinstance(obj.get("placements"), list)
    except Exception:  # noqa: BLE001
        return False


def main() -> int:
    out_hint = _extract_output_arg(sys.argv[1:])
    try:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--input", required=True)
        parser.add_argument("--output", required=True)
        parser.add_argument("--budget", type=float, default=120.0)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--threads", type=int, default=None)
        parser.add_argument("--c1-mode", default=DEFAULT_C1_MODE, choices=["A", "B"])
        parser.add_argument("--max-block-pieces", type=int, default=96)
        parser.add_argument("--i1a", action=argparse.BooleanOptionalAction, default=True, help="Enable I1a STEP3 parameters")
        parser.add_argument("--i1b", action=argparse.BooleanOptionalAction, default=True, help="Enable I1b padded block strip height")
        parser.add_argument("--i1c", action=argparse.BooleanOptionalAction, default=True, help="Enable I1c ~105s wall budget")
        parser.add_argument("--i1d", action=argparse.BooleanOptionalAction, default=True, help="Enable I1d V2p-s1005 C3 compression")
        parser.add_argument(
            "--early-exit-excess",
            type=float,
            default=None,
            help="Exit after C2 round 1 (skipping r2/C3) if the (n+1)-kit strip excess > X (default: disabled)",
        )
        parser.add_argument("--gap-b", action=argparse.BooleanOptionalAction, default=False, help="Enable gap_1216 B: block diversity + shift DP")
        parser.add_argument("--gap-e", action=argparse.BooleanOptionalAction, default=False, help="Enable gap_1216 E: two-stage C3 compression")
        parser.add_argument("--gap-t", action=argparse.BooleanOptionalAction, default=False, help="Enable gap_1216 T: adaptive time budgeting")
        parser.add_argument("--gap-l", action=argparse.BooleanOptionalAction, default=False, help="Enable gap_1216 L: local destroy-and-repack")
        args = parser.parse_args()

        out = Path(args.output)
        out_hint = out
        out.parent.mkdir(parents=True, exist_ok=True)
        data = json.loads(Path(args.input).read_text(encoding="utf-8-sig"))
        best, meta = solve(
            data,
            budget=args.budget,
            seed=args.seed,
            workdir=out.parent / "work",
            output_path=out,
            c1_mode=args.c1_mode,
            max_pieces=args.max_block_pieces,
            use_i1a=args.i1a,
            use_i1b=args.i1b,
            use_i1c=args.i1c,
            use_i1d=args.i1d,
            threads=args.threads,
            early_exit_excess=args.early_exit_excess,
            use_gap_b=args.gap_b,
            use_gap_e=args.gap_e,
            use_gap_t=args.gap_t,
            use_gap_l=args.gap_l,
        )
        parity.atomic_write_json(out, best)
        out.with_suffix(".metrics.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        print(json.dumps({k: v for k, v in meta.items() if k != "log"}, default=str), flush=True)
        return 0
    except BaseException:  # noqa: BLE001
        traceback.print_exc(file=sys.stderr)
        if out_hint is not None and not _has_valid_existing_output(out_hint):
            try:
                parity.atomic_write_json(out_hint, {"placements": []})
            except Exception:  # noqa: BLE001
                traceback.print_exc(file=sys.stderr)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
