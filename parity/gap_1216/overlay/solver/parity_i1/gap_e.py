"""Direction E: Two-stage C3 compression (fast proxy -> conditional exact geometry polish).

Stage 1: Fast compress-only (`exact_geom=False`, `pad_warm`, `sep=1.005`) with ~60% of C3 budget.
         If Stage 1 already fits `<= L` and passes original checker + margin >= 1.0001 mm, return immediately.
Stage 2: Triggered ONLY if Stage 1 did not yet fit, residual excess is close to target (`<= 0.8%`),
         and sufficient C3 budget remains (`>= 12 s` before work_deadline).
         Restarts from the best valid unpadded layout (`pad_warm`, `sep=1.005`, `exact_geom=True`),
         explicitly subtracting IO reserve (3 s), validating unpadded geometry + original checker + margin
         + micro-jitter rescue, and safely reverting to the valid incumbent on any failure.
"""
from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Callable

import parity
import sblocks as sb
import sparrow_tile as st

E_STAGE1_FRAC = 0.60
E_MIN_SPLIT_S = 20.0
E_STAGE2_MIN_S = 12.0
E_STAGE2_MAX_EXCESS = 0.008  # 0.8% residual excess (~48 mm on 6000 mm sheet)
E_STAGE2_IO_RESERVE = 3


def should_run_stage2(
    residual_excess: float,
    rem_seconds: float,
    max_excess: float = E_STAGE2_MAX_EXCESS,
    min_seconds: float = E_STAGE2_MIN_S,
) -> tuple[bool, str]:
    """Decide whether Stage 2 exact-geometry polish should run."""
    if not math.isfinite(residual_excess) or residual_excess <= 0.0:
        return False, "not_positive_excess"
    if residual_excess > max_excess + 1e-12:
        return False, f"residual_excess>{max_excess:.2%}"
    if rem_seconds < min_seconds:
        return False, f"rem<{min_seconds:.1f}s"
    return True, "ok"


def _check_unpadded_strip_valid(
    data: dict[str, Any],
    items: list[dict[str, Any]],
    target_n: int,
    normalize_fn: Callable,
    y_bounds_fn: Callable,
) -> tuple[bool, list[dict[str, Any]], float, str]:
    """Verify unpadded strip on a widened sheet before using it as a Stage 2 warm start."""
    norm_items, end_len, _, _ = normalize_fn(data, items)
    if not norm_items or not math.isfinite(end_len) or end_len <= 0.0:
        return False, norm_items, math.inf, "invalid_extent"
    y_ok, _, _ = y_bounds_fn(data, norm_items, tol=1e-6)
    if not y_ok:
        return False, norm_items, end_len, "y_bounds_exceeded"
    wide_L = int(math.ceil(max(float(data["L"]), end_len + 10.0)))
    wide_data = dict(data, L=wide_L)
    sdoc = st.warm_doc(wide_data, norm_items, target_n)
    out = sb.to_output(wide_data, sdoc)
    ok, v, _ = parity.check_with_margin(wide_data, out, required_margin=1.0001)
    if not ok or int(v.get("n", 0)) != target_n:
        errs = (v.get("errors") or ["margin_or_checker_fail"])[:2]
        return False, norm_items, end_len, f"strip_invalid:{errs[0]}"
    return True, norm_items, end_len, "ok"


def run_two_stage_c3(
    data: dict[str, Any],
    placed: list[dict[str, Any]],
    start_length: float,
    target_n: int,
    rem_sparrow: float,
    seed: int,
    folder: Path,
    deadline: float,
    final_deadline: float | None,
    workers: int,
    sep: float,
    pad_fn: Callable,
    unpad_items_fn: Callable,
    normalize_fn: Callable,
    y_bounds_fn: Callable,
    validate_jitter_fn: Callable,
    run_sparrow_fn: Callable,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Run two-stage C3 compression (fast proxy -> conditional exact geometry)."""
    L = float(data["L"])
    event: dict[str, Any] = {
        "target": int(target_n),
        "start_width": round(float(start_length), 3),
        "excess": round(float(start_length) / L - 1.0, 6),
        "mode": "gap_e_two_stage",
        "ran": False,
        "stage1": {},
        "stage2_triggered": False,
        "stage2": {},
    }

    # Budget split: reserve Stage 2 time only when total C3 budget >= E_MIN_SPLIT_S
    if rem_sparrow >= E_MIN_SPLIT_S:
        s1_budget = max(8.0, min(rem_sparrow - E_STAGE2_MIN_S, rem_sparrow * E_STAGE1_FRAC))
    else:
        s1_budget = rem_sparrow

    # ---------------- Stage 1: Fast compress-only (exact_geom=False) ----------------
    sdoc1 = st.warm_doc(data, placed, target_n)
    sdoc1["solution"]["strip_width"] = float(max(start_length, float(sdoc1["solution"]["strip_width"])))
    sdoc1["min_item_separation"] = float(sep)
    padded1 = pad_fn(sdoc1, sep=sep)

    res1, info1 = run_sparrow_fn(
        padded1,
        folder / "s1_fast",
        seconds=s1_budget,
        seed=seed,
        workers=workers,
        target_width=None,
        shrink_step=None,
        compress_only=True,
        exact_geom=False,
        tune_params=None,
        compress_io_reserve=2,
    )
    event["ran"] = True
    event["stage1"] = dict(info1)
    event["min_item_separation"] = float(sep)

    best_items = placed
    best_len = float(start_length)
    best_from = "initial"

    if final_deadline is not None and time.perf_counter() >= final_deadline:
        event.update(fit=False, valid=False, reason="final_deadline_exceeded")
        return None, event

    if res1 is not None and "solution" in res1:
        try:
            unp1 = unpad_items_fn(res1["solution"]["layout"]["placed_items"], sep=sep)
            out1, v1 = validate_jitter_fn(
                data, unp1, target_n=target_n, seed=seed, deadline=final_deadline
            )
            event["stage1"].update(v1)
            if out1 is not None:
                event.update(v1)
                event["won_stage"] = "stage1"
                return out1, event
            # Even if > L, check whether unpadded Stage 1 layout is a strictly shorter valid warm start
            s1_ok, s1_norm, s1_len, s1_reason = _check_unpadded_strip_valid(
                data, unp1, target_n, normalize_fn, y_bounds_fn
            )
            event["stage1"]["strip_valid"] = s1_ok
            event["stage1"]["strip_reason"] = s1_reason
            event["stage1"]["end_width"] = round(s1_len, 3) if math.isfinite(s1_len) else None
            if s1_ok and s1_len < best_len - 1e-4:
                best_items = s1_norm
                best_len = s1_len
                best_from = "stage1"
        except Exception as exc:  # noqa: BLE001
            event["stage1"]["error"] = f"{type(exc).__name__}:{exc}"
    else:
        event["stage1"]["error"] = "sparrow_no_solution"

    # ---------------- Stage 2 gate: close to target + enough time ----------------
    rem_s2 = float(deadline) - time.perf_counter()
    res_excess = best_len / L - 1.0
    run_s2, s2_why = should_run_stage2(res_excess, rem_s2)
    event["stage2_triggered"] = bool(run_s2)
    event["stage2_gate"] = {
        "best_from": best_from,
        "best_width": round(best_len, 3),
        "residual_excess": round(res_excess, 6),
        "rem_s2": round(rem_s2, 3),
        "reason": s2_why,
    }
    if not run_s2:
        event.update(fit=False, valid=False, end_width=round(best_len, 3), reason=f"stage2_skipped:{s2_why}")
        return None, event

    # ---------------- Stage 2: Exact geometry compress-only from best valid layout ----------------
    sdoc2 = st.warm_doc(data, best_items, target_n)
    sdoc2["solution"]["strip_width"] = float(max(best_len, float(sdoc2["solution"]["strip_width"])))
    sdoc2["min_item_separation"] = float(sep)
    padded2 = pad_fn(sdoc2, sep=sep)

    res2, info2 = run_sparrow_fn(
        padded2,
        folder / "s2_exact",
        seconds=rem_s2,
        seed=seed + 1000,
        workers=workers,
        target_width=None,
        shrink_step=None,
        compress_only=True,
        exact_geom=True,
        tune_params=None,
        compress_io_reserve=E_STAGE2_IO_RESERVE,
    )
    event["stage2"] = dict(info2)
    if final_deadline is not None and time.perf_counter() >= final_deadline:
        event.update(fit=False, valid=False, reason="final_deadline_exceeded")
        return None, event

    if res2 is None or "solution" not in res2:
        event["stage2"]["error"] = "sparrow_no_solution"
        event.update(fit=False, valid=False, end_width=round(best_len, 3), reason="stage2_no_solution")
        return None, event

    try:
        unp2 = unpad_items_fn(res2["solution"]["layout"]["placed_items"], sep=sep)
        out2, v2 = validate_jitter_fn(
            data, unp2, target_n=target_n, seed=seed + 1000, deadline=final_deadline
        )
        event["stage2"].update(v2)
        if out2 is not None:
            event.update(v2)
            event["won_stage"] = "stage2"
            return out2, event
        event.update(
            fit=bool(v2.get("fit", False)),
            valid=False,
            end_width=v2.get("end_width", round(best_len, 3)),
            reason=v2.get("reason", "stage2_invalid_or_unfit"),
        )
        return None, event
    except Exception as exc:  # noqa: BLE001
        event["stage2"]["error"] = f"{type(exc).__name__}:{exc}"
        event.update(fit=False, valid=False, end_width=round(best_len, 3), reason="stage2_exception")
        return None, event
