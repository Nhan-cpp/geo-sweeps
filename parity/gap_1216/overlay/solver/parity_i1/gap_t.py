"""Direction T: Adaptive time budgeting using npk, U, excess, C1/C3 progress, and remaining time.

Never increases total budget (strictly <= 103s work / <= 107s hard) and does NOT blindly raise
C1 to 72s. Instead:
  1. Allocates C1 duration adaptively by instance complexity (54-60s) and weights per-k slots
     by sqrt(k) so heavier multi-kit blocks (k=3,4) get proportionally more search time within
     the same C1 budget.
  2. After C2 r1, decides among `early_exit`, `c3`, or `focused_r2_then_c3` using (npk, U,
     best_n, excess_n1, c1_scaling_gain, remaining_time), investing selectively on borderline
     cases (1.0% < excess <= 2.3%) while exiting early on far cases to keep mean wall <= 75s.
"""
from __future__ import annotations

import math
from typing import Any


def choose_c1_schedule(
    npk: int,
    ub: int,
    ks: list[int],
    start: float,
    work_deadline: float,
    default_c1_end: float,
) -> tuple[float, list[float], dict[str, Any]]:
    """Compute adaptive C1 deadline (<= default_c1_end) and per-k time weights (sqrt(k))."""
    base_dur = max(0.0, float(default_c1_end) - float(start))
    npk_i = max(1, int(npk))
    ub_i = max(1, int(ub))

    # Never exceed base C1 duration (60s on 120s budget); trim slightly on low-U / light kits
    if ub_i <= 14 or npk_i <= 10:
        scale = 0.90  # ~54s on 60s
    elif ub_i <= 22 and npk_i <= 16:
        scale = 0.95  # ~57s on 60s
    else:
        scale = 1.00  # 60s on dense high-U kits

    c1_dur = min(base_dur, max(5.0, base_dur * scale)) if base_dur >= 5.0 else base_dur
    c1_end = min(float(start) + c1_dur, float(work_deadline) - 10.0)

    # Weight slots by sqrt(k) so k=3,4 get more time than k=1 inside the exact same C1 budget
    if not ks:
        weights: list[float] = []
    else:
        raw_w = [math.sqrt(max(1.0, float(k))) for k in ks]
        s_w = sum(raw_w)
        weights = [w / s_w for w in raw_w]

    info = {
        "npk": npk_i,
        "ub": ub_i,
        "c1_dur_s": round(max(0.0, c1_end - float(start)), 2),
        "c1_scale": scale,
        "slot_weights": [round(w, 4) for w in weights],
    }
    return c1_end, weights, info


def compute_c1_progress(blocks_by_k: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Measure how much larger blocks improved packing density (kits/m) over k=1."""
    if not blocks_by_k:
        return {"n_blocks": 0, "density_gain_vs_k1": 0.0, "top_ks": []}
    densities = {
        int(k): float(k) / max(1e-6, float(b["length"]))
        for k, b in blocks_by_k.items()
    }
    sorted_ks = sorted(densities.keys(), key=lambda k: (-densities[k], -k))
    min_k = min(densities.keys())
    best_d = densities[sorted_ks[0]]
    base_d = densities[min_k]
    gain = (best_d - base_d) / max(1e-9, base_d)
    return {
        "n_blocks": len(blocks_by_k),
        "best_k": int(sorted_ks[0]),
        "density_gain_vs_k1": round(gain, 6),
        "top_ks": sorted_ks[:2],
    }


def decide_post_c2_action(
    npk: int,
    ub: int,
    best_n: int,
    excess_n1: float,
    c1_progress: dict[str, Any],
    rem_work_s: float,
    early_exit_excess: float | None = 0.01,
) -> dict[str, Any]:
    """Decide post-C2 action: `c3`, `focused_r2`, or `early_exit`.

    Returns dict with keys:
      - action: "c3" | "focused_r2" | "early_exit"
      - r2_budget_s: float (only for focused_r2)
      - r2_ks: list[int] (top 2 densest ks)
      - post_r2_c3_max_excess: float (excess gate to trigger follow-up C3 after focused_r2)
      - reason: str
    """
    base_thr = 0.01 if early_exit_excess is None else float(early_exit_excess)
    if not math.isfinite(excess_n1):
        return {"action": "early_exit", "reason": "nonfinite_excess"}
    if best_n >= ub:
        return {"action": "early_exit", "reason": "reached_ub"}
    if rem_work_s < 5.0:
        return {"action": "early_exit", "reason": "no_rem_time"}

    headroom = max(0, int(ub) - int(best_n))
    gain = float(c1_progress.get("density_gain_vs_k1", 0.0))
    top_ks = list(c1_progress.get("top_ks") or [])

    # 1. Standard close-to-target zone (<= base_thr = 1.0%): always run C3
    if excess_n1 <= base_thr + 1e-12:
        return {
            "action": "c3",
            "c3_max_excess": base_thr,
            "reason": f"excess<=base({base_thr:.2%})",
        }

    # 2. Adaptive C3 extension (1.0% < excess <= 1.4%) when high-U / high-kit compressibility holds
    c3_adapt_cap = 0.014 if (int(ub) >= 18 and headroom >= 2) else 0.012
    if excess_n1 <= c3_adapt_cap + 1e-12 and rem_work_s >= 18.0:
        return {
            "action": "c3",
            "c3_max_excess": c3_adapt_cap,
            "reason": f"adaptive_c3(excess={excess_n1:.4f}<={c3_adapt_cap:.4f},ub={ub})",
        }

    # 3. Borderline zone (c3_adapt_cap < excess <= 2.3%): short focused C1 r2 on top 2 ks + follow-up C3 if tightened
    r2_cap = 0.023 if (gain >= 0.012 and headroom >= 2) else 0.018
    if excess_n1 <= r2_cap + 1e-12 and rem_work_s >= 26.0 and top_ks:
        r2_budget = min(16.0, max(10.0, rem_work_s * 0.40))
        return {
            "action": "focused_r2",
            "r2_budget_s": round(r2_budget, 2),
            "r2_ks": top_ks[:2],
            "post_r2_c3_max_excess": 0.011,
            "reason": f"focused_r2(excess={excess_n1:.4f}<={r2_cap:.4f},gain={gain:.4f})",
        }

    # 4. Far from n+1 -> early exit to keep mean wall time well below 75s
    return {
        "action": "early_exit",
        "reason": f"excess_far({excess_n1:.4f}>{r2_cap:.4f})",
    }
