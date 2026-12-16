"""Direction B: Block diversity pool (up to 3 distinct blocks/k) and true-shift sequence DP.

Keeps at most 3 non-duplicate valid candidates per k:
  - Always includes the shortest block for k.
  - Adds candidates with complementary left/right edge profiles (measured by real
    pairwise profile shift against shortest blocks and self-nesting).
  - Selects block sequences using exact pairwise-shift DP over (kits, last_state),
    always comparing against the original baseline C2 sequence and adopting only when
    verified strictly better (more kits, or same kits with shorter exact strip length).
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

import parity
import sblocks as sb
import sparrow_tile as st

MAX_CANDIDATES_PER_K = 3
DUP_LEN_TOL_MM = 1.0
DUP_PROFILE_L1_MM = 2.5


def _profile_distance(
    l1: np.ndarray,
    r1: np.ndarray,
    l2: np.ndarray,
    r2: np.ndarray,
) -> float:
    """Mean L1 difference between two (left, right) block profiles on shared finite slices."""
    m_l = np.isfinite(l1) & np.isfinite(l2)
    m_r = np.isfinite(r1) & np.isfinite(r2)
    diffs: list[float] = []
    if np.any(m_l):
        diffs.append(float(np.mean(np.abs(l1[m_l] - l2[m_l]))))
    if np.any(m_r):
        diffs.append(float(np.mean(np.abs(r1[m_r] - r2[m_r]))))
    if not diffs:
        return math.inf
    return float(sum(diffs) / len(diffs))


def _ensure_profiles(data: dict[str, Any], block: dict[str, Any]) -> dict[str, Any]:
    """Attach cached 0/180 edge profiles to a block candidate (non-mutating copy if needed)."""
    if "_prof_0" in block and "_prof_180" in block:
        return block
    l0, r0 = parity.compute_block_profile(data, block)
    l180, r180 = parity.flipped_profile_180(l0, r0, float(block["length"]))
    out = dict(block)
    out["_prof_0"] = (l0, r0)
    out["_prof_180"] = (l180, r180)
    return out


def is_duplicate_block(
    cand: dict[str, Any],
    existing: dict[str, Any],
    len_tol: float = DUP_LEN_TOL_MM,
    prof_tol: float = DUP_PROFILE_L1_MM,
) -> bool:
    """Return True if cand and existing represent nearly identical block geometry (up to 180 deg)."""
    if int(cand["k"]) != int(existing["k"]):
        return False
    if abs(float(cand["length"]) - float(existing["length"])) > len_tol:
        return False
    cl0, cr0 = cand["_prof_0"]
    el0, er0 = existing["_prof_0"]
    el180, er180 = existing["_prof_180"]
    d0 = _profile_distance(cl0, cr0, el0, er0)
    d180 = _profile_distance(cl0, cr0, el180, er180)
    return min(d0, d180) <= prof_tol


def _complementary_score(
    cand: dict[str, Any],
    ref_blocks: list[dict[str, Any]],
) -> float:
    """Lower is better: effective mated length combining self-pitch and cross-nesting with anchors."""
    c_len = float(cand["length"])
    c_profs = (cand["_prof_0"], cand["_prof_180"])
    # Self-nesting pitch (best 0/180 pairing of cand with itself)
    best_self = min(
        max(0.0, parity.pairwise_shift(r1, l2))
        for (_, r1) in c_profs
        for (l2, _) in c_profs
    )
    if not ref_blocks:
        return best_self

    # Best cross-nesting effective cost against shortest anchor blocks:
    # saving = (len(ref) + len(cand)) - (shift(ref, cand) + len(cand)) = len(ref) - shift(ref, cand)
    cross_costs: list[float] = []
    for ref in ref_blocks:
        r_len = float(ref["length"])
        r_profs = (ref["_prof_0"], ref["_prof_180"])
        best_r_to_c = min(
            max(0.0, parity.pairwise_shift(rr, cl))
            for (_, rr) in r_profs
            for (cl, _) in c_profs
        )
        best_c_to_r = min(
            max(0.0, parity.pairwise_shift(cr, rl))
            for (_, cr) in c_profs
            for (rl, _) in r_profs
        )
        # Effective per-block cost when alternating ref <-> cand: (shift(ref,cand) + shift(cand,ref)) - r_len
        alt_cost = best_r_to_c + best_c_to_r - r_len
        cross_costs.append(alt_cost)
    return min(best_self, min(cross_costs), c_len)


def select_diverse_pool(
    data: dict[str, Any],
    raw_pool_by_k: dict[int, list[dict[str, Any]]],
    max_per_k: int = MAX_CANDIDATES_PER_K,
) -> dict[int, list[dict[str, Any]]]:
    """Deduplicate and select up to max_per_k diverse blocks per k (always keeping shortest)."""
    prepared: dict[int, list[dict[str, Any]]] = {}
    anchors: list[dict[str, Any]] = []
    for k in sorted(raw_pool_by_k):
        cands = [_ensure_profiles(data, b) for b in raw_pool_by_k[k] if b is not None]
        cands.sort(key=lambda b: float(b["length"]))
        uniq: list[dict[str, Any]] = []
        for c in cands:
            if not any(is_duplicate_block(c, u) for u in uniq):
                uniq.append(c)
        if uniq:
            prepared[k] = uniq
            anchors.append(uniq[0])

    selected: dict[int, list[dict[str, Any]]] = {}
    for k, uniq in prepared.items():
        if len(uniq) <= max_per_k:
            selected[k] = uniq
            continue
        chosen = [uniq[0]]  # Slot 0: always shortest
        rest = uniq[1:]
        # Keep complementary edge-profile candidates (disallow extreme bloat > +6% over shortest)
        max_len = float(uniq[0]["length"]) * 1.06
        eligible = [b for b in rest if float(b["length"]) <= max_len] or rest
        eligible.sort(key=lambda b: (_complementary_score(b, anchors), float(b["length"])))
        chosen.extend(eligible[: max_per_k - 1])
        selected[k] = chosen
    return selected


def build_composite_subblocks(
    data: dict[str, Any],
    pool_by_k: dict[int, list[dict[str, Any]]],
    ks: list[int],
    validate_fn: Any,
) -> dict[int, list[dict[str, Any]]]:
    """Derive cheap diverse composite candidates (e.g. k=1+1 -> k=2, k=1+2 -> k=3) from existing blocks."""
    out: dict[int, list[dict[str, Any]]] = {k: list(v) for k, v in pool_by_k.items()}
    best_by_k = {k: v[0] for k, v in pool_by_k.items() if v}
    pairs_to_try = []
    for k_target in ks:
        for k1 in sorted(best_by_k):
            k2 = k_target - k1
            if k2 >= k1 and k2 in best_by_k:
                pairs_to_try.append((k_target, best_by_k[k1], best_by_k[k2]))

    for k_target, b1, b2 in pairs_to_try:
        try:
            two_blocks = [b1] if b1 is b2 else [b1, b2]
            vars_2 = parity._prepare_block_variants(data, two_blocks)
            counts = [2] if len(two_blocks) == 1 else [1, 1]
            seq = parity.optimize_order_and_orient(counts, vars_2)
            placed, length = parity.place_profile_sequence(data, seq, vars_2)
            if not placed or not math.isfinite(length):
                continue
            res = {
                "name": "kit",
                "min_item_separation": parity.SEP,
                "strip_height": float(data["W"]),
                "solution": {"strip_width": float(length), "layout": {"placed_items": placed}},
            }
            blk, _ = validate_fn(data, k_target, res)
            if blk is not None:
                blk["raw_solution"] = None
                out.setdefault(k_target, []).append(blk)
        except Exception:  # noqa: BLE001
            continue
    return out


def _dp_best_sequence_for_kits(
    variants: list[dict[str, Any]],
    target_n: int,
    top_k_end_states: int = 4,
) -> list[list[tuple[int, int]]]:
    """Exact DP on (kits_used, last_state) minimizing true pairwise-shift length for exact target_n.

    Returns up to top_k_end_states distinct candidate sequences ordered by DP objective.
    """
    if target_n <= 0 or not variants:
        return []
    n_types = len(variants)
    n_states = n_types * 2
    ks = np.array([int(variants[t]["k"]) for t in range(n_types)], dtype=np.int64)
    lengths = np.zeros(n_states, dtype=np.float64)
    shift_mat = np.zeros((n_states, n_states), dtype=np.float64)
    for t1 in range(n_types):
        for o1 in (0, 1):
            u = 2 * t1 + o1
            lengths[u] = float(variants[t1]["length"])
            for t2 in range(n_types):
                for o2 in (0, 1):
                    v = 2 * t2 + o2
                    shift_mat[u, v] = max(0.0, parity.pairwise_shift(variants[t1]["right"][o1], variants[t2]["left"][o2]))

    inf = math.inf
    dp = np.full((target_n + 1, n_states), inf, dtype=np.float64)
    prev_n = np.full((target_n + 1, n_states), -1, dtype=np.int64)
    prev_u = np.full((target_n + 1, n_states), -1, dtype=np.int64)

    for t in range(n_types):
        k = int(ks[t])
        if k <= target_n:
            for o in (0, 1):
                u = 2 * t + o
                dp[k, u] = 0.0

    for n_cur in range(1, target_n):
        row = dp[n_cur]
        finite_u = np.where(np.isfinite(row))[0]
        if finite_u.size == 0:
            continue
        for t_next in range(n_types):
            k_next = int(ks[t_next])
            n_next = n_cur + k_next
            if n_next > target_n:
                continue
            for o_next in (0, 1):
                v = 2 * t_next + o_next
                cand_costs = row[finite_u] + shift_mat[finite_u, v]
                best_idx = int(np.argmin(cand_costs))
                best_c = float(cand_costs[best_idx])
                if best_c < dp[n_next, v]:
                    dp[n_next, v] = best_c
                    prev_n[n_next, v] = n_cur
                    prev_u[n_next, v] = int(finite_u[best_idx])

    totals = dp[target_n] + lengths
    valid_end = [u for u in range(n_states) if math.isfinite(float(totals[u]))]
    if not valid_end:
        return []
    valid_end.sort(key=lambda u: float(totals[u]))

    seqs: list[list[tuple[int, int]]] = []
    seen_sigs: set[tuple[tuple[int, int], ...]] = set()
    for end_u in valid_end[: max(top_k_end_states * 2, 6)]:
        seq_rev: list[tuple[int, int]] = []
        cn = target_n
        cu = end_u
        while cn > 0 and cu >= 0:
            seq_rev.append((cu // 2, cu % 2))
            pn = int(prev_n[cn, cu])
            pu = int(prev_u[cn, cu])
            cn, cu = pn, pu
        seq_rev.reverse()
        sig = tuple(seq_rev)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            seqs.append(seq_rev)
            if len(seqs) >= top_k_end_states:
                break
    return seqs


def _dp_max_kits_fitting_L(
    variants: list[dict[str, Any]],
    sheet_L: float,
    ub: int,
) -> tuple[int, list[list[tuple[int, int]]]]:
    """Find largest n <= ub whose DP true-shift length <= sheet_L + 1e-6 (plus near-fit candidates)."""
    if ub <= 0 or not variants:
        return 0, []
    n_types = len(variants)
    n_states = n_types * 2
    ks = np.array([int(variants[t]["k"]) for t in range(n_types)], dtype=np.int64)
    lengths = np.zeros(n_states, dtype=np.float64)
    shift_mat = np.zeros((n_states, n_states), dtype=np.float64)
    for t1 in range(n_types):
        for o1 in (0, 1):
            u = 2 * t1 + o1
            lengths[u] = float(variants[t1]["length"])
            for t2 in range(n_types):
                for o2 in (0, 1):
                    v = 2 * t2 + o2
                    shift_mat[u, v] = max(0.0, parity.pairwise_shift(variants[t1]["right"][o1], variants[t2]["left"][o2]))

    inf = math.inf
    dp = np.full((ub + 1, n_states), inf, dtype=np.float64)
    prev_n = np.full((ub + 1, n_states), -1, dtype=np.int64)
    prev_u = np.full((ub + 1, n_states), -1, dtype=np.int64)

    for t in range(n_types):
        k = int(ks[t])
        if k <= ub:
            for o in (0, 1):
                dp[k, 2 * t + o] = 0.0

    best_fit_n = 0
    for n_cur in range(1, ub + 1):
        row = dp[n_cur]
        totals = row + lengths
        if float(np.min(totals)) <= sheet_L + 1e-6:
            best_fit_n = n_cur
        if n_cur >= ub:
            break
        finite_u = np.where(np.isfinite(row))[0]
        if finite_u.size == 0:
            continue
        for t_next in range(n_types):
            k_next = int(ks[t_next])
            n_next = n_cur + k_next
            if n_next > ub:
                continue
            for o_next in (0, 1):
                v = 2 * t_next + o_next
                cand_costs = row[finite_u] + shift_mat[finite_u, v]
                best_idx = int(np.argmin(cand_costs))
                best_c = float(cand_costs[best_idx])
                if best_c < dp[n_next, v]:
                    dp[n_next, v] = best_c
                    prev_n[n_next, v] = n_cur
                    prev_u[n_next, v] = int(finite_u[best_idx])

    if best_fit_n <= 0:
        return 0, []

    totals = dp[best_fit_n] + lengths
    valid_end = [u for u in range(n_states) if float(totals[u]) <= sheet_L + 1e-6]
    valid_end.sort(key=lambda u: float(totals[u]))
    seqs: list[list[tuple[int, int]]] = []
    for end_u in valid_end[:3]:
        seq_rev: list[tuple[int, int]] = []
        cn, cu = best_fit_n, end_u
        while cn > 0 and cu >= 0:
            seq_rev.append((cu // 2, cu % 2))
            cn, cu = int(prev_n[cn, cu]), int(prev_u[cn, cu])
        seq_rev.reverse()
        seqs.append(seq_rev)
    return best_fit_n, seqs


def compose_with_diversity(
    data: dict[str, Any],
    pool_by_k: dict[int, list[dict[str, Any]]],
    orig_blocks: list[dict[str, Any]],
    orig_variants: list[dict[str, Any]],
    target_n: int | None = None,
    ub: int | None = None,
    fallback_budget: float = 3.0,
    deadline: float | None = None,
) -> tuple[list[dict[str, Any]] | None, float, int, str, dict[str, Any]]:
    """Compose blocks using diverse pool with true pairwise-shift DP, always comparing vs original C2."""
    # 1. Always evaluate original C2 sequence first
    orig_placed, orig_len, orig_n, orig_method = parity.compose_blocks_c2(
        data, orig_blocks, orig_variants, target_n=target_n, fallback_budget=fallback_budget, deadline=deadline
    )

    pool_blocks = [b for k in sorted(pool_by_k) for b in pool_by_k[k]]
    diag: dict[str, Any] = {
        "candidates_per_k": {int(k): len(v) for k, v in sorted(pool_by_k.items())},
        "total_candidates": len(pool_blocks),
        "orig_n": int(orig_n),
        "orig_len": round(orig_len, 3) if math.isfinite(orig_len) else None,
        "after_n": int(orig_n),
        "after_len": round(orig_len, 3) if math.isfinite(orig_len) else None,
        "adopted": False,
    }
    if not pool_blocks:
        return orig_placed, orig_len, orig_n, orig_method, diag

    pool_variants = parity._prepare_block_variants(data, pool_blocks)
    L = float(data["L"])
    if ub is None:
        ub = int(math.floor(L * float(data["W"]) / parity.core.kit_area(data)))

    best_placed, best_len, best_n, best_method = orig_placed, orig_len, orig_n, orig_method

    def _try_seq(seq: list[tuple[int, int]], n_kits: int) -> bool:
        nonlocal best_placed, best_len, best_n, best_method
        if deadline is not None and time.perf_counter() >= deadline:
            return False
        placed, length = parity.place_profile_sequence(data, seq, pool_variants)
        if not placed or not math.isfinite(length):
            return False
        if target_n is None and length > L + 1e-6:
            return False
        # Only run checker if this candidate beats current best
        beats = (n_kits > best_n) or (n_kits == best_n and length < best_len - 1e-4)
        if not beats:
            return False
        check_L = L if target_n is None else max(L, math.ceil(length + 10.0))
        check_data = data if check_L == L else dict(data, L=int(check_L))
        doc = st.warm_doc(check_data, placed, n_kits)
        out = sb.to_output(check_data, doc)
        ok, verdict, _ = parity.check_with_margin(check_data, out)
        if ok and int(verdict.get("n", 0)) == n_kits:
            best_placed, best_len, best_n, best_method = placed, length, n_kits, "gap_b_dp"
            diag["adopted"] = True
            return True
        return False

    if target_n is not None:
        seqs = _dp_best_sequence_for_kits(pool_variants, int(target_n), top_k_end_states=4)
        for seq in seqs:
            _try_seq(seq, int(target_n))
    else:
        fit_n, seqs = _dp_max_kits_fitting_L(pool_variants, L, int(ub))
        if fit_n >= best_n and fit_n > 0:
            for seq in seqs:
                _try_seq(seq, fit_n)
        # Also test fit_n + 1 directly if DP slightly overestimated cumulative profile
        if fit_n + 1 <= int(ub):
            for seq in _dp_best_sequence_for_kits(pool_variants, fit_n + 1, top_k_end_states=2):
                _try_seq(seq, fit_n + 1)

    diag["after_n"] = int(best_n)
    diag["after_len"] = round(best_len, 3) if math.isfinite(best_len) else None
    if math.isfinite(orig_len) and math.isfinite(best_len):
        diag["saved_mm"] = round(orig_len - best_len, 3)
    return best_placed, best_len, best_n, best_method, diag
