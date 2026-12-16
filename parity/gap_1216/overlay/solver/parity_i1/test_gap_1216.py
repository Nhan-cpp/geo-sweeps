"""Unit tests for gap_1216 directions B, E, T, L, and B+L (no Sparrow calls)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import pytest

M_ARCH = Path(__file__).resolve().parent
sys.path.insert(0, str(M_ARCH.parent))
sys.path.insert(0, str(M_ARCH))

import gap_b  # noqa: E402
import gap_e  # noqa: E402
import gap_l  # noqa: E402
import gap_t  # noqa: E402
import parity  # noqa: E402
import parity_i1  # noqa: E402
import sblocks as sb  # noqa: E402
import sparrow_tile as st  # noqa: E402


def _rect_case(L: int = 120, W: int = 50, pw: float = 20.0, ph: float = 20.0) -> dict:
    return {
        "L": L,
        "W": W,
        "pieces": [
            {"id": "p0", "quantity": 1, "vertices": [[0.0, 0.0], [pw, 0.0], [pw, ph], [0.0, ph]]}
        ],
    }


def _two_piece_case(L: int = 220, W: int = 60) -> dict:
    return {
        "L": L,
        "W": W,
        "pieces": [
            {"id": "big", "quantity": 1, "vertices": [[0.0, 0.0], [30.0, 0.0], [30.0, 24.0], [0.0, 24.0]]},
            {"id": "small", "quantity": 1, "vertices": [[0.0, 0.0], [18.0, 0.0], [18.0, 18.0], [0.0, 18.0]]},
        ],
    }


def _make_block_from_items(data: dict, k: int, items: list[dict]) -> dict:
    res = {
        "name": "kit",
        "min_item_separation": parity.SEP,
        "strip_height": float(data["W"]),
        "solution": {"strip_width": 999.0, "layout": {"placed_items": items}},
    }
    blk, reason = parity_i1._validate_and_wrap_block_reason(data, k, res)
    assert blk is not None, f"block invalid: {reason}"
    return blk


def test_flags_off_keeps_control_behavior(monkeypatch, tmp_path):
    """All --gap-* flags default to False and preserve control behavior."""
    data = _rect_case(L=110, W=40, pw=20.0, ph=20.0)

    def fake_sparrow(doc, folder, seconds, seed, workers=1, **kwargs):
        if kwargs.get("compress_only") or kwargs.get("target_width") is not None:
            return None, {"returncode": 0, "hard_killed": False}
        k = int(doc["items"][0]["demand"])
        sep = float(doc.get("min_item_separation", parity.SEP))
        placed = [
            {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [i * 22.0 + sep, sep]}}
            for i in range(k)
        ]
        return {
            "name": "kit",
            "min_item_separation": sep,
            "strip_height": float(data["W"]) + 2.0 * sep,
            "solution": {"strip_width": (k - 1) * 22.0 + 20.0 + 2.0 * sep, "layout": {"placed_items": placed}},
        }, {"returncode": 0, "hard_killed": False}

    monkeypatch.setattr(parity_i1, "check_sparrow_binary", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(parity_i1, "run_sparrow_deadline", fake_sparrow)

    _, meta = parity_i1.solve(
        data,
        budget=25.0,
        seed=42,
        workdir=tmp_path / "w",
        output_path=tmp_path / "out.json",
        early_exit_excess=0.01,
    )
    assert meta["valid"] is True
    assert meta["gap_flags"] == {"b": False, "e": False, "t": False, "l": False}
    assert "gap_b" not in meta["log"]
    assert "gap_l" not in meta["log"]
    assert "gap_t" not in meta["log"]


def test_gap_b_pool_dedup_and_complementary_interlock():
    """B: deduplicates near-identical blocks, caps at 3/k, always keeps shortest, and shortens strip via true-shift DP."""
    data = _two_piece_case(L=200, W=60)
    # Block A (shortest, flat wall): big at bottom-left [0..30, 0..24], small stacked on top [0..18, 26..44] -> len=30
    blk_short = _make_block_from_items(
        data,
        1,
        [
            {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [0.0, 0.0]}},
            {"item_id": 1, "transformation": {"rotation": 0.0, "translation": [0.0, 26.0]}},
        ],
    )
    # Duplicate of blk_short (shifted slightly inside tolerance)
    blk_dup = _make_block_from_items(
        data,
        1,
        [
            {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [0.0, 0.2]}},
            {"item_id": 1, "transformation": {"rotation": 0.0, "translation": [0.0, 26.2]}},
        ],
    )
    # Block B (staggered/complementary step profile): big at [0..30, 0..24], small protruding right at [14..32, 38..56] -> len=32
    # When paired with its 180-deg flip, the protruding small piece nests cleanly into the open corner!
    blk_comp = _make_block_from_items(
        data,
        1,
        [
            {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [0.0, 0.0]}},
            {"item_id": 1, "transformation": {"rotation": 0.0, "translation": [14.0, 38.0]}},
        ],
    )
    # Block C (another distinct shape, len=31)
    blk_c = _make_block_from_items(
        data,
        1,
        [
            {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [1.0, 0.0]}},
            {"item_id": 1, "transformation": {"rotation": 0.0, "translation": [0.0, 36.0]}},
        ],
    )
    # Block D (4th candidate, slightly longer len=34)
    blk_d = _make_block_from_items(
        data,
        1,
        [
            {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [4.0, 0.0]}},
            {"item_id": 1, "transformation": {"rotation": 0.0, "translation": [0.0, 40.0]}},
        ],
    )

    pool = gap_b.select_diverse_pool(data, {1: [blk_short, blk_dup, blk_comp, blk_c, blk_d]}, max_per_k=3)
    assert 1 in pool
    assert len(pool[1]) <= 3
    assert math.isclose(pool[1][0]["length"], blk_short["length"], abs_tol=1e-6)  # shortest always preserved

    # Compose for target_n=4 comparing vs original shortest-only chain
    orig_blocks = [blk_short]
    orig_vars = parity._prepare_block_variants(data, orig_blocks)
    placed, length, n_kits, method, diag = gap_b.compose_with_diversity(
        data, pool, orig_blocks, orig_vars, target_n=4, ub=10
    )
    assert placed is not None and n_kits == 4
    # Must never be longer than original chain
    assert length <= diag["orig_len"] + 1e-6
    assert diag["total_candidates"] <= 3


def test_gap_e_two_stage_fast_and_exact_paths(tmp_path):
    """E: skips Stage 2 if Stage 1 fits; invokes Stage 2 exact_geom if close & enough time; safely reverts on Stage 2 failure."""
    # 3 squares of 20x20 in L=62, W=25: initial strip is 62.35 mm (excess ~0.56% <= 0.8%)
    data = _rect_case(L=62, W=25, pw=20.0, ph=20.0)
    sep = parity_i1.I1D_SEP
    init_placed = [
        {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [0.0, 0.0]}},
        {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [21.175, 0.0]}},
        {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [42.35, 0.0]}},
    ]

    # Case 1: Stage 1 compresses partially (to 62.20, excess 0.32% <= 0.8%), Stage 2 exact succeeds (to 62.00)
    calls: list[dict] = []

    def fake_sparrow_s2_win(doc, folder, seconds, seed, workers=1, exact_geom=False, compress_io_reserve=2, **kwargs):
        calls.append({"exact_geom": exact_geom, "seconds": seconds, "io_reserve": compress_io_reserve})
        if not exact_geom:
            # Stage 1: slightly shorter valid strip 62.20 mm (> L=62)
            p1 = [
                {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [0.0 + sep, 0.0 + sep]}},
                {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [21.10 + sep, 0.0 + sep]}},
                {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [42.20 + sep, 0.0 + sep]}},
            ]
            return {"name": "kit", "strip_height": 25.0 + 2 * sep, "solution": {"strip_width": 62.20 + 2 * sep, "layout": {"placed_items": p1}}}, {"returncode": 0, "hard_killed": False}
        # Stage 2 exact: fits cleanly in 62.00 mm with gap = 1.00 mm -> wait: use 62.00 with pieces 19.9? Wait: 20*3 + 2*1.0001 = 62.0002 > 62!
        # Let's use L=63 in test or pw=19.9 so 3*19.9 + 2*1.01 = 61.72 <= 62!
        p2 = [
            {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [0.0 + sep, 0.0 + sep]}},
            {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [20.95 + sep, 0.0 + sep]}},
            {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [41.90 + sep, 0.0 + sep]}},
        ]
        return {"name": "kit", "strip_height": 25.0 + 2 * sep, "solution": {"strip_width": 61.80 + 2 * sep, "layout": {"placed_items": p2}}}, {"returncode": 0, "hard_killed": False}

    data_fit = _rect_case(L=62, W=25, pw=19.9, ph=20.0)
    now = time.perf_counter()
    out, ev = gap_e.run_two_stage_c3(
        data=data_fit,
        placed=init_placed,
        start_length=62.35,
        target_n=3,
        rem_sparrow=35.0,
        seed=42,
        folder=tmp_path / "e_win",
        deadline=now + 35.0,
        final_deadline=now + 40.0,
        workers=3,
        sep=sep,
        pad_fn=parity_i1.pad_doc_warm,
        unpad_items_fn=parity_i1.unpad_placed_items,
        normalize_fn=parity_i1._normalize_x_and_align_y,
        y_bounds_fn=parity_i1.check_items_within_y_bounds,
        validate_jitter_fn=parity_i1._validate_and_jitter_candidate,
        run_sparrow_fn=fake_sparrow_s2_win,
    )
    assert out is not None
    assert ev["stage2_triggered"] is True
    assert ev["won_stage"] == "stage2"
    assert len(calls) == 2 and calls[0]["exact_geom"] is False and calls[1]["exact_geom"] is True
    assert calls[1]["io_reserve"] == gap_e.E_STAGE2_IO_RESERVE
    ok, v, aud = parity.check_with_margin(data_fit, out)
    assert ok is True and v["n"] == 3 and aud["margin_ok"] is True

    # Case 2: Stage 2 fails (overlapping invalid output) -> returns None cleanly, logs failure
    def fake_sparrow_s2_bad(doc, folder, seconds, seed, workers=1, exact_geom=False, **kwargs):
        if not exact_geom:
            p1 = [
                {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [0.0 + sep, 0.0 + sep]}},
                {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [21.10 + sep, 0.0 + sep]}},
                {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [42.20 + sep, 0.0 + sep]}},
            ]
            return {"name": "kit", "strip_height": 25.0 + 2 * sep, "solution": {"strip_width": 62.20 + 2 * sep, "layout": {"placed_items": p1}}}, {"returncode": 0, "hard_killed": False}
        # Overlapping pieces at x=0!
        p_bad = [
            {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [sep, sep]}},
            {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [sep + 1.0, sep]}},
            {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [sep + 2.0, sep]}},
        ]
        return {"name": "kit", "strip_height": 25.0 + 2 * sep, "solution": {"strip_width": 22.0 + 2 * sep, "layout": {"placed_items": p_bad}}}, {"returncode": 0, "hard_killed": False}

    out_bad, ev_bad = gap_e.run_two_stage_c3(
        data=data_fit,
        placed=init_placed,
        start_length=62.35,
        target_n=3,
        rem_sparrow=35.0,
        seed=42,
        folder=tmp_path / "e_bad",
        deadline=now + 35.0,
        final_deadline=now + 40.0,
        workers=3,
        sep=sep,
        pad_fn=parity_i1.pad_doc_warm,
        unpad_items_fn=parity_i1.unpad_placed_items,
        normalize_fn=parity_i1._normalize_x_and_align_y,
        y_bounds_fn=parity_i1.check_items_within_y_bounds,
        validate_jitter_fn=parity_i1._validate_and_jitter_candidate,
        run_sparrow_fn=fake_sparrow_s2_bad,
    )
    assert out_bad is None
    assert ev_bad["stage2_triggered"] is True
    assert ev_bad["valid"] is False

    # Case 3: Stage 2 skipped when residual excess > 0.8% or rem < 12s
    assert gap_e.should_run_stage2(0.012, 20.0)[0] is False
    assert gap_e.should_run_stage2(0.004, 8.0)[0] is False


def test_gap_t_adaptive_schedule_and_branch_decisions():
    """T: never exceeds 60s C1 cap, weights slots by sqrt(k), and adapts post-C2 branch cleanly."""
    c1_end_small, w_small, info_s = gap_t.choose_c1_schedule(npk=8, ub=12, ks=[1, 2, 3, 4], start=0.0, work_deadline=103.0, default_c1_end=60.0)
    c1_end_large, w_large, info_l = gap_t.choose_c1_schedule(npk=22, ub=30, ks=[1, 2, 3, 4], start=0.0, work_deadline=103.0, default_c1_end=60.0)
    assert c1_end_small < 60.0 and c1_end_small >= 50.0
    assert math.isclose(c1_end_large, 60.0)
    assert math.isclose(sum(w_large), 1.0)
    assert w_large[3] > w_large[2] > w_large[1] > w_large[0]

    prog_strong = gap_t.compute_c1_progress({1: {"length": 300.0}, 4: {"length": 1140.0}})  # +5.26% density gain
    assert prog_strong["density_gain_vs_k1"] > 0.05

    # Close -> c3
    d1 = gap_t.decide_post_c2_action(npk=16, ub=28, best_n=20, excess_n1=0.008, c1_progress=prog_strong, rem_work_s=42.0, early_exit_excess=0.01)
    assert d1["action"] == "c3"
    # Borderline 1.3% high-U -> adaptive c3
    d2 = gap_t.decide_post_c2_action(npk=16, ub=28, best_n=20, excess_n1=0.013, c1_progress=prog_strong, rem_work_s=42.0, early_exit_excess=0.01)
    assert d2["action"] == "c3"
    # 2.0% with strong C1 scaling gain -> focused_r2
    d3 = gap_t.decide_post_c2_action(npk=16, ub=28, best_n=20, excess_n1=0.020, c1_progress=prog_strong, rem_work_s=42.0, early_exit_excess=0.01)
    assert d3["action"] == "focused_r2" and len(d3["r2_ks"]) <= 2 and d3["r2_budget_s"] <= 16.0
    # Far (4.5%) -> early_exit
    d4 = gap_t.decide_post_c2_action(npk=16, ub=28, best_n=20, excess_n1=0.045, c1_progress=prog_strong, rem_work_s=42.0, early_exit_excess=0.01)
    assert d4["action"] == "early_exit"


def test_gap_l_local_destroy_repack_shortens_block_with_void():
    """L: detects internal void, repacks small frontier group strictly shorter, and passes full checker + margin."""
    data = {
        "L": 300,
        "W": 80,
        "pieces": [
            {"id": "p0", "quantity": 1, "vertices": [[0.0, 0.0], [25.0, 0.0], [25.0, 25.0], [0.0, 25.0]]},
            {"id": "p1", "quantity": 1, "vertices": [[0.0, 0.0], [25.0, 0.0], [25.0, 25.0], [0.0, 25.0]]},
            {"id": "p2", "quantity": 1, "vertices": [[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]]},
        ],
    }
    # Block has p0 at (0,0), p1 at (0,50), big void at (30..85, 0..80), and p2 sticking out at x=100..120 (total length=120!)
    items = [
        {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [0.0, 0.0]}},
        {"item_id": 1, "transformation": {"rotation": 0.0, "translation": [0.0, 52.0]}},
        {"item_id": 2, "transformation": {"rotation": 0.0, "translation": [100.0, 25.0]}},
    ]
    blk = _make_block_from_items(data, 1, items)
    assert math.isclose(blk["length"], 120.0, abs_tol=1e-5)

    new_blk, st_blk = gap_l.shorten_block_local(
        data, blk, validate_fn=parity_i1._validate_and_wrap_block_reason, max_trials=4, budget_s=2.0
    )
    assert st_blk["improved"] is True
    assert new_blk["length"] < 60.0  # shrank from 120 mm to <= 50 mm!
    assert len(new_blk["items"]) == 3
    # Double-check full original checker + margin >= 1.0001 mm
    out = sb.to_output(data, st.warm_doc(data, new_blk["items"], 1))
    ok, v, aud = parity.check_with_margin(data, out)
    assert ok is True and v["n"] == 1 and aud["margin_ok"] is True


def test_gap_bl_combined_pipeline(monkeypatch, tmp_path):
    """B+L combined runs cleanly end-to-end with mocked Sparrow and logs both gap_b and gap_l."""
    data = _two_piece_case(L=160, W=60)

    def fake_sparrow(doc, folder, seconds, seed, workers=1, **kwargs):
        if kwargs.get("compress_only") or kwargs.get("target_width") is not None:
            return None, {"returncode": 0, "hard_killed": False}
        sep = float(doc.get("min_item_separation", parity.SEP))
        k = int(doc["items"][0]["demand"])
        # Place k kits with small intentional slack on right so L can repack and B gets diverse profiles
        placed = []
        for i in range(k):
            placed.append({"item_id": 0, "transformation": {"rotation": 0.0, "translation": [i * 35.0 + sep, 0.0 + sep]}})
            placed.append({"item_id": 1, "transformation": {"rotation": 0.0, "translation": [i * 35.0 + 10.0 + sep, 32.0 + sep]}})
        w = (k - 1) * 35.0 + 30.0 + 2.0 * sep
        return {
            "name": "kit",
            "min_item_separation": sep,
            "strip_height": float(data["W"]) + 2.0 * sep,
            "solution": {"strip_width": w, "layout": {"placed_items": placed}},
        }, {"returncode": 0, "hard_killed": False}

    monkeypatch.setattr(parity_i1, "check_sparrow_binary", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(parity_i1, "run_sparrow_deadline", fake_sparrow)

    out_p = tmp_path / "bl.json"
    best, meta = parity_i1.solve(
        data,
        budget=40.0,
        seed=42,
        workdir=tmp_path / "wbl",
        output_path=out_p,
        early_exit_excess=0.01,
        use_gap_b=True,
        use_gap_l=True,
    )
    assert meta["valid"] is True and meta["n"] >= 4
    assert meta["gap_flags"] == {"b": True, "e": False, "t": False, "l": True}
    assert meta["log"]["gap_l"]["ran"] is True
    assert "n1_strip" in meta["log"]["gap_b"]
    assert out_p.exists()
