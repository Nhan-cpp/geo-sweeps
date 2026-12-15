"""Mandatory unit tests for parity_i1.py (no Sparrow calls)."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time

import pytest

M_ARCH = Path(__file__).resolve().parent
sys.path.insert(0, str(M_ARCH.parent))
sys.path.insert(0, str(M_ARCH))

import parity  # noqa: E402
import parity_i1  # noqa: E402
import safety  # noqa: E402
import sblocks as sb  # noqa: E402
import sparrow_tile as st  # noqa: E402


def _make_rect_case(L: int = 120, W: int = 50, pw: float = 20.0, ph: float = 20.0) -> dict:
    return {
        "L": L,
        "W": W,
        "pieces": [
            {
                "id": "p0",
                "quantity": 1,
                "vertices": [[0.0, 0.0], [pw, 0.0], [pw, ph], [0.0, ph]],
            }
        ],
    }


def _fake_block_solution(k: int, sep: float, padded: bool, strip_h: float, pw: float = 20.0) -> dict:
    """Create a synthetic valid k-kit Sparrow result (optionally padded by +sep)."""
    placed = []
    shift = sep if padded else 0.0
    step = pw + 2.0
    for i in range(k):
        placed.append(
            {
                "item_id": 0,
                "transformation": {"rotation": 0.0, "translation": [i * step + shift, 0.0 + shift]},
            }
        )
    width = (k - 1) * step + pw + (2.0 * sep if padded else 0.0)
    return {
        "name": "kit",
        "min_item_separation": sep,
        "strip_height": strip_h + (2.0 * sep if padded else 0.0),
        "solution": {
            "strip_width": width,
            "layout": {"placed_items": placed},
        },
    }


def test_all_flags_off_matches_parity(monkeypatch, tmp_path):
    """With I1a=I1b=I1c=I1d=False, parity_i1 matches parity.py budget, Sparrow call args, and output."""
    data = _make_rect_case(L=110, W=40, pw=20.0, ph=20.0)
    calls_parity = []
    calls_i1 = []

    def fake_run_parity(doc, folder, seconds, seed, workers=1, target_width=None, shrink_step=None, compress_only=False, exact_geom=False):
        calls_parity.append({
            "strip_height": float(doc["strip_height"]),
            "sep": float(doc.get("min_item_separation", parity.SEP)),
            "workers": workers,
            "target_width": target_width,
            "shrink_step": shrink_step,
            "compress_only": compress_only,
            "exact_geom": exact_geom,
            "tune_params": None,
        })
        if target_width is not None:
            return None, {"returncode": 0, "hard_killed": False, "exact_geom": exact_geom}
        k = int(doc["items"][0]["demand"])
        return _fake_block_solution(k, parity.SEP, padded=False, strip_h=float(data["W"])), {
            "returncode": 0,
            "hard_killed": False,
            "exact_geom": exact_geom,
        }

    def fake_run_i1(doc, folder, seconds, seed, workers=1, target_width=None, shrink_step=None, compress_only=False, exact_geom=False, tune_params=None, compress_io_reserve=2):
        calls_i1.append({
            "strip_height": float(doc["strip_height"]),
            "sep": float(doc.get("min_item_separation", parity.SEP)),
            "workers": workers,
            "target_width": target_width,
            "shrink_step": shrink_step,
            "compress_only": compress_only,
            "exact_geom": exact_geom,
            "tune_params": tune_params,
        })
        if target_width is not None:
            return None, {"returncode": 0, "hard_killed": False, "exact_geom": exact_geom, "tuned": False}
        k = int(doc["items"][0]["demand"])
        return _fake_block_solution(k, parity.SEP, padded=False, strip_h=float(data["W"])), {
            "returncode": 0,
            "hard_killed": False,
            "exact_geom": exact_geom,
            "tuned": False,
        }

    monkeypatch.setattr(parity, "run_sparrow_deadline", fake_run_parity)
    monkeypatch.setattr(parity_i1, "run_sparrow_deadline", fake_run_i1)
    monkeypatch.setattr(parity_i1, "check_sparrow_binary", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(parity_i1, "resolve_workers", lambda threads=None, **k: 3 if threads is None else max(1, int(threads)))

    out_p = tmp_path / "p.json"
    out_i = tmp_path / "i.json"
    best_p, meta_p = parity.solve(data, budget=20.0, seed=42, workdir=tmp_path / "wp", output_path=out_p, c1_mode="A")
    best_i, meta_i = parity_i1.solve(
        data,
        budget=20.0,
        seed=42,
        workdir=tmp_path / "wi",
        output_path=out_i,
        c1_mode="A",
        use_i1a=False,
        use_i1b=False,
        use_i1c=False,
        use_i1d=False,
    )

    assert meta_i["n"] == meta_p["n"]
    assert meta_i["valid"] is True and meta_p["valid"] is True
    assert calls_i1 == calls_parity
    # Budget schedule when I1c=False matches parity.py exactly (105s cap on 120s budget);
    # I1c=True enforces C3 hard cap at 103.0s and finalization hard cap at 107.0s.
    ib_off, hd_off, wd_off, _ = parity_i1.compute_deadlines(0.0, 120.0, use_i1c=False)
    ib_on, hd_on, wd_on, c1_on = parity_i1.compute_deadlines(0.0, 120.0, use_i1c=True)
    assert math.isclose(ib_off, 105.0) and math.isclose(wd_off, 100.0)
    assert math.isclose(ib_on, 107.0) and math.isclose(wd_on, 103.0) and math.isclose(hd_on, 107.0)
    assert math.isclose(c1_on, 60.0)


def test_i1b_pad_and_unpad_roundtrip_and_boundary():
    """I1b pads strip_height by +2*sep and shifts by +sep, unpads back within <= 1e-9, and enforces [0, W] bounds."""
    data = {
        "L": 200,
        "W": 60,
        "pieces": [
            {"id": "poly", "quantity": 1, "vertices": [[0.0, 0.0], [20.0, 0.0], [20.0, 15.0], [0.0, 15.0]]},
            {"id": "circ", "quantity": 1, "radius": 8.0},
        ],
    }
    sep = 1.021
    placed = [
        {"item_id": 0, "transformation": {"rotation": 90.0, "translation": [20.0, 0.0]}},
        {"item_id": 1, "transformation": {"rotation": 0.0, "translation": [50.0, 52.0]}},
    ]
    doc = {
        "name": "kit",
        "min_item_separation": sep,
        "strip_height": 60.0,
        "solution": {"strip_width": 80.0, "layout": {"placed_items": placed}},
    }

    padded = parity_i1.pad_doc_warm(doc, sep)
    assert math.isclose(padded["strip_height"], 60.0 + 2.0 * sep, abs_tol=1e-12)
    assert math.isclose(padded["solution"]["strip_width"], 80.0 + 2.0 * sep, abs_tol=1e-12)

    unpadded = parity_i1.unpad_sparrow_result(padded, strip_h=60.0, sep=sep)
    assert unpadded is not None
    assert math.isclose(unpadded["strip_height"], 60.0, abs_tol=1e-12)
    assert math.isclose(unpadded["solution"]["strip_width"], 80.0, abs_tol=1e-12)

    u_items = unpadded["solution"]["layout"]["placed_items"]
    for u, o in zip(u_items, placed):
        assert math.isclose(u["transformation"]["rotation"], o["transformation"]["rotation"], abs_tol=1e-12)
        assert math.isclose(u["transformation"]["translation"][0], o["transformation"]["translation"][0], abs_tol=1e-9)
        assert math.isclose(u["transformation"]["translation"][1], o["transformation"]["translation"][1], abs_tol=1e-9)

    ok_in, min_y, max_y = parity_i1.check_items_within_y_bounds(data, u_items)
    assert ok_in is True
    assert min_y >= -1e-9 and max_y <= 60.0 + 1e-9

    # Out-of-bounds piece must be rejected
    bad_items = [
        {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [5.0, -0.05]}},
        {"item_id": 1, "transformation": {"rotation": 0.0, "translation": [50.0, 52.0]}},
    ]
    ok_bad, min_yb, _ = parity_i1.check_items_within_y_bounds(data, bad_items)
    assert ok_bad is False and min_yb < 0.0


def test_jitter_enforces_margin_on_1004_gap():
    """Micro-jitter keeps/enforces margin >= 1.0001 mm on a valid layout with 1.004 mm gap."""
    data = {
        "L": 60,
        "W": 30,
        "pieces": [
            {"id": "r0", "quantity": 1, "vertices": [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]},
        ],
    }
    placed = [
        {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [5.0, 10.0]}},
        {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [16.004, 10.0]}},
    ]
    sdoc = st.warm_doc(data, placed, 2)
    out = sb.to_output(data, sdoc)
    jittered, jmeta = safety.micro_jitter(data, out, seed=42)
    assert jmeta["applied"] is True
    ok, verdict, audit = parity.check_with_margin(data, jittered, required_margin=1.0001)
    assert ok is True
    assert verdict["valid"] is True and verdict["n"] == 2
    assert audit["margin_ok"] is True
    assert float(audit["minimum_gap_lower_bound_mm"]) >= 1.0001


def test_deadline_exhausted_still_writes_valid_output(monkeypatch, tmp_path):
    """Even when budget expires immediately and Sparrow produces nothing, a valid atomic output exists."""
    data = _make_rect_case(L=100, W=50, pw=20.0, ph=20.0)

    def never_called_or_timeout(*args, **kwargs):
        return None, {"returncode": "timeout", "hard_killed": True, "exact_geom": False}

    monkeypatch.setattr(parity_i1, "run_sparrow_deadline", never_called_or_timeout)
    monkeypatch.setattr(parity_i1, "check_sparrow_binary", lambda *a, **k: (True, "ok"))
    out_path = tmp_path / "timeout_out.json"
    best, meta = parity_i1.solve(
        data,
        budget=0.5,
        seed=42,
        workdir=tmp_path / "work",
        output_path=out_path,
        use_i1a=True,
        use_i1b=True,
        use_i1c=True,
        use_i1d=True,
    )
    assert out_path.exists()
    written = json.loads(out_path.read_text(encoding="utf-8"))
    ok, verdict, audit = parity.check_with_margin(data, written, required_margin=1.0001)
    assert ok is True
    assert verdict["valid"] is True
    assert audit["margin_ok"] is True
    assert meta["valid"] is True
    assert meta["n"] >= 1


def test_c3_does_not_open_after_103s(monkeypatch, tmp_path):
    """Simulated clock: C3/I1d must NOT launch any Sparrow run when >= 103s (or < 5s left before 103s)."""
    data = _make_rect_case(L=100, W=50, pw=20.0, ph=20.0)
    clock = {"t": 0.0}
    c3_sparrow_calls = []

    def fake_clock():
        return clock["t"]

    def fake_sparrow(doc, folder, seconds, seed, workers=1, target_width=None, shrink_step=None, compress_only=False, exact_geom=False, tune_params=None, compress_io_reserve=2):
        if compress_only or target_width is not None:
            c3_sparrow_calls.append({"t": clock["t"], "seconds": seconds})
            return None, {"returncode": 0, "hard_killed": False}
        # Simulate C1 finishing at t=103.2s (already past 103s hard cap)
        clock["t"] = 103.2
        k = int(doc["items"][0]["demand"])
        return _fake_block_solution(k, parity.SEP, padded=True, strip_h=float(data["W"])), {"returncode": 0, "hard_killed": False}

    monkeypatch.setattr(parity_i1.time, "perf_counter", fake_clock)
    monkeypatch.setattr(parity_i1, "run_sparrow_deadline", fake_sparrow)
    monkeypatch.setattr(parity_i1, "check_sparrow_binary", lambda *a, **k: (True, "ok"))

    out_path = tmp_path / "c3_cap.json"
    best, meta = parity_i1.solve(
        data,
        budget=120.0,
        seed=42,
        workdir=tmp_path / "work",
        output_path=out_path,
        use_i1a=True,
        use_i1b=True,
        use_i1c=True,
        use_i1d=True,
    )
    assert c3_sparrow_calls == [], f"C3 Sparrow should not open after 103s, got {c3_sparrow_calls}"
    assert meta["c3_ran"] is False
    assert out_path.exists()
    ok, verdict, audit = parity.check_with_margin(data, json.loads(out_path.read_text(encoding="utf-8")), required_margin=1.0001)
    assert ok is True and verdict["valid"] is True and audit["margin_ok"] is True

    # Also verify direct _run_c3_attempt_i1 guard when clock is at 99.0s (< 5s left before 103s)
    clock["t"] = 99.0
    blk = parity._validate_and_wrap_block(data, 1, _fake_block_solution(1, parity.SEP, padded=False, strip_h=float(data["W"])))
    assert blk is not None
    variants = parity._prepare_block_variants(data, [blk])
    cand, ev = parity_i1._run_c3_attempt_i1(
        data,
        [blk],
        variants,
        target_n=meta["n"] + 1,
        seconds=4.0,
        seed=42,
        folder=tmp_path / "c3_direct",
        deadline=103.0,
        final_deadline=107.0,
        use_i1d=True,
        use_i1c=True,
    )
    assert cand is None
    assert ev["ran"] is False
    assert c3_sparrow_calls == []


def test_finalization_past_107s_keeps_previous_valid_output(monkeypatch, tmp_path):
    """Simulated clock: if finalization crosses 107s, discard new candidate and preserve previous valid atomic file."""
    # 3 pieces of width 20.1 with profile gap 1.05 -> ~62.4mm > L=62 (excess ~0.65% <= 2%), so baseline/C2 fit n=2 and C3 tries n=3
    data = _make_rect_case(L=62, W=22, pw=20.1, ph=20.0)
    clock = {"t": 0.0}

    def fake_clock():
        return clock["t"]

    def fake_sparrow(doc, folder, seconds, seed, workers=1, target_width=None, shrink_step=None, compress_only=False, exact_geom=False, tune_params=None, compress_io_reserve=2):
        if compress_only:
            # C3 finishes Sparrow at 107.5s (already past 107.0s finalization deadline!)
            clock["t"] = 107.5
            # Even if Sparrow returns a 3-kit compressed layout, it must be discarded after 107s
            sep = float(doc.get("min_item_separation", parity_i1.I1D_SEP))
            placed = [
                {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [0.0 + sep, 0.0 + sep]}},
                {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [21.11 + sep, 0.0 + sep]}},
                {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [42.22 + sep, 0.0 + sep]}},
            ]
            return {
                "name": "kit",
                "min_item_separation": sep,
                "strip_height": float(data["W"]) + 2.0 * sep,
                "solution": {"strip_width": 62.32 + 2.0 * sep, "layout": {"placed_items": placed}},
            }, {"returncode": 0, "hard_killed": False}
        # C1 finishes at t=50s with a valid 1-kit block
        clock["t"] = 50.0
        k = int(doc["items"][0]["demand"])
        if k == 1:
            return _fake_block_solution(1, parity.SEP, padded=True, strip_h=float(data["W"]), pw=20.1), {"returncode": 0, "hard_killed": False}
        return None, {"returncode": 0, "hard_killed": False}

    monkeypatch.setattr(parity_i1.time, "perf_counter", fake_clock)
    monkeypatch.setattr(parity_i1, "run_sparrow_deadline", fake_sparrow)
    monkeypatch.setattr(parity_i1, "check_sparrow_binary", lambda *a, **k: (True, "ok"))

    out_path = tmp_path / "final_cap.json"
    best, meta = parity_i1.solve(
        data,
        budget=120.0,
        seed=42,
        workdir=tmp_path / "work",
        output_path=out_path,
        use_i1a=True,
        use_i1b=True,
        use_i1c=True,
        use_i1d=True,
    )
    assert out_path.exists()
    written = json.loads(out_path.read_text(encoding="utf-8"))
    ok, verdict, audit = parity.check_with_margin(data, written, required_margin=1.0001)
    assert ok is True and verdict["valid"] is True and audit["margin_ok"] is True
    # New C3 3-kit candidate finished past 107s must be discarded, preserving previous 2-kit incumbent!
    assert verdict["n"] == 2
    assert meta["n"] == 2
    assert any(ev.get("reason") == "final_deadline_exceeded" for ev in meta["log"]["c3"])


# ---------------------------------------------------------------------------
# ROBUST1 unit tests (Part A: A1-A3, Part B: B1-B6; no Sparrow calls)
# ---------------------------------------------------------------------------

def test_a1_a3_no_blocks_logs_reasons_and_calls_legacy_fallback(monkeypatch, tmp_path):
    """A1/A3: when C1 (and proxy) produce no blocks, reasons are counted and legacy fallback is called & adopted."""
    data = _make_rect_case(L=100, W=50, pw=20.0, ph=20.0)
    sparrow_calls = []
    legacy_calls = []

    def fail_sparrow(doc, folder, seconds, seed, workers=1, **kwargs):
        sparrow_calls.append({"sep": doc.get("min_item_separation"), "seconds": seconds})
        return None, {"returncode": "timeout", "hard_killed": True, "output_exists": False}

    # Build a valid 6-kit candidate (better than baseline if needed, or strictly better than fake baseline)
    def fake_baseline(_data):
        empty = {"placements": []}
        _, v, aud = parity.check_with_margin(_data, empty)
        return empty, v, aud

    def fake_legacy(_data, budget, seed, workdir, threads):
        legacy_calls.append({"budget": budget, "seed": seed, "threads": threads})
        # Return valid 2-kit layout
        placed = [
            {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [0.0, 0.0]}},
            {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [22.0, 0.0]}},
        ]
        out = sb.to_output(_data, st.warm_doc(_data, placed, 2))
        return out, {"n": 2}

    monkeypatch.setattr(parity_i1, "check_sparrow_binary", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(parity_i1, "run_sparrow_deadline", fail_sparrow)
    monkeypatch.setattr(parity, "safe_baseline", fake_baseline)
    monkeypatch.setattr(parity_i1, "run_legacy_fallback", fake_legacy)

    out_path = tmp_path / "a3_out.json"
    best, meta = parity_i1.solve(data, budget=120.0, seed=42, workdir=tmp_path / "work", output_path=out_path)

    assert len(legacy_calls) == 1
    assert meta["n"] == 2
    assert meta["source"] == "legacy_fallback"
    assert meta["valid"] is True
    assert meta["log"]["c1_reject_reasons"].get("sparrow_timeout", 0) >= 1
    assert meta["log"]["c1_proxy"]["ran"] is True
    assert out_path.exists()


def test_a2_outer_proxy_contains_original():
    """A2: outer proxy simplifies polygons while strictly containing the original shape."""
    from shapely.geometry import Polygon

    # Serrated rectangle with many teeth
    verts = []
    for i in range(20):
        x = i * 2.0
        verts.append([x, 0.0])
        verts.append([x + 1.0, 0.12])
    verts.extend([[40.0, 0.0], [40.0, 20.0], [0.0, 20.0]])
    orig = Polygon(verts)
    proxy_verts, d_used, min_clr = parity_i1.build_outer_proxy_polygon(verts, delta=0.25)
    proxy = Polygon(proxy_verts)
    assert proxy.is_valid
    assert proxy.contains(orig)
    assert d_used >= 0.25
    assert min_clr > 0.0

    data = {"L": 200, "W": 80, "pieces": [{"id": "ser", "quantity": 1, "vertices": verts}, {"id": "c", "quantity": 1, "radius": 5}]}
    doc, info = parity_i1.build_proxy_instance_doc(data, k=1, delta=0.25)
    assert doc["min_item_separation"] >= 1.02 - 2.0 * 0.25 - 1e-9
    assert info["min_clearance_mm"] >= 0.0


def test_b1_main_exception_exits_zero_and_writes_valid_output(monkeypatch, tmp_path, capsys):
    """B1: unhandled exception in main() still exits 0, logs traceback to stderr, and guarantees valid JSON output."""
    inp = tmp_path / "in.json"
    inp.write_text(json.dumps(_make_rect_case()), encoding="utf-8")

    # Case 1: no existing output -> writes {"placements": []}
    out1 = tmp_path / "out1.json"

    def boom(*args, **kwargs):
        raise RuntimeError("synthetic boom")

    monkeypatch.setattr(parity_i1, "solve", boom)
    monkeypatch.setattr(sys, "argv", ["parity_i1.py", "--input", str(inp), "--output", str(out1)])
    rc = parity_i1.main()
    assert rc == 0
    assert json.loads(out1.read_text(encoding="utf-8")) == {"placements": []}
    assert "synthetic boom" in capsys.readouterr().err

    # Case 2: valid existing atomic output -> preserved untouched
    out2 = tmp_path / "out2.json"
    existing = {"placements": [{"piece_id": "p0", "vertices": [[0, 0], [20, 0], [20, 20], [0, 20]]}]}
    out2.write_text(json.dumps(existing), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["parity_i1.py", "--input", str(inp), "--output", str(out2)])
    rc2 = parity_i1.main()
    assert rc2 == 0
    assert json.loads(out2.read_text(encoding="utf-8")) == existing


def test_b1_sigint_valueerror_falls_back_to_terminate(monkeypatch, tmp_path):
    """B1: ValueError from send_signal(SIGINT) (Windows) falls back to terminate()/kill() cleanly."""
    import subprocess as sp

    events = {"terminated": False, "killed": False}

    class FakeProc:
        returncode = 0

        def wait(self, timeout=None):
            if not events["terminated"]:
                raise sp.TimeoutExpired(cmd="fake", timeout=timeout or 1.0)
            return 0

        def send_signal(self, sig):
            raise ValueError("SIGINT unsupported on Windows")

        def terminate(self):
            events["terminated"] = True

        def kill(self):
            events["killed"] = True

    monkeypatch.setattr(parity_i1.subprocess, "Popen", lambda *a, **k: FakeProc())
    res, info = parity_i1.run_sparrow_deadline(
        {"name": "kit", "strip_height": 50.0, "items": []},
        tmp_path / "sig_test",
        seconds=2.0,
        seed=42,
        workers=1,
    )
    assert res is None
    assert info["stop_signal_sent"] is True
    assert events["terminated"] is True


def test_b1_c2_and_c3_exceptions_keep_incumbent(monkeypatch, tmp_path):
    """B1: exceptions inside C2 or C3 are caught and the valid incumbent is preserved."""
    data = _make_rect_case(L=100, W=50, pw=20.0, ph=20.0)

    def fake_sparrow(doc, folder, seconds, seed, workers=1, **kwargs):
        k = int(doc["items"][0]["demand"])
        return _fake_block_solution(k, parity.SEP, padded=True, strip_h=float(data["W"])), {"returncode": 0, "hard_killed": False}

    monkeypatch.setattr(parity_i1, "check_sparrow_binary", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(parity_i1, "run_sparrow_deadline", fake_sparrow)
    monkeypatch.setattr(parity, "_prepare_block_variants", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("c2 crash")))

    best, meta = parity_i1.solve(data, budget=60.0, seed=42, workdir=tmp_path / "work", output_path=tmp_path / "out.json")
    assert meta["valid"] is True
    assert meta["n"] >= 1
    assert "r1_error" in meta["log"]["c2"]

    # Also verify _run_c3_attempt_i1 catches internal exceptions cleanly
    monkeypatch.setattr(parity, "compose_blocks_c2", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("c3 crash")))
    cand_c3, ev_c3 = parity_i1._run_c3_attempt_i1(
        data, [], [], target_n=2, seconds=20.0, seed=42, folder=tmp_path / "c3e", deadline=time.perf_counter() + 20.0
    )
    assert cand_c3 is None
    assert "c3 crash" in ev_c3.get("error", "")


def test_b2_unplaceable_piece_fast_empty_exit(monkeypatch, tmp_path):
    """B2: piece that cannot fit sheet in any rotation exits fast with empty placements and no solver calls."""
    called = {"sparrow": 0, "legacy": 0}
    monkeypatch.setattr(parity_i1, "run_sparrow_deadline", lambda *a, **k: (called.__setitem__("sparrow", 1), None)[1])
    monkeypatch.setattr(parity_i1, "run_legacy_fallback", lambda *a, **k: (called.__setitem__("legacy", 1), None)[1])

    # Unplaceable circle (diameter 60 > min(100, 50))
    data_circ = {"L": 100, "W": 50, "pieces": [{"id": "big_c", "quantity": 1, "radius": 30}]}
    out_c = tmp_path / "unp_c.json"
    best_c, meta_c = parity_i1.solve(data_circ, budget=120.0, workdir=tmp_path / "wc", output_path=out_c)
    assert best_c == {"placements": []}
    assert json.loads(out_c.read_text(encoding="utf-8")) == {"placements": []}
    assert meta_c["source"] == "unplaceable_fast_exit"
    assert meta_c["elapsed"] < 2.0

    # Unplaceable polygon (200x10 bar cannot fit 100x50 even diagonally, max diag = sqrt(100^2+50^2) ~ 111.8)
    data_poly = {
        "L": 100,
        "W": 50,
        "pieces": [{"id": "long_bar", "quantity": 1, "vertices": [[0, 0], [200, 0], [200, 10], [0, 10]]}],
    }
    best_p, meta_p = parity_i1.solve(data_poly, budget=120.0, workdir=tmp_path / "wp", output_path=tmp_path / "unp_p.json")
    assert best_p == {"placements": []}
    assert meta_p["source"] == "unplaceable_fast_exit"
    assert meta_p["elapsed"] < 2.0
    assert called == {"sparrow": 0, "legacy": 0}


def test_b3_w_gt_l_axis_swap_roundtrip_and_checker(monkeypatch, tmp_path):
    """B3: W > L rotation + inverse rotation restores exact coordinates and passes original checker."""
    orig_data = {
        "L": 60,
        "W": 150,
        "pieces": [
            {"id": "poly", "quantity": 1, "vertices": [[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]]},
            {"id": "circ", "quantity": 1, "radius": 8.0},
        ],
    }
    orig_out = {
        "placements": [
            {"set_id": 0, "piece_id": "poly", "vertices": [[5.0, 10.0], [25.0, 10.0], [25.0, 20.0], [5.0, 20.0]]},
            {"set_id": 0, "piece_id": "circ", "center": [40.0, 90.0]},
        ]
    }
    ok0, v0, aud0 = parity.check_with_margin(orig_data, orig_out)
    assert ok0 is True and v0["n"] == 1

    # Forward -> inverse roundtrip exactness
    swapped_data = parity_i1.rotate_instance_w_gt_l(orig_data)
    assert swapped_data["L"] == 150 and swapped_data["W"] == 60
    swapped_out = parity_i1.rotate_output_w_gt_l(orig_out, orig_L=orig_data["L"])
    ok_sw, v_sw, _ = parity.check_with_margin(swapped_data, swapped_out)
    assert ok_sw is True and v_sw["n"] == 1

    recovered = parity_i1.unrotate_output_w_gt_l(swapped_out, orig_L=orig_data["L"])
    assert math.isclose(recovered["placements"][1]["center"][0], 40.0, abs_tol=1e-9)
    assert math.isclose(recovered["placements"][1]["center"][1], 90.0, abs_tol=1e-9)
    for p_rec, p_ori in zip(recovered["placements"][0]["vertices"], orig_out["placements"][0]["vertices"]):
        assert math.isclose(p_rec[0], p_ori[0], abs_tol=1e-9)
        assert math.isclose(p_rec[1], p_ori[1], abs_tol=1e-9)
    ok_rec, v_rec, _ = parity.check_with_margin(orig_data, recovered)
    assert ok_rec is True and v_rec["n"] == 1

    # End-to-end solve() on W > L uses swapped path and passes original checker
    monkeypatch.setattr(parity_i1, "check_sparrow_binary", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(parity_i1, "run_sparrow_deadline", lambda *a, **k: (None, {"returncode": 0, "hard_killed": False}))
    monkeypatch.setattr(parity_i1, "run_legacy_fallback", lambda d, *a, **k: (parity.safe_baseline(d)[0], {}))
    out_p = tmp_path / "w_gt_l.json"
    best, meta = parity_i1.solve(orig_data, budget=15.0, workdir=tmp_path / "wgtl", output_path=out_p)
    assert meta["w_gt_l_swapped"] is True
    ok_f, v_f, aud_f = parity.check_with_margin(orig_data, json.loads(out_p.read_text(encoding="utf-8")))
    assert ok_f is True and v_f["n"] >= 1 and aud_f["margin_ok"] is True


def test_b4_reached_upper_bound_exits_early(monkeypatch, tmp_path):
    """B4: when valid incumbent reaches U = floor(L*W / kit_area), exit immediately without Sparrow."""
    # Sheet 42 x 20, piece 20 x 20 -> U = floor(840/400) = 2; baseline packs 2 cleanly (20 + 1.021 + 20 = 41.021 <= 42)
    data = _make_rect_case(L=42, W=20, pw=20.0, ph=20.0)
    sparrow_called = {"n": 0}
    monkeypatch.setattr(
        parity_i1,
        "run_sparrow_deadline",
        lambda *a, **k: (sparrow_called.__setitem__("n", sparrow_called["n"] + 1), (None, {}))[1],
    )
    out_p = tmp_path / "ub.json"
    best, meta = parity_i1.solve(data, budget=120.0, workdir=tmp_path / "wub", output_path=out_p)
    assert meta["n"] == 2
    assert meta["valid"] is True
    assert meta["log"].get("reached_ub") is True
    assert sparrow_called["n"] == 0
    assert out_p.exists()


def test_b5_cpu_detection_cgroup_and_threads_override(monkeypatch, tmp_path):
    """B5: detect_available_cpus uses sched_getaffinity/cpu_count + cgroup cpu.max; --threads takes priority."""
    cg = tmp_path / "cpu.max"
    cg.write_text("200000 100000\n", encoding="utf-8")

    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2, 3})

    # cgroup caps 4/8 -> 2
    assert parity_i1.detect_available_cpus(cg) == 2
    assert parity_i1.resolve_workers(None, cgroup_cpu_max_path=cg) == 2

    # cgroup "max" -> min(3, affinity_or_cpu_count) = 3
    cg.write_text("max 100000\n", encoding="utf-8")
    assert parity_i1.resolve_workers(None, cgroup_cpu_max_path=cg) == 3

    # cgroup 1 core -> 1
    cg.write_text("100000 100000\n", encoding="utf-8")
    assert parity_i1.resolve_workers(None, cgroup_cpu_max_path=cg) == 1

    # Explicit --threads overrides detection
    assert parity_i1.resolve_workers(3, cgroup_cpu_max_path=cg) == 3
    assert parity_i1.resolve_workers(1, cgroup_cpu_max_path=cg) == 1

    # solve.py preserves --threads
    import solve as default_solve

    norm = default_solve._normalize_args(["--input", "a.json", "--output", "b.json", "--threads", "2"])
    assert "--threads" in norm and norm[norm.index("--threads") + 1] == "2"


def test_b6_broken_binary_goes_straight_to_legacy_fallback(monkeypatch, tmp_path, capsys):
    """B6: broken Sparrow binary logs sparrow_ok=False, warns stderr, skips C1/C2/C3, and runs legacy fallback."""
    # Direct check_sparrow_binary against a nonexistent file
    ok_missing, msg_missing = parity_i1.check_sparrow_binary(str(tmp_path / "no_such_bin"))
    assert ok_missing is False and "binary_not_found" in msg_missing

    data = _make_rect_case(L=100, W=50, pw=20.0, ph=20.0)
    sparrow_called = {"n": 0}
    legacy_calls = []

    def fake_baseline(_data):
        empty = {"placements": []}
        _, v, aud = parity.check_with_margin(_data, empty)
        return empty, v, aud

    def fake_legacy(_data, budget, seed, workdir, threads):
        legacy_calls.append({"budget": budget, "threads": threads})
        placed = [{"item_id": 0, "transformation": {"rotation": 0.0, "translation": [0.0, 0.0]}}]
        return sb.to_output(_data, st.warm_doc(_data, placed, 1)), {"n": 1}

    monkeypatch.setattr(parity_i1, "check_sparrow_binary", lambda *a, **k: (False, "OSError:Exec format error"))
    monkeypatch.setattr(
        parity_i1,
        "run_sparrow_deadline",
        lambda *a, **k: (sparrow_called.__setitem__("n", sparrow_called["n"] + 1), (None, {}))[1],
    )
    monkeypatch.setattr(parity, "safe_baseline", fake_baseline)
    monkeypatch.setattr(parity_i1, "run_legacy_fallback", fake_legacy)

    out_p = tmp_path / "b6.json"
    best, meta = parity_i1.solve(data, budget=120.0, workdir=tmp_path / "wb6", output_path=out_p)
    assert sparrow_called["n"] == 0
    assert len(legacy_calls) == 1
    assert legacy_calls[0]["budget"] > 90.0  # full remaining budget, not truncated to 20s
    assert meta["log"]["sparrow_ok"] is False
    assert meta["sparrow_ok"] is False
    assert meta["source"] == "sparrow_check_fallback"
    assert meta["n"] == 1
    assert "sparrow binary check failed" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# G-SMALLKIT unit tests (ks scaling, BTC non-activation, 1-type 0+180 pair)
# ---------------------------------------------------------------------------

def test_smallkit_ks_selection_and_btc_guard():
    """Small-kit mode triggers on high U*npk or tiny-kit high-U, never on BTC-range instances."""
    # Normal BTC-range cases (BTC790 max is U=44, U*npk=1428) -> legacy path verbatim
    for ub, npk, expected in [
        (21, 25, [1, 2, 3]),
        (44, 25, [1, 2, 3]),
        (42, 34, [1, 2]),
        (44, 40, [1, 2]),
        (41, 9, [1, 2, 3, 4]),
    ]:
        ks, used = parity_i1.select_block_ks(ub, npk, max_pieces=96)
        assert used is False, f"Unexpected smallkit activation for U={ub}, npk={npk}"
        assert ks == expected

    # Small-kit cases -> k * npk approximates 32 / 64 / 96 / 160
    ks_sp, used_sp = parity_i1.select_block_ks(4111, 1, max_pieces=96)
    assert used_sp is True and ks_sp == [32, 64, 96, 160]

    ks_500, used_500 = parity_i1.select_block_ks(500, 1, max_pieces=96)
    assert used_500 is True and ks_500 == [32, 64, 96, 160]

    ks_3, used_3 = parity_i1.select_block_ks(917, 3, max_pieces=96)
    assert used_3 is True and ks_3 == [11, 21, 32, 53]

    ks_4, used_4 = parity_i1.select_block_ks(715, 4, max_pieces=96)
    assert used_4 is True and ks_4 == [8, 16, 24, 40]

    ks_hi, used_hi = parity_i1.select_block_ks(59, 40, max_pieces=96)
    assert used_hi is True and ks_hi == [1, 2, 4]


def test_smallkit_pair180_blocks_polygon_and_circle():
    """1-type small kit builds valid 0+180 pair blocks (polygon & circle); multi-type skips."""
    lshape = {
        "L": 600,
        "W": 240,
        "pieces": [
            {
                "id": "l0",
                "quantity": 1,
                "vertices": [[0.0, 0.0], [50.0, 0.0], [50.0, 18.0], [18.0, 18.0], [18.0, 48.0], [0.0, 48.0]],
            }
        ],
    }
    blks, evs = parity_i1.build_single_type_pair_blocks(lshape, ub=90)
    assert blks, f"Expected valid pair blocks, got events={evs}"
    for k, blk in blks.items():
        assert blk["k"] == k and k >= 2
        assert blk["raw_solution"] is None
        assert blk["length"] > 0.0 and blk["length"] <= lshape["L"]

    # Single-type circle also produces valid staggered pair blocks
    circ = {"L": 400, "W": 180, "pieces": [{"id": "c0", "quantity": 1, "radius": 15}]}
    c_blks, _ = parity_i1.build_single_type_pair_blocks(circ, ub=100)
    assert c_blks

    # Multi-type kit must return empty
    multi = {
        "L": 600,
        "W": 240,
        "pieces": [
            {"id": "a", "quantity": 1, "vertices": [[0, 0], [20, 0], [20, 20], [0, 20]]},
            {"id": "b", "quantity": 1, "radius": 10},
        ],
    }
    m_blks, m_evs = parity_i1.build_single_type_pair_blocks(multi, ub=200)
    assert m_blks == {} and m_evs == []


def test_smallkit_solve_flag_and_pair_adoption(monkeypatch, tmp_path):
    """solve() records smallkit_used=False on normal case and True + adopts pair180 on 1-type smallkit."""
    monkeypatch.setattr(parity_i1, "check_sparrow_binary", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(parity_i1, "run_sparrow_deadline", lambda *a, **k: (None, {"returncode": 0, "hard_killed": False}))
    monkeypatch.setattr(parity_i1, "run_legacy_fallback", lambda d, *a, **k: (parity.safe_baseline(d)[0], {}))

    normal = _make_rect_case(L=100, W=50, pw=20.0, ph=20.0)
    _, meta_norm = parity_i1.solve(normal, budget=12.0, workdir=tmp_path / "wn", output_path=tmp_path / "n.json")
    assert meta_norm["smallkit_used"] is False
    assert meta_norm["log"]["smallkit_used"] is False

    # Small concave L-shape with U ~ 600 (> 64, 4*npk=4 < 32) -> triggers smallkit & pair180 beats shelf
    small_l = {
        "L": 1000,
        "W": 400,
        "pieces": [
            {
                "id": "l0",
                "quantity": 1,
                "vertices": [[0.0, 0.0], [36.0, 0.0], [36.0, 12.0], [12.0, 12.0], [12.0, 34.0], [0.0, 34.0]],
            }
        ],
    }
    base_out, base_v, _ = parity.safe_baseline(small_l)
    best, meta_sk = parity_i1.solve(small_l, budget=15.0, workdir=tmp_path / "ws", output_path=tmp_path / "s.json")
    assert meta_sk["smallkit_used"] is True
    assert meta_sk["log"]["smallkit_used"] is True
    assert meta_sk["log"]["ks"] == [32, 64, 96, 160]
    assert meta_sk["valid"] is True
    assert meta_sk["n"] > base_v["n"]
    ok, v, aud = parity.check_with_margin(small_l, best)
    assert ok is True and v["n"] == meta_sk["n"] and aud["margin_ok"] is True


def test_metrics_fields_and_t_reach_final_n_c3_branch(monkeypatch, tmp_path):
    """Metrics capture n_after_c2r1, excess_n1_after_c2r1, next_branch='c3', n_final, t_reach_final_n, timings."""
    # Piece 20x20 in 110x25 -> k=1 block width ~20, 5 kits need ~104.2 (fits 110), 6 kits need ~125 -> adjust L
    # Use L=106, W=25, pw=20, ph=20; fake block step=22:
    # k=1 width=20; 5 blocks with profile pad (~1.05): 5*20 + 4*1.05 = 104.2 <= 106 -> n_after_c2r1 = 5?
    # Better: directly mock compose_blocks_c2 to control excess cleanly.
    data = _make_rect_case(L=100, W=25, pw=20.0, ph=20.0)
    clock = {"t": 1000.0}
    monkeypatch.setattr(parity_i1.time, "perf_counter", lambda: clock["t"])

    def fake_baseline(_data):
        clock["t"] += 0.5
        empty = {"placements": []}
        _, v, aud = parity.check_with_margin(_data, empty)
        return empty, v, aud

    def fake_sparrow(doc, folder, seconds, seed, workers=1, compress_only=False, **kwargs):
        if compress_only:
            clock["t"] += 10.0
            # Return valid 4-kit layout within L=100 (4 * 20 + 3 * 1.5 = 84.5 <= 100)
            placed = [
                {"item_id": 0, "transformation": {"rotation": 0.0, "translation": [i * 22.0 + parity_i1.I1D_SEP, parity_i1.I1D_SEP]}}
                for i in range(4)
            ]
            return {
                "name": "kit",
                "min_item_separation": parity_i1.I1D_SEP,
                "strip_height": float(data["W"]) + 2.0 * parity_i1.I1D_SEP,
                "solution": {"strip_width": 86.0 + 2.0 * parity_i1.I1D_SEP, "layout": {"placed_items": placed}},
            }, {"returncode": 0, "hard_killed": False}
        clock["t"] += 2.0
        k = int(doc["items"][0]["demand"])
        return _fake_block_solution(k, parity.SEP, padded=True, strip_h=float(data["W"])), {"returncode": 0, "hard_killed": False}

    def fake_compose(_data, blocks, variants, target_n=None, fallback_budget=5.0, deadline=None):
        if target_n is None:
            clock["t"] += 0.2
            placed = [{"item_id": 0, "transformation": {"rotation": 0.0, "translation": [i * 22.0, 0.0]}} for i in range(3)]
            return placed, 64.0, 3, "profile"
        if target_n == 4:
            # 1.5% excess over L=100 -> triggers C3 by default
            placed = [{"item_id": 0, "transformation": {"rotation": 0.0, "translation": [i * 25.0, 0.0]}} for i in range(4)]
            return placed, 101.5, 4, "profile"
        return None, math.inf, 0, "none"

    monkeypatch.setattr(parity_i1, "check_sparrow_binary", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(parity, "safe_baseline", fake_baseline)
    monkeypatch.setattr(parity_i1, "run_sparrow_deadline", fake_sparrow)
    monkeypatch.setattr(parity, "compose_blocks_c2", fake_compose)
    monkeypatch.setattr(safety, "micro_jitter", lambda d, b, s, deadline=None: (b, {"applied": False}))

    # A: default (no early exit) -> enters C3 and reaches n=4
    out_a = tmp_path / "a.json"
    _, meta_a = parity_i1.solve(data, budget=120.0, seed=42, workdir=tmp_path / "wa", output_path=out_a)
    assert meta_a["n_after_c2r1"] == 3
    assert math.isclose(meta_a["excess_n1_after_c2r1"], 0.015, rel_tol=1e-9, abs_tol=1e-9)
    assert meta_a["next_branch"] == "c3"
    assert meta_a["early_exit_excess"] is None
    assert meta_a["early_exit_triggered"] is False
    assert meta_a["n_final"] == 4
    assert meta_a["n"] == 4
    assert meta_a["t_reach_final_n"] > meta_a["timings"]["baseline_s"] + meta_a["timings"]["c1_r1_s"]
    assert meta_a["t_reach_final_n"] <= meta_a["timings"]["total_s"]
    for key in ("baseline_s", "c1_r1_s", "c2_s", "excess_check_s", "c3_s", "final_s", "total_s"):
        assert key in meta_a["timings"]

    # B: early_exit_excess=0.02 -> 0.015 <= 0.02 so does NOT early exit; runs C3 and reaches n=4
    clock["t"] = 2000.0
    out_b = tmp_path / "b.json"
    _, meta_b = parity_i1.solve(data, budget=120.0, seed=42, workdir=tmp_path / "wb", output_path=out_b, early_exit_excess=0.02)
    assert meta_b["n_after_c2r1"] == 3
    assert meta_b["next_branch"] == "c3"
    assert meta_b["early_exit_excess"] == 0.02
    assert meta_b["early_exit_triggered"] is False
    assert meta_b["n_final"] == 4

    # C: early_exit_excess=0.01 -> 0.015 > 0.01 so DOES early exit; skips C3, stays n=3
    clock["t"] = 3000.0
    out_c = tmp_path / "c.json"
    _, meta_c = parity_i1.solve(data, budget=120.0, seed=42, workdir=tmp_path / "wc", output_path=out_c, early_exit_excess=0.01)
    assert meta_c["n_after_c2r1"] == 3
    assert math.isclose(meta_c["excess_n1_after_c2r1"], 0.015, rel_tol=1e-9, abs_tol=1e-9)
    assert meta_c["next_branch"] == "none"
    assert meta_c["early_exit_excess"] == 0.01
    assert meta_c["early_exit_triggered"] is True
    assert meta_c["c3_ran"] is False
    assert meta_c["c1_extended"] is False
    assert meta_c["n_final"] == 3
    assert meta_c["t_reach_final_n"] < meta_a["t_reach_final_n"]
    assert out_c.is_file()


def test_early_exit_skips_r2_and_cli_outputs_metrics(monkeypatch, tmp_path, capsys):
    """With excess > 2%, default enters r2; --early-exit-excess 0.02 skips r2; CLI writes metrics.json & stdout JSON."""
    data = _make_rect_case(L=100, W=25, pw=20.0, ph=20.0)
    r2_calls = {"count": 0}

    def fake_baseline(_data):
        empty = {"placements": []}
        _, v, aud = parity.check_with_margin(_data, empty)
        return empty, v, aud

    def fake_sparrow(doc, folder, seconds, seed, workers=1, **kwargs):
        if "c1_r2_" in folder.name:
            r2_calls["count"] += 1
        k = int(doc["items"][0]["demand"])
        return _fake_block_solution(k, parity.SEP, padded=True, strip_h=float(data["W"])), {"returncode": 0, "hard_killed": False}

    def fake_compose(_data, blocks, variants, target_n=None, fallback_budget=5.0, deadline=None):
        if target_n is None:
            placed = [{"item_id": 0, "transformation": {"rotation": 0.0, "translation": [i * 22.0, 0.0]}} for i in range(3)]
            return placed, 64.0, 3, "profile"
        if target_n == 4:
            # 3.5% excess over L=100 -> r2 by default, early-exit at X=0.02
            placed = [{"item_id": 0, "transformation": {"rotation": 0.0, "translation": [i * 26.0, 0.0]}} for i in range(4)]
            return placed, 103.5, 4, "profile"
        return None, math.inf, 0, "none"

    monkeypatch.setattr(parity_i1, "check_sparrow_binary", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(parity, "safe_baseline", fake_baseline)
    monkeypatch.setattr(parity_i1, "run_sparrow_deadline", fake_sparrow)
    monkeypatch.setattr(parity, "compose_blocks_c2", fake_compose)
    monkeypatch.setattr(safety, "micro_jitter", lambda d, b, s, deadline=None: (b, {"applied": False}))

    # Default -> enters r2
    _, meta_default = parity_i1.solve(data, budget=120.0, seed=42, workdir=tmp_path / "wdef", output_path=tmp_path / "def.json")
    assert meta_default["n_after_c2r1"] == 3
    assert math.isclose(meta_default["excess_n1_after_c2r1"], 0.035, rel_tol=1e-9, abs_tol=1e-9)
    assert meta_default["next_branch"] == "r2"
    assert meta_default["c1_extended"] is True
    assert meta_default["early_exit_triggered"] is False
    assert r2_calls["count"] > 0
    assert "c1_r2_s" in meta_default["timings"]
    assert "c2_r2_s" in meta_default["timings"]

    # CLI with --early-exit-excess 0.02 -> skips r2, writes .metrics.json and prints one JSON line
    r2_calls["count"] = 0
    inp_p = tmp_path / "in.json"
    out_p = tmp_path / "out.json"
    inp_p.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["parity_i1.py", "--input", str(inp_p), "--output", str(out_p), "--budget", "120", "--seed", "42", "--early-exit-excess", "0.02"],
    )
    rc = parity_i1.main()
    assert rc == 0
    assert r2_calls["count"] == 0

    stdout_lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert len(stdout_lines) == 1
    stdout_obj = json.loads(stdout_lines[0])
    metrics_obj = json.loads(out_p.with_suffix(".metrics.json").read_text(encoding="utf-8"))

    for obj in (stdout_obj, metrics_obj):
        assert obj["n_after_c2r1"] == 3
        assert math.isclose(obj["excess_n1_after_c2r1"], 0.035, rel_tol=1e-9, abs_tol=1e-9)
        assert obj["next_branch"] == "none"
        assert obj["n_final"] == 3
        assert isinstance(obj["t_reach_final_n"], float)
        assert obj["early_exit_excess"] == 0.02
        assert obj["early_exit_triggered"] is True
        assert "timings" in obj and "c2_s" in obj["timings"]

    # Invalid negative early_exit_excess raises ValueError
    with pytest.raises(ValueError):
        parity_i1.solve(data, budget=30.0, workdir=tmp_path / "wbad", early_exit_excess=-0.01)


# ---------------------------------------------------------------------------
# FE-KS unit tests (PARITY_KS_MODE = v1 / v2 / default)
# ---------------------------------------------------------------------------

def test_fe_ks_select_block_ks_modes(monkeypatch):
    """PARITY_KS_MODE selects ks for npk <= 20 only, leaving npk > 20 and smallkit untouched."""
    monkeypatch.delenv("PARITY_KS_MODE", raising=False)
    assert parity_i1.select_block_ks(30, 15, 96) == ([1, 2, 3, 4], False)
    assert parity_i1.select_block_ks(30, 20, 96) == ([1, 2, 3, 4], False)

    # V1: npk <= 20 -> [1, 2, 3, 4]; npk > 20 -> legacy; smallkit -> untouched
    monkeypatch.setenv("PARITY_KS_MODE", "v1")
    assert parity_i1.select_block_ks(30, 12, 96) == ([1, 2, 3, 4], False)
    assert parity_i1.select_block_ks(30, 20, 96) == ([1, 2, 3, 4], False)
    assert parity_i1.select_block_ks(3, 12, 96) == ([1, 2, 3], False)
    assert parity_i1.select_block_ks(30, 25, 96) == ([1, 2, 3], False)
    assert parity_i1.select_block_ks(4111, 1, 96) == ([32, 64, 96, 160], True)

    # V2: npk <= 20 -> [1, 2, 4, 6] with k*npk <= 120; npk > 20 -> legacy; smallkit -> untouched
    monkeypatch.setenv("PARITY_KS_MODE", "v2")
    assert parity_i1.select_block_ks(30, 12, 96) == ([1, 2, 4, 6], False)
    assert parity_i1.select_block_ks(30, 20, 96) == ([1, 2, 4, 6], False)
    assert parity_i1.select_block_ks(5, 15, 96) == ([1, 2, 4], False)
    assert parity_i1.select_block_ks(30, 21, 96) == ([1, 2, 3, 4], False)
    assert parity_i1.select_block_ks(30, 35, 96) == ([1, 2], False)
    assert parity_i1.select_block_ks(4111, 1, 96) == ([32, 64, 96, 160], True)

    # Invalid mode raises ValueError
    monkeypatch.setenv("PARITY_KS_MODE", "bad_mode")
    with pytest.raises(ValueError):
        parity_i1.select_block_ks(30, 15, 96)


def test_fe_ks_c1_time_allocation(monkeypatch, tmp_path):
    """V1/V2 give k=1 fixed 5s and split remainder evenly across k>1 when npk <= 20; control/npk>20 unchanged."""
    def _make_kit(npk: int, L: int = 120, W: int = 50):
        return {
            "L": L,
            "W": W,
            "pieces": [{"id": "p0", "quantity": npk, "vertices": [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]}],
        }

    def run_and_capture(data, env_mode):
        if env_mode is None:
            monkeypatch.delenv("PARITY_KS_MODE", raising=False)
        else:
            monkeypatch.setenv("PARITY_KS_MODE", env_mode)
        clock = {"t": 0.0}
        calls = []

        def fake_clock():
            return clock["t"]

        def fake_sparrow(doc, folder, seconds, seed, workers=1, **kwargs):
            k = int(doc["items"][0]["demand"]) // int(data["pieces"][0]["quantity"])
            calls.append((k, round(float(seconds), 2)))
            clock["t"] += float(seconds)
            return None, {"returncode": 0, "hard_killed": False}

        def fake_baseline(_d):
            empty = {"placements": []}
            _, v, aud = parity.check_with_margin(_d, empty)
            return empty, v, aud

        monkeypatch.setattr(parity_i1.time, "perf_counter", fake_clock)
        monkeypatch.setattr(parity_i1, "check_sparrow_binary", lambda *a, **k: (True, "ok"))
        monkeypatch.setattr(parity, "safe_baseline", fake_baseline)
        monkeypatch.setattr(parity_i1, "run_sparrow_deadline", fake_sparrow)
        monkeypatch.setattr(parity_i1, "run_legacy_fallback", lambda d, *a, **k: ({"placements": []}, {}))

        # Only inspect C1 r1 calls (stop before proxy by using early_exit_excess=0 and capturing first len(ks) calls)
        _, meta = parity_i1.solve(
            data,
            budget=120.0,
            seed=42,
            workdir=tmp_path / f"w_{env_mode}_{data['pieces'][0]['quantity']}",
            output_path=tmp_path / f"o_{env_mode}_{data['pieces'][0]['quantity']}.json",
            early_exit_excess=0.0,
        )
        return calls[: len(meta["log"]["ks"])], meta

    # npk = 12 (<= 20, U ~ 31 -> not smallkit)
    data12 = _make_kit(12, L=120, W=50)
    c_ctrl, m_ctrl = run_and_capture(data12, None)
    assert m_ctrl["log"]["ks"] == [1, 2, 3, 4]
    assert [k for k, _ in c_ctrl] == [1, 2, 3, 4]
    assert all(math.isclose(s, 15.0, abs_tol=0.1) for _, s in c_ctrl)

    c_v1, m_v1 = run_and_capture(data12, "v1")
    assert m_v1["log"]["ks"] == [1, 2, 3, 4]
    assert c_v1[0] == (1, 5.0)
    assert [k for k, _ in c_v1[1:]] == [2, 3, 4]
    assert all(math.isclose(s, 55.0 / 3.0, abs_tol=0.1) for _, s in c_v1[1:])

    c_v2, m_v2 = run_and_capture(data12, "v2")
    assert m_v2["log"]["ks"] == [1, 2, 4, 6]
    assert c_v2[0] == (1, 5.0)
    assert [k for k, _ in c_v2[1:]] == [2, 4, 6]
    assert all(math.isclose(s, 55.0 / 3.0, abs_tol=0.1) for _, s in c_v2[1:])

    # npk = 25 (> 20) -> V2 must keep exact legacy ks=[1,2,3] and even split 20s each
    data25 = _make_kit(25, L=200, W=50)
    c_big, m_big = run_and_capture(data25, "v2")
    assert m_big["log"]["ks"] == [1, 2, 3]
    assert [k for k, _ in c_big] == [1, 2, 3]
    assert all(math.isclose(s, 20.0, abs_tol=0.1) for _, s in c_big)



