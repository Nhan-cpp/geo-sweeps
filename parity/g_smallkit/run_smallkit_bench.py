"""Paired GitHub Actions benchmark runner for G-SMALLKIT (g/smallkit vs main fd8f502).

Runs old (main fd8f502) and new (g/smallkit) paired on the same runner with:
  - 3 CPUs pinned via taskset -c 0-2 and --threads 3
  - 120 s budget, seed 42
  - alternating (old, new) / (new, old) execution order by case index
  - unchanged checker (checker/checker.py) + safety.margin_audit (>= 1.0001 mm)
  - explicit smallkit_used recording from solver .metrics.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time
from typing import Any


def _run_one(
    pkg_dir: Path,
    input_path: Path,
    work_dir: Path,
    budget: float,
    seed: int,
    cpus: int,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    out_path = work_dir / "output.json"
    metrics_path = work_dir / "output.metrics.json"
    log_path = work_dir / "solver.log"

    solver_py = pkg_dir / "solver" / "parity_i1" / "parity_i1.py"
    cmd = [
        sys.executable,
        str(solver_py),
        "--input",
        str(input_path),
        "--output",
        str(out_path),
        "--budget",
        str(float(budget)),
        "--seed",
        str(int(seed)),
        "--threads",
        str(int(cpus)),
    ]
    if shutil.which("taskset") and cpus >= 1:
        cpu_spec = "0" if cpus == 1 else f"0-{cpus - 1}"
        cmd = ["taskset", "-c", cpu_spec] + cmd

    env = dict(os.environ)
    env["SPARROW_I1_EXE"] = str(pkg_dir / "solver" / "parity_i1" / "bin" / "sparrow_i1")
    env["PS_NATIVE_EXE"] = str(pkg_dir / "solver" / "PS_WARM" / "bin" / "rebuilt_irregular")

    t0 = time.perf_counter()
    timed_out = False
    exit_code: int | None = None
    hard_timeout = float(budget) + 25.0

    with log_path.open("w", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(work_dir),
            env=env,
            stdout=logf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            exit_code = int(proc.wait(timeout=hard_timeout))
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
            exit_code = -9

    wall_s = round(time.perf_counter() - t0, 3)

    metrics: dict[str, Any] = {}
    if metrics_path.is_file():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            metrics = {}

    return {
        "out_path": out_path,
        "wall_s": wall_s,
        "exit_code": exit_code,
        "timeout": timed_out,
        "crashed": bool(timed_out or exit_code != 0),
        "metrics": metrics,
    }


def _evaluate_output(
    checker_mod: Any,
    safety_mod: Any,
    input_path: Path,
    out_path: Path,
) -> dict[str, Any]:
    data = json.loads(input_path.read_text(encoding="utf-8-sig"))
    inst = checker_mod.parse_instance(data)
    ub = int(math.floor(float(data["L"]) * float(data["W"]) / inst.kit_area))
    npk = sum(int(p["quantity"]) for p in data["pieces"])
    ntypes = len(data["pieces"])

    if not out_path.is_file():
        return {
            "upper_bound_U": ub,
            "npk": npk,
            "ntypes": ntypes,
            "n": 0,
            "raw_n": 0,
            "utilization": 0.0,
            "valid": False,
            "checker_valid": False,
            "margin_ok": False,
            "min_gap_lb_mm": None,
            "checker_errors": ["output_missing"],
        }

    try:
        output = json.loads(out_path.read_text(encoding="utf-8"))
        verdict = checker_mod.check(data, output)
        audit = safety_mod.margin_audit(data, output, required=1.0001)
    except Exception as exc:  # noqa: BLE001
        return {
            "upper_bound_U": ub,
            "npk": npk,
            "ntypes": ntypes,
            "n": 0,
            "raw_n": 0,
            "utilization": 0.0,
            "valid": False,
            "checker_valid": False,
            "margin_ok": False,
            "min_gap_lb_mm": None,
            "checker_errors": [f"{type(exc).__name__}: {exc}"],
        }

    checker_valid = bool(verdict.get("valid"))
    margin_ok = bool(audit.get("margin_ok"))
    valid = bool(checker_valid and margin_ok)
    raw_n = int(verdict.get("n", 0))
    n = raw_n if valid else 0
    util = float(n * inst.kit_area / (float(data["L"]) * float(data["W"]))) if valid else 0.0
    return {
        "upper_bound_U": ub,
        "npk": npk,
        "ntypes": ntypes,
        "n": n,
        "raw_n": raw_n,
        "utilization": round(util, 6),
        "valid": valid,
        "checker_valid": checker_valid,
        "margin_ok": margin_ok,
        "min_gap_lb_mm": audit.get("minimum_gap_lower_bound_mm"),
        "checker_errors": (verdict.get("errors") or [])[:3],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", required=True, choices=["smallkit4", "thanh20", "btc50", "btc10"])
    ap.add_argument("--manifest", required=True, help="JSON list of case descriptors")
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--old-pkg", required=True)
    ap.add_argument("--new-pkg", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--budget", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpus", type=int, default=3)
    args = ap.parse_args()

    old_pkg = Path(args.old_pkg).resolve()
    new_pkg = Path(args.new_pkg).resolve()
    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Import unchanged checker and safety from old_pkg (main fd8f502)
    sys.path.insert(0, str(old_pkg / "checker"))
    sys.path.insert(0, str(old_pkg / "solver"))
    import checker as checker_mod  # noqa: E402
    import safety as safety_mod  # noqa: E402

    # Hard guard against locked test cases
    cleanup_plan = old_pkg / "bench" / "cleanup_plan.json"
    locked_ids = (
        set(json.loads(cleanup_plan.read_text(encoding="utf-8"))["locked_ids"])
        if cleanup_plan.is_file()
        else set()
    )

    cases = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    selected = [(idx, c) for idx, c in enumerate(cases) if idx % args.shards == args.shard]
    rows_path = out_dir / f"rows_{args.suite}_s{args.shard}.jsonl"

    for idx, case in selected:
        case_id = str(case["case_id"])
        if case_id in locked_ids or "test_locked" in str(case["rel_path"]):
            raise RuntimeError(f"Refusing to run locked case: {case_id}")
        cand_paths = [
            (data_root / case["rel_path"]).resolve(),
            (data_root / Path(case["rel_path"]).name).resolve(),
        ]
        input_path = next((p for p in cand_paths if p.is_file()), cand_paths[0])
        if not input_path.is_file():
            raise FileNotFoundError(f"Missing input file: {cand_paths}")

        order = [("old", old_pkg), ("new", new_pkg)] if (idx % 2 == 0) else [("new", new_pkg), ("old", old_pkg)]
        for run_pos, (version, pkg) in enumerate(order):
            work = out_dir / "work" / f"{idx:03d}_{case_id}_{version}"
            run_info = _run_one(pkg, input_path, work, budget=args.budget, seed=args.seed, cpus=args.cpus)
            ev = _evaluate_output(checker_mod, safety_mod, input_path, run_info["out_path"])
            m = run_info["metrics"]
            log_m = m.get("log") if isinstance(m.get("log"), dict) else {}
            smallkit_used = bool(m.get("smallkit_used", log_m.get("smallkit_used", False)))
            row = {
                "suite": args.suite,
                "case_idx": idx,
                "case_id": case_id,
                "rel_path": case["rel_path"],
                "set": case.get("set"),
                "class": case.get("class"),
                "version": version,
                "run_order": run_pos,
                "cpus": args.cpus,
                "seed": args.seed,
                "budget": args.budget,
                "platform": platform.platform(),
                "wall_s": run_info["wall_s"],
                "exit_code": run_info["exit_code"],
                "timeout": run_info["timeout"],
                "crashed": run_info["crashed"],
                "source": m.get("source"),
                "smallkit_used": smallkit_used,
                "ks": log_m.get("ks"),
                "workers": m.get("workers"),
                "sparrow_ok": m.get("sparrow_ok"),
                "c3_ran": m.get("c3_ran"),
                "c1_extended": m.get("c1_extended"),
                "c1_reject_reasons": m.get("c1_reject_reasons"),
                "timings": m.get("timings"),
                **ev,
            }
            with rows_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            print(
                json.dumps(
                    {
                        "suite": args.suite,
                        "idx": idx,
                        "case_id": case_id,
                        "ver": version,
                        "n": row["n"],
                        "U": row["upper_bound_U"],
                        "valid": row["valid"],
                        "smallkit_used": row["smallkit_used"],
                        "ks": row["ks"],
                        "src": row["source"],
                        "wall_s": row["wall_s"],
                    }
                ),
                flush=True,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
