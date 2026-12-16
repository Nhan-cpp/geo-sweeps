"""Paired GitHub Actions benchmark runner for GEMINI_GAP_1216_SPEC."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import psutil

VARIANT_FLAGS: dict[str, list[str]] = {
    "C": ["--early-exit-excess", "0.01"],
    "B": ["--early-exit-excess", "0.01", "--gap-b"],
    "E": ["--early-exit-excess", "0.01", "--gap-e"],
    "T": ["--early-exit-excess", "0.01", "--gap-t"],
    "L": ["--early-exit-excess", "0.01", "--gap-l"],
    "BL": ["--early-exit-excess", "0.01", "--gap-b", "--gap-l"],
}


def _stop_tree(pid: int) -> None:
    try:
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
    except psutil.NoSuchProcess:
        return
    for proc in children + [parent]:
        try:
            proc.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(children + [parent], timeout=3)


def _run_solver(cmd: list[str], budget: float, cpus: list[int], cwd: Path, log_path: Path) -> dict:
    start = time.perf_counter()
    timed_out = False
    crashed = False
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(cwd))
        try:
            try:
                handle = psutil.Process(proc.pid)
                handle.cpu_affinity(cpus)
                if sorted(handle.cpu_affinity()) != cpus:
                    raise RuntimeError("CPU affinity mismatch")
            except psutil.NoSuchProcess:
                pass
            remaining = max(0.001, budget - (time.perf_counter() - start))
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                _stop_tree(proc.pid)
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
                timed_out = True
        except BaseException:
            _stop_tree(proc.pid)
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
            raise
    wall_s = time.perf_counter() - start
    exit_code = proc.returncode
    if timed_out or wall_s > budget:
        timed_out, crashed, status = True, False, "TIMEOUT"
    elif exit_code != 0:
        timed_out, crashed, status = False, True, "CRASH"
    else:
        timed_out, crashed, status = False, False, "OK"
    return {
        "status": status,
        "crashed": crashed,
        "timeout": timed_out,
        "exit_code": exit_code,
        "wall_s": round(float(wall_s), 3),
    }


def _grade(inp: Path, data: dict, out_file: Path, exec_info: dict, check_files_fn, margin_audit_fn) -> dict:
    checker_valid = False
    margin_ok = False
    min_gap_lb = None
    raw_n = 0
    raw_util = 0.0
    checker_errors: list[str] = []

    if out_file.exists():
        try:
            v = check_files_fn(inp, out_file)
            checker_valid = bool(v.get("valid", False))
            raw_n = int(v.get("n", 0))
            raw_util = float(v.get("utilization", 0.0))
            checker_errors = [str(e) for e in v.get("errors", [])[:5]]
        except Exception as exc:
            checker_errors = [f"checker_exception:{exc}"]
        if checker_valid:
            try:
                out_data = json.loads(out_file.read_text(encoding="utf-8-sig"))
                aud = margin_audit_fn(data, out_data, required=1.0001)
                margin_ok = bool(aud.get("margin_ok", False))
                lb = aud.get("minimum_gap_lower_bound_mm")
                min_gap_lb = None if lb is None else round(float(lb), 6)
                if not margin_ok and not checker_errors:
                    checker_errors = [f"margin_audit_failed:{min_gap_lb}"]
            except Exception as exc:
                margin_ok = False
                checker_errors.append(f"margin_audit_exception:{exc}")
    else:
        checker_errors = ["missing_output_file"]

    valid = (exec_info["status"] == "OK") and checker_valid and margin_ok
    return {
        "n": raw_n if valid else 0,
        "utilization": round(raw_util if valid else 0.0, 6),
        "valid": valid,
        "checker_valid": checker_valid,
        "margin_ok": margin_ok,
        "min_gap_lb_mm": min_gap_lb,
        "raw_n": raw_n,
        "checker_errors": checker_errors,
    }


def _extract_diag(metrics_path: Path) -> dict:
    if not metrics_path.is_file():
        return {}
    try:
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        lg = m.get("log") or {}
        c3_list = lg.get("c3") or []
        e_diag = None
        for ev in c3_list:
            if ev.get("mode") == "gap_e_two_stage":
                e_diag = {
                    "stage2_triggered": ev.get("stage2_triggered"),
                    "won_stage": ev.get("won_stage"),
                    "stage2_gate": ev.get("stage2_gate"),
                    "stage2_error": (ev.get("stage2") or {}).get("error"),
                    "reason": ev.get("reason"),
                }
                break
        gb = lg.get("gap_b") or {}
        gl = lg.get("gap_l")
        gt = lg.get("gap_t")
        return {
            "source": m.get("source"),
            "workers": m.get("workers"),
            "sparrow_ok": m.get("sparrow_ok"),
            "n_after_c2r1": m.get("n_after_c2r1"),
            "excess_n1_after_c2r1": m.get("excess_n1_after_c2r1"),
            "next_branch": m.get("next_branch"),
            "early_exit_triggered": m.get("early_exit_triggered"),
            "c3_ran": m.get("c3_ran"),
            "c1_extended": m.get("c1_extended"),
            "t_reach_final_n": m.get("t_reach_final_n"),
            "gap_b_n1": gb.get("n1_strip"),
            "gap_e": e_diag,
            "gap_t": gt,
            "gap_l": {k: gl.get(k) for k in ("ran", "blocks_tried", "blocks_improved", "total_saved_mm", "elapsed_s")} if isinstance(gl, dict) else None,
        }
    except Exception:
        return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--items", required=True, help="Comma-separated case_ids")
    ap.add_argument("--variants", required=True, help="Comma-separated variants from C,B,E,T,L,BL")
    ap.add_argument("--seeds", default="42", help="Comma-separated seeds")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--repo", default="")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--budget", type=float, default=120.0)
    ap.add_argument("--cpus", type=int, default=3)
    args = ap.parse_args()

    pkg = Path(args.pkg).resolve()
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    logs_dir = out_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    sys.path[:0] = [str(pkg / "checker"), str(pkg / "solver")]
    from checker import check_files, load_json_text, parse_instance  # noqa: E402
    from safety import margin_audit  # noqa: E402

    avail = sorted(psutil.Process().cpu_affinity())
    if len(avail) < args.cpus:
        raise RuntimeError(f"Runner has only {len(avail)} CPUs, need {args.cpus}")
    cpus = avail[: args.cpus]
    psutil.Process().cpu_affinity(cpus)

    items = [x.strip() for x in args.items.split(",") if x.strip()]
    variants = [x.strip() for x in args.variants.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    for v in variants:
        if v not in VARIANT_FLAGS:
            raise ValueError(f"Unknown variant: {v}")

    rows_path = out_dir / "rows.jsonl"
    rows: list[dict] = []

    for pos, cid in enumerate(items):
        inp = data_dir / f"{cid}.json"
        if not inp.is_file():
            raise FileNotFoundError(f"Missing input {cid}: {inp}")
        data = load_json_text(inp.read_text(encoding="utf-8-sig"))
        inst = parse_instance(data)
        ub = int(math.floor(data["L"] * data["W"] / inst.kit_area))

        for s_idx, seed in enumerate(seeds):
            # Rotate variant order deterministically per (slot, pos, s_idx) to neutralize order bias
            rot = (args.slot + pos + s_idx) % len(variants)
            ordered = variants[rot:] + variants[:rot]
            for order_pos, vname in enumerate(ordered, start=1):
                work_tmp = out_dir / f"_tmp_{cid}_s{seed}_{vname}"
                if work_tmp.exists():
                    shutil.rmtree(work_tmp)
                work_tmp.mkdir(parents=True, exist_ok=True)
                out_file = work_tmp / "out.json"
                log_file = logs_dir / f"{cid}_s{seed}_{vname}.log"

                cmd = [
                    sys.executable,
                    str(pkg / "solver" / "solve.py"),
                    "--input",
                    str(inp),
                    "--output",
                    str(out_file),
                    "--seed",
                    str(seed),
                    *VARIANT_FLAGS[vname],
                ]
                exec_info = _run_solver(cmd, args.budget, cpus, pkg, log_file)
                grade = _grade(inp, data, out_file, exec_info, check_files, margin_audit)
                diag = _extract_diag(out_file.with_suffix(".metrics.json"))

                row = {
                    "stage": args.stage,
                    "case_id": cid,
                    "variant": vname,
                    "seed": seed,
                    "run_order": order_pos,
                    "n": grade["n"],
                    "utilization": grade["utilization"],
                    "valid": grade["valid"],
                    "checker_valid": grade["checker_valid"],
                    "margin_ok": grade["margin_ok"],
                    "min_gap_lb_mm": grade["min_gap_lb_mm"],
                    "wall_s": exec_info["wall_s"],
                    "exit_code": exec_info["exit_code"],
                    "status": exec_info["status"],
                    "crashed": exec_info["crashed"],
                    "timeout": exec_info["timeout"],
                    "upper_bound_U": ub,
                    "checker_errors": grade["checker_errors"],
                    "repo": args.repo,
                    "run_id": args.run_id,
                    **diag,
                }
                rows.append(row)
                print(
                    json.dumps(
                        {
                            k: row.get(k)
                            for k in (
                                "stage", "case_id", "variant", "seed", "n", "utilization",
                                "valid", "wall_s", "excess_n1_after_c2r1", "next_branch",
                                "early_exit_triggered", "source",
                            )
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                shutil.rmtree(work_tmp, ignore_errors=True)

            with rows_path.open("w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
