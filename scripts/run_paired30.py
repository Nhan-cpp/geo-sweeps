"""Run paired Ubuntu 24.04 comparison: g/portable vs main fd8f502 on BTC790 batch."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess as sp
import sys
import time
import psutil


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


def _run_one(cmd: list[str], budget: float, cpus: list[int], cwd: Path, log_path: Path) -> dict:
    start = time.perf_counter()
    timed_out = False
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = sp.Popen(cmd, stdout=fh, stderr=sp.STDOUT, cwd=str(cwd))
        try:
            try:
                handle = psutil.Process(proc.pid)
                handle.cpu_affinity(cpus)
                actual = sorted(handle.cpu_affinity())
                if actual != cpus:
                    raise RuntimeError(f"CPU affinity mismatch {actual} != {cpus}")
            except psutil.NoSuchProcess:
                pass
            try:
                proc.wait(timeout=budget)
            except sp.TimeoutExpired:
                _stop_tree(proc.pid)
                try:
                    proc.wait(timeout=3)
                except sp.TimeoutExpired:
                    pass
                timed_out = True
        except BaseException:
            _stop_tree(proc.pid)
            raise
    wall_s = time.perf_counter() - start
    rc = proc.returncode
    if timed_out or wall_s > budget:
        status = "TIMEOUT"
        timed_out = True
        crashed = False
    elif rc != 0:
        status = "CRASH"
        crashed = True
    else:
        status = "OK"
        crashed = False
    return {
        "status": status,
        "crashed": crashed,
        "timeout": timed_out,
        "exit_code": rc,
        "wall_s": round(float(wall_s), 3),
        "cpus_pinned": len(cpus),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-id", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--portable-pkg", required=True)
    ap.add_argument("--main-pkg", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--portable-commit", required=True)
    ap.add_argument("--main-commit", required=True)
    ap.add_argument("--budget", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    portable_pkg = Path(args.portable_pkg).resolve()
    main_pkg = Path(args.main_pkg).resolve()
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    assert sys.version_info[:2] == (3, 12)
    for line in (portable_pkg / "requirements.lock.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        name, version = line.split("==")
        assert importlib.metadata.version(name) == version

    avail = sorted(psutil.Process().cpu_affinity())
    assert len(avail) >= 3, f"Need >=3 CPUs, got {avail}"
    cpus = avail[:3]
    psutil.Process().cpu_affinity(cpus)

    sys.path[:0] = [str(portable_pkg / "checker"), str(portable_pkg / "solver")]
    from checker import check_files, load_json_text, parse_instance  # noqa: E402
    from safety import margin_audit  # noqa: E402

    items = [x.strip() for x in args.items.split(",") if x.strip()]
    rows_path = out_dir / "paired_rows.jsonl"
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    run_id = os.environ.get("GITHUB_RUN_ID", "")

    for pos, cid in enumerate(items):
        inp = data_dir / f"{cid}.json"
        assert inp.is_file(), f"Missing input: {inp}"
        data = load_json_text(inp.read_text(encoding="utf-8-sig"))
        inst = parse_instance(data)
        upper_bound_u = int(math.floor(data["L"] * data["W"] / inst.kit_area))

        versions = [
            ("portable", args.portable_commit, portable_pkg),
            ("main", args.main_commit, main_pkg),
        ]
        if pos % 2 == 1:
            versions.reverse()

        for order_pos, (ver_name, commit_sha, pkg_path) in enumerate(versions, start=1):
            work_tmp = out_dir / f"_tmp_{cid}_{ver_name}"
            if work_tmp.exists():
                shutil.rmtree(work_tmp)
            work_tmp.mkdir(parents=True, exist_ok=True)
            out_file = work_tmp / "out.json"
            log_file = work_tmp / "solver.log"

            cmd = [
                sys.executable,
                str(pkg_path / "solver" / "solve.py"),
                "--input",
                str(inp),
                "--output",
                str(out_file),
                "--budget",
                str(int(args.budget)),
                "--seed",
                str(args.seed),
            ]
            exec_info = _run_one(cmd, args.budget, cpus, pkg_path, log_file)

            checker_valid = False
            margin_ok = False
            min_gap_lb = None
            raw_n = 0
            raw_util = 0.0
            checker_errors = []
            if out_file.exists():
                v = check_files(inp, out_file)
                checker_valid = bool(v.get("valid", False))
                raw_n = int(v.get("n", 0))
                raw_util = float(v.get("utilization", 0.0))
                checker_errors = [str(e) for e in v.get("errors", [])[:5]]
                if checker_valid:
                    out_data = json.loads(out_file.read_text(encoding="utf-8-sig"))
                    aud = margin_audit(data, out_data, required=1.0001)
                    margin_ok = bool(aud.get("margin_ok", False))
                    lb = aud.get("minimum_gap_lower_bound_mm")
                    min_gap_lb = None if lb is None else round(float(lb), 6)
                    if not margin_ok and not checker_errors:
                        checker_errors = [f"margin_audit_failed: {min_gap_lb}"]
            else:
                checker_errors = ["missing_output_file"]

            valid = (not exec_info["crashed"]) and (not exec_info["timeout"]) and checker_valid and margin_ok
            metrics_file = out_file.with_suffix(".metrics.json")
            m = json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else {}
            source = m.get("source")
            sparrow_ok = m.get("sparrow_ok")
            if sparrow_ok is None:
                sparrow_ok = m.get("log", {}).get("sparrow_ok")

            row = {
                "suite": "paired30",
                "batch_id": args.batch_id,
                "case_id": cid,
                "version": ver_name,
                "commit": commit_sha,
                "run_order": order_pos,
                "cpus": 3,
                "libc": list(platform.libc_ver()),
                "python": platform.python_version(),
                "n": raw_n if valid else 0,
                "raw_n": raw_n,
                "upper_bound_U": upper_bound_u,
                "utilization": round(raw_util, 6) if valid else 0.0,
                "valid": valid,
                "checker_valid": checker_valid,
                "margin_ok": margin_ok,
                "min_gap_lb_mm": min_gap_lb,
                "sparrow_ok": sparrow_ok,
                "source": source,
                "baseline_n": m.get("log", {}).get("baseline", {}).get("n"),
                "workers": m.get("workers"),
                "wall_s": exec_info["wall_s"],
                "exit_code": exec_info["exit_code"],
                "status": exec_info["status"],
                "crashed": exec_info["crashed"],
                "timeout": exec_info["timeout"],
                "checker_errors": checker_errors,
                "repo": repo,
                "run_id": run_id,
            }
            print(json.dumps(row, ensure_ascii=False), flush=True)
            with rows_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            shutil.rmtree(work_tmp, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
