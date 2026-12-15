"""Run G-PORTABLE 4-container verification inside disposable Docker container."""
from __future__ import annotations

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


def _check_ldd(bin_path: Path) -> dict:
    assert os.access(bin_path, os.X_OK), f"Binary not executable: {bin_path}"
    proc = sp.run(["ldd", str(bin_path)], capture_output=True, text=True)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    errs = [
        line.strip()
        for line in combined.splitlines()
        if any(tok in line for tok in ("not found", "GLIBC_", "GLIBCXX_", "CXXABI_"))
    ]
    return {"rc": proc.returncode, "errors": errs}


def main() -> int:
    assert os.environ.get("GITHUB_RUN_ID") and Path.cwd() == Path("/w")
    assert sys.version_info[:2] == (3, 12)

    pkg = Path("/w/pkg_portable")
    for line in (pkg / "requirements.lock.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        name, version = line.split("==")
        assert importlib.metadata.version(name) == version, f"{name}: {importlib.metadata.version(name)} != {version}"

    cpus = sorted(os.sched_getaffinity(0))[:3]
    assert len(cpus) == 3, f"Need 3 CPUs, got {cpus}"
    os.sched_setaffinity(0, cpus)

    sys.path[:0] = [str(pkg / "checker"), str(pkg / "solver")]
    from checker import check_files, load_json_text, parse_instance  # noqa: E402
    from safety import margin_audit  # noqa: E402

    bins = [
        pkg / "solver" / "parity_i1" / "bin" / "sparrow_i1",
        pkg / "solver" / "PS_WARM" / "bin" / "rebuilt_irregular",
        pkg / "solver" / "PS_WARM" / "bin" / "warm_runner",
    ]
    ldd_info = {b.name: _check_ldd(b) for b in bins}
    loader_errors = {name: info["errors"] for name, info in ldd_info.items()}

    sparrow_help = sp.run([str(bins[0]), "--help"], capture_output=True, text=True)
    sparrow_help_ok = sparrow_help.returncode == 0
    ps_probe = sp.run([str(bins[1]), "-h"], capture_output=True, text=True)
    ps_probe_out = (ps_probe.stdout or "") + (ps_probe.stderr or "")
    ps_help_ok = (ps_probe.returncode in (0, 1)) and ("error while loading shared libraries" not in ps_probe_out) and ("not found" not in ps_probe_out)
    wr_probe = sp.run([str(bins[2])], capture_output=True, text=True)
    wr_probe_out = (wr_probe.stdout or "") + (wr_probe.stderr or "")
    wr_load_ok = (wr_probe.returncode in (0, 1, 2)) and ("error while loading shared libraries" not in wr_probe_out) and ("not found" not in wr_probe_out)

    image = os.environ["CONTAINER_IMAGE"]
    repo = os.environ["GITHUB_REPOSITORY"]
    run_id = os.environ["GITHUB_RUN_ID"]
    solver_commit = os.environ["SOLVER_COMMIT"]

    cases = [
        ("btc", "set_000000", Path("/w/btc/set_000000.json")),
        ("btc", "set_000001", Path("/w/btc/set_000001.json")),
        ("btc", "set_000003", Path("/w/btc/set_000003.json")),
        ("edge", "unplaceable", pkg / "bench" / "data" / "edge" / "unplaceable.json"),
    ]

    out_dir = Path("/w/out")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "container_rows.jsonl"
    rows = []
    failures = []

    if any(loader_errors.values()):
        failures.append(f"loader_errors={loader_errors}")
    if not sparrow_help_ok:
        failures.append(f"sparrow_i1 --help rc={sparrow_help.returncode}")
    if not ps_help_ok:
        failures.append(f"rebuilt_irregular load failed: rc={ps_probe.returncode}")
    if not wr_load_ok:
        failures.append(f"warm_runner load failed: rc={wr_probe.returncode}")

    for kind, case_id, inp in cases:
        assert inp.is_file(), f"Missing input: {inp}"
        data = load_json_text(inp.read_text(encoding="utf-8-sig"))
        inst = parse_instance(data)
        upper_bound_u = int(math.floor(data["L"] * data["W"] / inst.kit_area))

        tmp = Path("/w/tmp") / case_id
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True, exist_ok=True)
        out_file = tmp / "output.json"
        log_file = tmp / "solver.log"

        cmd = [
            sys.executable,
            str(pkg / "solver" / "solve.py"),
            "--input",
            str(inp),
            "--output",
            str(out_file),
            "--budget",
            "120",
            "--seed",
            "42",
        ]
        start = time.perf_counter()
        timed_out = False
        with log_file.open("w", encoding="utf-8", errors="replace") as fh:
            proc = sp.Popen(cmd, stdout=fh, stderr=sp.STDOUT, cwd=str(pkg))
            try:
                try:
                    psutil.Process(proc.pid).cpu_affinity(cpus)
                except psutil.NoSuchProcess:
                    pass
                try:
                    proc.wait(timeout=120.0)
                except sp.TimeoutExpired:
                    _stop_tree(proc.pid)
                    proc.wait(timeout=3)
                    timed_out = True
            except BaseException:
                _stop_tree(proc.pid)
                raise
        wall_s = round(time.perf_counter() - start, 3)
        rc = "timeout" if timed_out else proc.returncode

        checker_valid = False
        margin_ok = False
        min_gap_lb = None
        n = 0
        utilization = 0.0
        checker_errors = []
        if out_file.exists():
            v = check_files(inp, out_file)
            checker_valid = bool(v.get("valid", False))
            n = int(v.get("n", 0))
            utilization = float(v.get("utilization", 0.0))
            checker_errors = [str(e) for e in v.get("errors", [])[:5]]
            if checker_valid:
                out_data = json.loads(out_file.read_text(encoding="utf-8-sig"))
                aud = margin_audit(data, out_data, required=1.0001)
                margin_ok = bool(aud.get("margin_ok", False))
                lb = aud.get("minimum_gap_lower_bound_mm")
                min_gap_lb = None if lb is None else round(float(lb), 6)
        else:
            checker_errors = ["missing_output_file"]

        metrics_file = out_file.with_suffix(".metrics.json")
        m = json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else {}
        source = m.get("source")
        sparrow_ok = m.get("sparrow_ok")
        if sparrow_ok is None:
            sparrow_ok = m.get("log", {}).get("sparrow_ok")
        baseline_n = m.get("log", {}).get("baseline", {}).get("n")
        valid = (not timed_out) and (rc == 0) and checker_valid and margin_ok
        shelf = bool(source.startswith("baseline")) if isinstance(source, str) else None

        row = {
            "suite": "container",
            "image": image,
            "libc": list(platform.libc_ver()),
            "python": platform.python_version(),
            "kind": kind,
            "case_id": case_id,
            "solver_commit": solver_commit,
            "n": n,
            "upper_bound_U": upper_bound_u,
            "utilization": round(utilization, 6),
            "valid": valid,
            "checker_valid": checker_valid,
            "margin_ok": margin_ok,
            "min_gap_lb_mm": min_gap_lb,
            "sparrow_ok": sparrow_ok,
            "source": source,
            "baseline_n": baseline_n,
            "shelf": shelf,
            "workers": m.get("workers"),
            "wall_s": wall_s,
            "rc": rc,
            "checker_errors": checker_errors,
            "loader_errors": loader_errors,
            "sparrow_help_ok": sparrow_help_ok,
            "ps_help_ok": ps_help_ok,
            "wr_load_ok": wr_load_ok,
            "repo": repo,
            "run_id": run_id,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        with rows_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        if not valid:
            failures.append(f"{image}/{case_id}: valid=False (rc={rc}, checker={checker_valid}, margin={margin_ok})")
        if sparrow_ok is not True:
            failures.append(f"{image}/{case_id}: sparrow_ok={sparrow_ok}")
        if kind == "btc" and (not source or source.startswith("baseline")):
            failures.append(f"{image}/{case_id}: fell back to shelf (source={source})")
        if kind == "edge" and case_id == "unplaceable" and n != 0:
            failures.append(f"{image}/{case_id}: expected n=0, got {n}")

        shutil.rmtree(tmp, ignore_errors=True)

    if failures:
        print("CONTAINER CHECK FAILED:", failures, file=sys.stderr)
        return 1
    print(f"CONTAINER CHECK PASSED: {image} ({len(rows)} cases)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
