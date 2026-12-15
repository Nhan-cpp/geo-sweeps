"""Run frozen solvers with the same inputs, wall budget, CPU set and judge."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

import psutil

from checker import check_files, load_json_text, parse_instance

METHODS = ["baseline", "packingsolver", "sparrow", "portfolio"]
ROOT = Path(__file__).parent.resolve()
SOURCE = ROOT.parent/"IT_Hackathon_2026_E2E_20261210"
DATA = ROOT.parent/"IT_Hackathon_2026_20261205/sources/ITHackathon/train"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ensure_gate(root=ROOT):
    root = Path(root)
    report = json.loads((root/"artifacts/corpus_audit.json").read_text())
    qa = json.loads((root/"artifacts/qa_gate.json").read_text())
    if report["status"] != "PASS" or qa["status"] != "PASS":
        raise ValueError("Checker and harness must pass qualification before benchmarking")
    for manifest in (report["hashes"], qa["hashes"]):
        for name, expected in manifest.items():
            if sha(root/name) != expected:
                raise ValueError(f"Qualification is stale: {name}")
    return {"corpus": report["cases"], "qa": qa["tests"], "qa_gate_sha256": sha(root/"artifacts/qa_gate.json")}


def _stop_tree(pid):
    try:
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
    except psutil.NoSuchProcess:
        return
    # Only this launched process and its descendants; never search by process name.
    for process in children+[parent]:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(children+[parent], timeout=2)


def run_process(command, budget, cpus, logfile):
    start = time.perf_counter()
    with Path(logfile).open("w", encoding="utf8") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        try:
            handle = psutil.Process(process.pid)
            handle.cpu_affinity(cpus)
            actual = handle.cpu_affinity()
            if actual != cpus:
                raise RuntimeError(f"CPU affinity mismatch {actual} != {cpus}")
            try:
                process.wait(timeout=max(0.001, budget-(time.perf_counter()-start)))
            except subprocess.TimeoutExpired:
                _stop_tree(process.pid)
                process.wait(timeout=3)
                status = "TIMEOUT"
            else:
                status = "OK" if process.returncode == 0 else "PROCESS_ERROR"
                if time.perf_counter()-start > budget:
                    status = "TIMEOUT"
        except BaseException:
            _stop_tree(process.pid)
            process.wait(timeout=3)
            raise
    return {"status": status, "returncode": process.returncode,
            "wall_seconds": time.perf_counter()-start, "budget_seconds": budget,
            "effective_affinity": actual}


def scored_verdict(instance, verdict, execution):
    accepted = execution["status"] == "OK" and verdict["valid"]
    return {"accepted": accepted, "n": verdict["n"] if accepted else 0,
            "WA": verdict["WA"] if accepted else instance.length*instance.width,
            "utilization": verdict["utilization"] if accepted else 0.0}


def save_rows(folder, rows):
    tmp = folder/"results.json.tmp"
    tmp.write_text(json.dumps(rows, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(folder/"results.json")
    if rows:
        keys = [k for k in rows[0] if k not in ("command", "checker_errors")]
        with (folder/"results.csv").open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
            writer.writeheader(); writer.writerows(rows)


def make_plan(folder, budget):
    qualified = ensure_gate()
    previous = json.loads((SOURCE/"artifacts/paired_40s_v2/plan.json").read_text())
    inputs = folder/"inputs"
    inputs.mkdir()
    cases = []
    for c in previous["cases"]:
        dest = inputs/c["file"]
        dest.write_bytes((DATA/c["file"]).read_bytes())
        cases.append({"id": dest.stem, "path": str(dest), "kind": "real_development", "sha256": sha(dest), "optimal_n": None})
    for c in json.loads((ROOT/"corpus/reviewed_cases.json").read_text()):
        if c["review"]["optimal_n"] is not None:
            dest = inputs/(c["id"]+".json")
            dest.write_text(json.dumps(c["input"], allow_nan=False), encoding="utf8")
            cases.append({"id": c["id"], "path": str(dest), "kind": "analytic_optimum", "sha256": sha(dest),
                "optimal_n": c["review"]["optimal_n"], "proof": c["review"]["basis"]})
    schedule = []
    for c in cases:
        methods = list(METHODS)
        random.Random("20261210:"+c["id"]).shuffle(methods)
        for method in methods:
            schedule.append({"case_id": c["id"], "method": method, "seed": 42})
    # Equal seed-43 repeats across all methods on two predeclared development cases.
    for cid in ("set_000181", "set_000336"):
        methods = list(METHODS)
        random.Random("repeat:"+cid).shuffle(methods)
        schedule.extend({"case_id": cid, "method": method, "seed": 43} for method in methods)
    plan = {"budget_seconds": budget, "cases": cases, "methods": METHODS, "schedule": schedule,
        "cpu_affinity": psutil.Process().cpu_affinity()[:3], "sparrow_workers": 3,
        "qualification": qualified, "source_solver": str(SOURCE/"pipeline.py"),
        "solver_sha256": sha(SOURCE/"pipeline.py"), "checker_sha256": sha(ROOT/"checker.py"),
        "harness_sha256": sha(ROOT/"benchmark_fair.py"),
        "native_binary_sha256": sha(SOURCE/"external/packingsolver/packingsolver-windows-x64/packingsolver_irregular.exe"),
        "selection": "Six pre-existing development cases spanning kit-area quantiles, four independently proved toy cases; not unseen holdout",
        "timing": "External wall time includes interpreter startup, solver preprocessing/search/internal checks and writing output. Independent judging is separate.",
        "failure_scoring": "Timeout/nonzero exit/missing output/invalid placement => n=0, WA=sheet area; no late-output salvage",
        "sequential": True, "python": sys.version, "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in ["numpy", "shapely", "psutil", "pytest", "coverage"]}}
    (folder/"plan.json").write_text(json.dumps(plan, indent=2), encoding="utf8")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=float, default=40)
    parser.add_argument("--name", default="fair_40s")
    args = parser.parse_args()
    folder = ROOT/"artifacts"/args.name
    folder.mkdir(exist_ok=False)
    plan = make_plan(folder, args.budget)
    rows = []
    by_id = {c["id"]: c for c in plan["cases"]}
    executable = SOURCE/".venv/Scripts/python.exe"
    for task in plan["schedule"]:
        ensure_gate()
        if sha(SOURCE/"pipeline.py") != plan["solver_sha256"]:
            raise ValueError("Solver changed during benchmark")
        case = by_id[task["case_id"]]
        if sha(case["path"]) != case["sha256"]:
            raise ValueError("Benchmark input changed")
        case_dir = folder/task["case_id"]/f"{task['method']}_seed{task['seed']}"
        case_dir.mkdir(parents=True)
        output = case_dir/"output.json"
        command = [str(executable), str(SOURCE/"pipeline.py"), "solve", "--input", case["path"],
            "--output", str(output), "--backend", task["method"], "--budget", str(args.budget),
            "--seed", str(task["seed"]), "--workers", "3"]
        execution = run_process(command, args.budget, plan["cpu_affinity"], case_dir/"process.log")
        instance = parse_instance(load_json_text(Path(case["path"]).read_text()))
        judge_start = time.perf_counter()
        verdict = check_files(case["path"], output)
        judge_seconds = time.perf_counter()-judge_start
        if not output.exists() and execution["status"] == "OK":
            execution["status"] = "MISSING_OUTPUT"
        scored = scored_verdict(instance, verdict, execution)
        (case_dir/"judge.json").write_text(json.dumps(verdict, indent=2, allow_nan=False), encoding="utf8")
        row = dict(case_id=task["case_id"], kind=case["kind"], method=task["method"], seed=task["seed"],
            **scored, execution_status=execution["status"], output_valid=verdict["valid"],
            wall_seconds=execution["wall_seconds"], budget_seconds=args.budget, judge_seconds=judge_seconds,
            checker_errors=verdict["errors"], optimal_n=case["optimal_n"],
            input_sha256=case["sha256"], output_sha256=sha(output) if output.exists() else None,
            command=command)
        rows.append(row)
        save_rows(folder, rows)
        print(json.dumps({k: row[k] for k in ["case_id", "method", "seed", "accepted", "n", "execution_status", "wall_seconds"]}), flush=True)
    (folder/"COMPLETED.json").write_text(json.dumps({"runs": len(rows), "plan_sha256": sha(folder/"plan.json"), "results_sha256": sha(folder/"results.json")}, indent=2))


if __name__ == "__main__":
    main()
