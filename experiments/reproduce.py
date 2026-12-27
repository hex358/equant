"""Run every experiment and collect one self-contained result directory."""
import argparse
import csv
import datetime
import glob
import hashlib
import json
import os
import platform
import shutil
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import derive

HORIZONS = (30, 1440, 2880, 4320, 5760, 7200, 8640, 10080)
CATALOGUES = ("omm_2k", "omm_4k", "omm_8k", "omm_16k", "omm_32k",
              "omm_64k", "omm_128k", "omm_256k", "omm_512k", "omm_1024k")
BASELINE_HORIZON = 168
PROFILE_HORIZON = 30


def names(value):
    return tuple(item.strip() for item in value.split(",") if item.strip())


def output(command):
    result = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def find_tool(name, pattern):
    path = shutil.which(name)
    if path:
        return path
    matches = sorted(glob.glob(pattern), reverse=True) if pattern else []
    return matches[0] if matches else None


def create_run_dir(root):
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    stem = stamp
    path = os.path.join(os.path.abspath(root), stem)
    suffix = 1
    while os.path.exists(path):
        path = os.path.join(os.path.abspath(root), "%s-%02d" % (stem, suffix))
        suffix += 1
    for relative in ("logs", "raw", os.path.join("raw", "runs"),
                     os.path.join("raw", "profiler"), "summaries"):
        os.makedirs(os.path.join(path, relative))
    return path


def write_json(path, value):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    if not rows:
        return
    fields = sorted({field for row in rows for field in row})
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def catalogue_info(name):
    path = derive.catalogue(name)
    with open(path, "rb") as handle:
        header = handle.read(12)
    if len(header) != 12 or header[:8] != b"HACB0001":
        raise ValueError("invalid catalogue: %s" % path)
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"name": name, "path": os.path.relpath(path, REPO_ROOT),
            "object_count": struct.unpack("<i", header[8:12])[0],
            "bytes": os.path.getsize(path), "sha256": digest.hexdigest()}


def run_runner(arguments, run_dir, catalogue, stage, horizons):
    tag = "%s_%s" % (catalogue, stage)
    result_dir = os.path.join(run_dir, "raw", "runs", tag)
    log_dir = os.path.join(run_dir, "logs", tag)
    os.makedirs(result_dir)
    command = [sys.executable, os.path.join(HERE, "run_all.py"),
               "--catalogue", catalogue, "--horizons", ",".join(map(str, horizons)),
               "--stage", stage, "--repetitions", str(arguments.repetitions),
               "--radius", str(arguments.radius), "--route-km", str(arguments.route_km),
               "--step-seconds", str(arguments.step_seconds),
               "--baseline-exe", arguments.baseline_exe,
               "--results-dir", result_dir, "--raw-log-dir", log_dir]
    print("%s %s" % (catalogue, stage), flush=True)
    result = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True)
    with open(os.path.join(run_dir, "logs", tag + ".log"), "w", encoding="utf-8") as handle:
        handle.write(result.stdout)
        handle.write(result.stderr)
    rows = read_csv(os.path.join(result_dir, "summary.csv"))
    samples = read_csv(os.path.join(result_dir, "samples.csv"))
    for row in rows + samples:
        row["catalogue"] = catalogue
        row["stage"] = stage
    expected = {"speed": "pipeline_total_ms", "soundness": "false_negatives",
                "pruning": "prune_factor", "baseline": "baseline_reported_ms",
                "comparison": "speedup"}[stage]
    status = "ok" if result.returncode == 0 and rows and all(row.get(expected) not in (None, "")
                                                               for row in rows) \
        else "failed"
    return rows, samples, {"catalogue": catalogue, "stage": stage,
                           "horizons_min": list(horizons), "status": status,
                           "exit_code": result.returncode}


def merge(rows):
    combined = {}
    for row in rows:
        key = (row["catalogue"], row["horizon_min"])
        target = combined.setdefault(key, {"catalogue": key[0], "horizon_min": key[1]})
        target.update({field: value for field, value in row.items() if field != "stage"})
    ordered = sorted(combined, key=lambda item: (item[0], float(item[1])))
    return [combined[key] for key in ordered]


def profile(tool, kind, run_dir, catalogue, arguments):
    base = os.path.join(run_dir, "raw", "profiler",
                        "%s_%s_h%d" % (kind, catalogue, PROFILE_HORIZON))
    verifier = [derive.VERIFIER, derive.catalogue(catalogue), "none",
                str(PROFILE_HORIZON), str(arguments.radius), "-1", "1", "0"]
    command = ([tool, "--set", "full", "--export", base] + verifier if kind == "ncu"
               else [tool, "profile", "--trace=" + ("cuda" if os.name == "nt" else "cuda,osrt"),
                     "--force-overwrite", "true",
                     "--output", base] + verifier)
    print("%s %s" % (catalogue, kind), flush=True)
    result = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True)
    with open(os.path.join(run_dir, "logs", "%s_%s.log" % (kind, catalogue)),
              "w", encoding="utf-8") as handle:
        handle.write(result.stdout)
        handle.write(result.stderr)
    return {"tool": kind, "catalogue": catalogue,
            "status": "ok" if result.returncode == 0 else "failed",
            "exit_code": result.returncode,
            "output": os.path.relpath(base, run_dir)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default=os.path.join(HERE, "results"))
    parser.add_argument("--cache-dir", default=derive.CACHE_DIR)
    parser.add_argument("--catalogues", default=",".join(CATALOGUES))
    parser.add_argument("--repetitions", type=int, default=9)
    parser.add_argument("--radius", type=float, default=5.0)
    parser.add_argument("--route-km", type=float, default=90.0)
    parser.add_argument("--step-seconds", type=float, default=15.0)
    parser.add_argument("--baseline-exe", default=derive.BASELINE)
    parser.add_argument("--profile-catalogues", default="omm_16k,omm_128k")
    parser.add_argument("--skip-profilers", action="store_true")
    arguments = parser.parse_args()
    derive.CACHE_DIR = os.path.abspath(arguments.cache_dir)
    os.environ["EXPERIMENT_CACHE_DIR"] = derive.CACHE_DIR
    catalogues = names(arguments.catalogues)
    profile_catalogues = names(arguments.profile_catalogues)

    if os.name == "nt":
        program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        ncu = find_tool("ncu.bat", os.path.join(program_files, "NVIDIA Corporation",
                                                "Nsight Compute", "*", "ncu.bat"))
        nsys = find_tool("nsys.exe", os.path.join(program_files, "NVIDIA Corporation",
                                                   "Nsight Systems", "*",
                                                   "target-windows-x64", "nsys.exe"))
    else:
        ncu = find_tool("ncu", "/opt/nvidia/nsight-compute/*/ncu")
        nsys = find_tool("nsys", "/opt/nvidia/nsight-systems*/*/target-linux-x64/nsys")
    required = (derive.VERIFIER, derive.ORACLE, derive.MAKE_TRUTH,
                derive.CONVERTER, arguments.baseline_exe)
    missing = [path for path in required if not os.path.exists(path)]
    if missing:
        parser.error("missing: " + ", ".join(missing))
    if not arguments.skip_profilers:
        missing_profilers = [name for name, path in (("nsys", nsys), ("ncu", ncu))
                             if not path]
        if missing_profilers:
            parser.error("missing profiler tools: " + ", ".join(missing_profilers))

    run_dir = create_run_dir(arguments.results_root)
    plan = {"horizon_scaling": {"catalogues": catalogues, "horizons_min": HORIZONS},
            "catalogue_scaling": {"catalogues": catalogues, "horizon_min": 1440,
                                   "source": "horizon_scaling"},
            "baseline_comparison": {"catalogues": catalogues,
                                    "horizon_min": BASELINE_HORIZON},
            "profiling": {"catalogues": profile_catalogues,
                          "horizon_min": PROFILE_HORIZON, "ncu_set": "full"}}
    write_json(os.path.join(run_dir, "plan.json"), plan)
    manifest = {"status": "running", "host": platform.node(),
                "platform": platform.platform(), "python": platform.python_version(),
                "cache_dir": derive.CACHE_DIR,
                "gpu": output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                               "--format=csv,noheader"]),
                "catalogues": [catalogue_info(name) for name in catalogues],
                "tools": {"ncu": ncu, "nsys": nsys}}
    write_json(os.path.join(run_dir, "manifest.json"), manifest)

    horizon_rows, horizon_samples, baseline_rows, baseline_samples, runs = [], [], [], [], []
    for catalogue in catalogues:
        for stage in ("speed", "soundness", "pruning"):
            rows, samples, status = run_runner(arguments, run_dir, catalogue, stage, HORIZONS)
            horizon_rows.extend(rows)
            horizon_samples.extend(samples)
            runs.append(status)
        rows, samples, status = run_runner(
            arguments, run_dir, catalogue, "comparison", (BASELINE_HORIZON,))
        baseline_rows.extend(rows)
        baseline_samples.extend(samples)
        runs.append(status)

    horizon_summary = merge(horizon_rows)
    catalogue_rows = [row for row in horizon_summary if row["horizon_min"] == "1440"]
    write_csv(os.path.join(run_dir, "raw", "horizon_scaling.csv"), horizon_rows)
    write_csv(os.path.join(run_dir, "raw", "horizon_scaling_samples.csv"), horizon_samples)
    write_csv(os.path.join(run_dir, "raw", "catalogue_scaling.csv"), catalogue_rows)
    write_csv(os.path.join(run_dir, "raw", "baseline_scaling.csv"), baseline_rows)
    write_csv(os.path.join(run_dir, "raw", "baseline_scaling_samples.csv"), baseline_samples)
    write_csv(os.path.join(run_dir, "summaries", "horizon_scaling.csv"), horizon_summary)
    write_csv(os.path.join(run_dir, "summaries", "catalogue_scaling.csv"), catalogue_rows)
    write_csv(os.path.join(run_dir, "summaries", "baseline_scaling.csv"), merge(baseline_rows))

    profiles = []
    if not arguments.skip_profilers:
        for kind, tool in (("nsys", nsys), ("ncu", ncu)):
            for catalogue in profile_catalogues:
                profiles.append(profile(tool, kind, run_dir, catalogue, arguments))
    manifest["runs"] = runs
    manifest["profiles"] = profiles
    manifest["status"] = "complete" if all(
        item["status"] == "ok" for item in runs + profiles) else "failed"
    write_json(os.path.join(run_dir, "manifest.json"), manifest)
    print(run_dir)
    return 0 if manifest["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
