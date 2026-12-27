"""Runs performance measurement, ground-truth validation, pruning analysis, and baseline comparison.

Stages, each independently selectable with --stage:

  speed       warmed benchmark of K0 through K3, per stage and end to end
  soundness   loads cached truth shards, generates missing intervals, and counts
              missed conjunctions
  pruning     counts how much of pair space survives to the end, untimed
  baseline    converts the catalogue to the baseline's element format and runs it
  comparison  runs speed and baseline on the same objects and compares runtime

Outputs, under experiments/results by default or --results-dir:

  manifest.json    host, GPU, driver, and experiment parameters
  samples.csv      one row per timed repetition, nothing averaged away
  summary.csv      one row per horizon, median and dispersion

Derived inputs -- the packed catalogue, stable-NORAD ground truth, and the baseline's
element CSV -- all come from derive.py, which validates each cached truth header before reuse.

Usage:
  python experiments/run_all.py --horizons 30,120 --repetitions 9
  python experiments/run_all.py --stage speed --horizons 1440
"""
import argparse
import csv
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import derive

REPO_ROOT = derive.REPO_ROOT
RESULTS_DIR = os.path.join(REPO_ROOT, "experiments", "results")
RAW_LOG_DIR = None
PROCESS_COUNTER = 0

VERIFIER = derive.VERIFIER
BUILD_HINT = {VERIFIER: derive.BUILD_COMMAND}


class StageSkipped(Exception):
    """A stage cannot run with the available inputs or executables."""


def run_process(command, env_overrides=None, timeout=7200):
    global PROCESS_COUNTER
    environment = os.environ.copy()
    environment.update(env_overrides or {})
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=REPO_ROOT, env=environment,
                               capture_output=True, text=True, timeout=timeout)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    output = completed.stdout + completed.stderr
    if RAW_LOG_DIR:
        os.makedirs(RAW_LOG_DIR, exist_ok=True)
        PROCESS_COUNTER += 1
        path = os.path.join(RAW_LOG_DIR, "%04d.log" % PROCESS_COUNTER)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("command: %s\nreturncode: %d\nelapsed_ms: %.3f\n\n"
                         % (subprocess.list2cmdline(command), completed.returncode, elapsed_ms))
            handle.write(output)
    if completed.returncode:
        raise StageSkipped("command failed (%d): %s" %
                           (completed.returncode, subprocess.list2cmdline(command)))
    return output, elapsed_ms


def find(text, pattern, cast=float):
    match = re.search(pattern, text)
    return cast(match.group(1)) if match else None


def require_binaries(*paths):
    missing = [path for path in paths if not os.path.exists(path)]
    if missing:
        hints = sorted({BUILD_HINT.get(path, "build.bat") for path in missing})
        names = ", ".join(os.path.basename(path) for path in missing)
        raise StageSkipped("missing %s; build with: %s" % (names, "  /  ".join(hints)))


def median_and_mad(values):
    """Return the median and median absolute deviation."""
    values = [value for value in values if value is not None]
    if not values:
        return None, None
    median = statistics.median(values)
    return median, statistics.median([abs(value - median) for value in values])


def query_gpu():
    try:
        text, _ = run_process(["nvidia-smi",
                               "--query-gpu=name,driver_version,memory.total",
                               "--format=csv,noheader"], timeout=60)
        name, driver, memory = [field.strip() for field in text.strip().splitlines()[0].split(",")]
        return {"gpu": name, "driver": driver, "gpu_memory": memory}
    except Exception:
        return {"gpu": None, "driver": None, "gpu_memory": None}


def write_manifest(arguments):
    manifest = {
        "host": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "catalogue": arguments.catalogue,
        "radius_km": arguments.radius,
        "route_km": arguments.route_km,
        "truth_step_seconds": arguments.step_seconds,
        "repetitions": arguments.repetitions,
    }
    manifest.update(query_gpu())
    path = os.path.join(RESULTS_DIR, "manifest.json")
    with open(path, "w") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest


def stage_speed(arguments, horizon, sample_rows):
    """Measure warmed runs after discarding one process-level warmup."""
    require_binaries(VERIFIER)
    measured = []
    for repetition in range(arguments.repetitions + 1):
        text, wall_ms = run_process(
            [VERIFIER, derive.catalogue(arguments.catalogue), "none", str(horizon), str(arguments.radius), "-1", "0", "1"],
            {"DELTA_ROUTE_KM": str(arguments.route_km)} if arguments.route_km else None)
        if repetition == 0:
            continue
        sample = {
            "catalogue": arguments.catalogue,
            "horizon_min": horizon,
            "repetition": repetition,
            "k0_ms": find(text, r"K0 Descriptor:\s+([\d.]+)"),
            "k1_ms": find(text, r"K1 Prune\s*:\s+([\d.]+)"),
            "k2_ms": find(text, r"K2 Emit\s*:\s+([\d.]+)"),
            "k3_ms": find(text, r"K3 Confirm\s*:\s+([\d.]+)"),
            "total_ms": find(text, r"Total Wall\s*:\s+([\d.]+)"),
            "process_wall_ms": round(wall_ms, 2),
            "near_earth": find(text, r"\((\d+) near-earth", int),
            "routed": find(text, r"(\d+) routed", int),
        }
        if sample["total_ms"] is None:
            raise StageSkipped("verifier produced no timing; check the catalogue path")
        measured.append(sample)
        sample_rows.append(sample)

    summary = {}
    for key in ("k0_ms", "k1_ms", "k2_ms", "k3_ms", "total_ms"):
        median, mad = median_and_mad([sample[key] for sample in measured])
        summary["pipeline_" + key] = round(median, 3) if median is not None else None
        if key == "total_ms":
            summary["pipeline_total_mad_ms"] = round(mad, 3) if mad is not None else None
    summary["near_earth"] = measured[0]["near_earth"]
    summary["routed"] = measured[0]["routed"]
    summary["repetitions"] = len(measured)
    return summary


def stage_soundness(arguments, horizon):
    """Compare the pipeline with ground truth for the same configuration."""
    require_binaries(VERIFIER)
    try:
        truth_paths = derive.truth(horizon, arguments.radius, arguments.route_km,
                                   arguments.step_seconds, arguments.catalogue)
    except derive.DeriveError as reason:
        raise StageSkipped(str(reason))

    routing = {"DELTA_ROUTE_KM": str(arguments.route_km)} if arguments.route_km else {}
    command = [VERIFIER, derive.catalogue(arguments.catalogue), truth_paths[0],
               str(horizon), str(arguments.radius), "-1", "0", "0"]
    command.extend(truth_paths[1:])
    text, _ = run_process(command, routing)
    return {
        "truth_pairs": find(text, r"Truth Pairs\s*:\s*(\d+)", int),
        "near_earth_at_truth": find(text, r"\((\d+) near-earth", int),
        "false_negatives": find(text, r"False Negatives \(FN\)\s*:\s*(\d+)", int),
        "pairs_screened": find(text, r"Total Pairs Screened\s*:\s*(\d+)", int),
    }


def stage_pruning(arguments, horizon):
    """Measure the fraction of catalogue pairs retained by the pipeline."""
    require_binaries(VERIFIER)
    routing = {"DELTA_ROUTE_KM": str(arguments.route_km)} if arguments.route_km else {}
    text, _ = run_process(
        [VERIFIER, derive.catalogue(arguments.catalogue), "none", str(horizon), str(arguments.radius), "-1", "0", "0"],
        dict(routing, VERIFY_UNIQUE_COUNTS="1"))

    pairs_screened = find(text, r"Total Pairs Screened\s*:\s*(\d+)", int)
    catalogue_objects = find(text, r"Catalog\s*:\s*(\d+) objects", int)
    near_earth = find(text, r"\((\d+) near-earth", int)
    routed = find(text, r"(\d+) routed", int) or 0
    confirmed_pairs = find(text, r"K3 Distinct Pairs\s*:\s*(\d+)", int)
    persistent_pairs = find(text, r"Persist Distinct\s*:\s*(\d+)", int)
    final_near_earth_pairs = find(text, r"Final Distinct\s*:\s*(\d+)", int)
    if (pairs_screened is None or catalogue_objects is None or near_earth is None
            or confirmed_pairs is None or persistent_pairs is None
            or final_near_earth_pairs is None):
        raise StageSkipped("verifier produced no pair counts")

    catalogue_pairs = catalogue_objects * (catalogue_objects - 1) // 2
    routed_pairs = catalogue_pairs - pairs_screened
    final_pairs = final_near_earth_pairs + routed_pairs
    return {
        "catalogue_pairs": catalogue_pairs,
        "pairs_screened": pairs_screened,
        "confirmed_pairs": confirmed_pairs,
        "persistent_pairs": persistent_pairs,
        "final_near_earth_pairs": final_near_earth_pairs,
        "routed_pairs": routed_pairs,
        "final_pairs": final_pairs,
        "prune_factor": round(catalogue_pairs / final_pairs, 1) if final_pairs else None,
    }


def stage_baseline(arguments, horizon):
    """Runs the baseline on the same objects and horizon and records its runtime.

    The baseline and validation pipeline use different propagation models. This stage therefore
    compares runtime only.
    """
    if not arguments.baseline_exe:
        raise StageSkipped("no --baseline-exe given")
    if not os.path.exists(arguments.baseline_exe):
        raise StageSkipped("baseline executable not found at %s" % arguments.baseline_exe)

    try:
        csv_path = derive.baseline_input(horizon, arguments.catalogue)
    except derive.DeriveError as reason:
        raise StageSkipped(str(reason))
    out_path = os.path.join(RESULTS_DIR, "baseline_%s_h%d.csv" %
                            (arguments.catalogue, horizon))

    horizon_seconds = int(round(horizon * 60))
    if horizon_seconds > 10080:
        raise StageSkipped("horizon %d min exceeds the baseline's 10080 s ceiling"
                           % horizon)

    text, wall_ms = run_process([arguments.baseline_exe, "-i", csv_path, "-o", out_path,
                                 "-t", str(int(arguments.radius)), "-s", str(horizon_seconds)])
    reported_ms = find(text, r"Total time \(ms\) = (\d+)", int)
    if reported_ms is None:
        raise StageSkipped("baseline produced no timing; it may have run out of memory")
    return {
        "baseline_reported_ms": reported_ms,
        "baseline_process_wall_ms": round(wall_ms, 2),
        "baseline_emitted": find(text, r"Result size = (\d+)", int),
        "baseline_seconds_per_sample": find(text, r"Seconds per Sample = (\d+)", int),
    }


STAGES = (("speed", stage_speed), ("soundness", stage_soundness),
          ("pruning", stage_pruning), ("baseline", stage_baseline))


def main():
    global RESULTS_DIR, RAW_LOG_DIR, PROCESS_COUNTER
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalogue", default="active_omm",
                        help="stem of a catalogue in data/, resolved by derive.py")
    parser.add_argument("--horizons", default="30", help="comma separated, minutes")
    parser.add_argument("--radius", type=float, default=5.0)
    parser.add_argument("--step-seconds", type=float, default=15.0,
                        help="truth sampling interval")
    parser.add_argument("--route-km", type=float, default=90.0,
                        help="residual routing threshold in km, passed as DELTA_ROUTE_KM; "
                             "0 leaves the built-in 25 km in place")
    parser.add_argument("--repetitions", type=int, default=9)
    parser.add_argument("--baseline-exe",
                        default=derive.BASELINE,
                        help="path to the baseline executable")
    parser.add_argument("--stage",
                        choices=["all", "speed", "soundness", "pruning", "baseline",
                                 "comparison"],
                        default="all")
    parser.add_argument("--results-dir", default=RESULTS_DIR,
                        help="directory for manifest.json, samples.csv, and summary.csv")
    parser.add_argument("--raw-log-dir",
                        help="directory for complete child-process stdout/stderr logs")
    arguments = parser.parse_args()

    RESULTS_DIR = os.path.abspath(arguments.results_dir)
    RAW_LOG_DIR = (os.path.abspath(arguments.raw_log_dir)
                   if arguments.raw_log_dir else None)
    PROCESS_COUNTER = 0
    os.makedirs(RESULTS_DIR, exist_ok=True)
    manifest = write_manifest(arguments)
    summary_rows, sample_rows = [], []
    exit_code = 0

    horizons = [int(value) for value in arguments.horizons.split(",")]
    if arguments.stage in ("all", "soundness"):
        try:
            derive.truth_many(horizons, arguments.radius, arguments.route_km,
                              arguments.step_seconds, arguments.catalogue)
        except derive.DeriveError as reason:
            print("cannot derive truth: %s" % reason)
            return 1

    for horizon in horizons:
        print("horizon %d min, radius %.1f km" % (horizon, arguments.radius))
        row = {"catalogue": arguments.catalogue, "horizon_min": horizon,
               "radius_km": arguments.radius}

        selected_stages = (("speed", "baseline") if arguments.stage == "comparison"
                           else tuple(name for name, _ in STAGES
                                      if arguments.stage in ("all", name)))
        for name, function in STAGES:
            if name not in selected_stages:
                continue
            try:
                if name == "speed":
                    result = function(arguments, horizon, sample_rows)
                else:
                    result = function(arguments, horizon)
            except StageSkipped as reason:
                print("  %-10s skipped: %s" % (name, reason))
                continue
            row.update(result)

            if name == "speed":
                print("  speed      %.2f ms +/- %.2f  (K0 %.2f  K1 %.2f  K2 %.2f  K3 %.2f)"
                      "  n=%d" %
                      (result["pipeline_total_ms"], result["pipeline_total_mad_ms"],
                       result["pipeline_k0_ms"], result["pipeline_k1_ms"],
                       result["pipeline_k2_ms"], result["pipeline_k3_ms"],
                       result["repetitions"]))
            elif name == "soundness":
                sound = result["false_negatives"] == 0
                if not sound:
                    exit_code = 1
                print("  soundness  %d Truth Pairs, %d false negatives  status=%s"
                      % (result["truth_pairs"], result["false_negatives"],
                         "ok" if sound else "missed conjunctions"))
            elif name == "pruning":
                print("  pruning    %s of %s catalogue pairs survive "
                      "(%s screened union, %s routed; K3 %s, persistent %s)  %sx"
                      % ("{:,}".format(result["final_pairs"]),
                         "{:,}".format(result["catalogue_pairs"]),
                         "{:,}".format(result["final_near_earth_pairs"]),
                         "{:,}".format(result["routed_pairs"]),
                         "{:,}".format(result["confirmed_pairs"]),
                         "{:,}".format(result["persistent_pairs"]),
                         "{:,}".format(result["prune_factor"] or 0)))
            else:
                print("  baseline   %d ms reported, %d emitted, %d s sampling"
                      % (result["baseline_reported_ms"], result["baseline_emitted"],
                         result["baseline_seconds_per_sample"]))
                if row.get("pipeline_total_ms"):
                    row["speedup"] = round(result["baseline_reported_ms"]
                                           / row["pipeline_total_ms"], 2)
                    print("  speedup over baseline  %.1fx" % row["speedup"])
        summary_rows.append(row)
        print()

    for rows, filename in ((sample_rows, "samples.csv"), (summary_rows, "summary.csv")):
        if not rows:
            continue
        path = os.path.join(RESULTS_DIR, filename)
        fields = sorted({key for row in rows for key in row})
        with open(path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        try:
            displayed_path = os.path.relpath(path, REPO_ROOT)
        except ValueError:
            displayed_path = path
        print("%-12s -> %s" % (filename, displayed_path))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
