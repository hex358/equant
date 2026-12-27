"""Build and cache the binary inputs used by the reproducibility scripts.

  catalogue  packed OMM records
  truth      stable-NORAD conjunction records
  baseline   Keplerian elements for the comparison implementation

Usage:
  python experiments/derive.py truth     --horizon 30
  python experiments/derive.py truth     --horizons 30,1440,2880
  python experiments/derive.py migrate-truth --catalogue omm_256k
  python experiments/derive.py baseline  --horizon 30
  python experiments/derive.py catalogue --catalogue active_omm
  python experiments/derive.py list
  python experiments/derive.py clean
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
DATA_DIR = os.path.join(REPO_ROOT, "data")
CACHE_DIR = os.path.abspath(
    os.environ.get("EXPERIMENT_CACHE_DIR", os.path.join(HERE, "cache")))
BIN_DIR = os.path.join(REPO_ROOT, "bin")
EXE = ".exe" if os.name == "nt" else ""
VERIFIER = os.path.join(BIN_DIR, "verify_lts" + EXE)
MAKE_TRUTH = os.path.join(BIN_DIR, "make_truth" + EXE)
CATALOGUE_PACK = os.path.join(BIN_DIR, "omm_to_bin" + EXE)
CONVERTER = os.path.join(BIN_DIR, "omm_to_kepler_csv" + EXE)
BASELINE = os.path.join(BIN_DIR, "conjunction_detection_cli" + EXE)
ORACLE = os.path.join(BIN_DIR, "oracle.dll" if os.name == "nt" else "oracle.so")

BUILD_COMMAND = "build.bat" if os.name == "nt" else "./build-linux.sh"

BUILD_HINT = {
    VERIFIER: BUILD_COMMAND,
    MAKE_TRUTH: BUILD_COMMAND,
    CATALOGUE_PACK: BUILD_COMMAND,
    CONVERTER: BUILD_COMMAND,
    ORACLE: BUILD_COMMAND,
}


class DeriveError(Exception):
    """Raised when an input cannot be produced."""


def require(*paths):
    missing = [path for path in paths if not os.path.exists(path)]
    if missing:
        hints = sorted({BUILD_HINT.get(path, "see bin/") for path in missing})
        raise DeriveError("missing %s; build with: %s"
                          % (", ".join(os.path.basename(path) for path in missing),
                             "  /  ".join(hints)))


def run(command, env_overrides=None, timeout=7200):
    environment = os.environ.copy()
    environment.update(env_overrides or {})
    completed = subprocess.run(command, cwd=REPO_ROOT, env=environment,
                               capture_output=True, text=True, timeout=timeout)
    return completed.stdout + completed.stderr


def run_streamed(command, env_overrides=None):
    environment = os.environ.copy()
    environment.update(env_overrides or {})
    process = subprocess.Popen(command, cwd=REPO_ROOT, env=environment,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1)
    output = []
    for line in process.stdout:
        output.append(line)
        print(line, end="", flush=True)
    return_code = process.wait()
    return return_code, "".join(output)


def cache_path(kind, filename):
    directory = os.path.join(CACHE_DIR, kind)
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, filename)


def _number(value):
    return ("%g" % float(value)).replace(".", "p").replace("-", "m")


def key(catalogue, horizon, radius=None, route_km=None, step_seconds=None):
    parts = [catalogue, "h" + _number(horizon)]
    if radius is not None:
        parts.append("r" + _number(radius))
    if route_km is not None:
        parts.append("d" + _number(route_km))
    if step_seconds is not None:
        parts.append("s" + _number(step_seconds))
    return "_".join(parts)


def catalogue(name="active_omm", rebuild=False):
    """Return the packed catalogue consumed by K0 and the truth generator."""
    packed = os.path.join(DATA_DIR, name + ".bin")
    source = os.path.join(DATA_DIR, name + ".json")
    if os.path.exists(packed) and not rebuild:
        return packed
    if not os.path.exists(source):
        raise DeriveError("no %s.bin and no %s.json in data/" % (name, name))
    require(CATALOGUE_PACK)
    text = run([CATALOGUE_PACK, source])
    if not os.path.exists(packed):
        raise DeriveError("converting %s.json failed:\n%s" % (name, text.strip()[-400:]))
    return packed


def _catalogue_object_count(path):
    try:
        with open(path, "rb") as stream:
            header = stream.read(16)
        if len(header) != 16 or header[:8] != b"HACB0001":
            return None
        object_count, version = struct.unpack("<iI", header[8:16])
        header_bytes = 16 if version == 1 else 32 if version == 2 else 0
        if object_count <= 0 or not header_bytes:
            return None
        if os.path.getsize(path) != header_bytes + object_count * 104:
            return None
        return object_count
    except (OSError, struct.error):
        return None


def _truth_header_matches(path, horizon, radius, step_seconds, object_count=None):
    """Validate the self-describing truth header before reusing a cached file."""
    try:
        with open(path, "rb") as stream:
            header = stream.read(72)
            if len(header) != 72:
                return False
            magic, version, record_type, signature, header_object_count, pair_count, header_horizon, \
                header_step, header_radius, reserved, epoch = struct.unpack("<8sIIQQQddffd", header)
            if magic != b"EQTRUTH1" or version != 1 or record_type != 1:
                return False
            file_size = os.path.getsize(path)
            if header_object_count == 0 or file_size != 72 + pair_count * 8:
                return False
            return ((object_count is None or header_object_count == object_count)
                    and abs(header_horizon - float(horizon)) <= 1e-9
                    and abs(header_step - float(step_seconds)) <= 1e-9
                    and abs(header_radius - float(radius)) <= 1e-6)
    except (OSError, struct.error):
        return False


def _truth_header(path):
    try:
        with open(path, "rb") as stream:
            values = struct.unpack("<8sIIQQQddffd", stream.read(72))
        if values[0] != b"EQTRUTH1" or values[1] != 1 or values[2] != 1:
            return None
        if os.path.getsize(path) != 72 + values[5] * 8:
            return None
        return {"catalogue_signature": values[3], "object_count": values[4],
                "pair_count": values[5], "horizon_min": values[6],
                "step_seconds": values[7], "radius_km": values[8],
                "epoch_julian_date": values[10]}
    except (OSError, struct.error):
        return None


def _catalogue_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _truth_set_directory(catalogue_name, catalogue_path, radius, step_seconds):
    digest = _catalogue_digest(catalogue_path)
    return os.path.join(CACHE_DIR, "truth", catalogue_name, digest[:16],
                        "r%s_s%s" % (_number(radius), _number(step_seconds)))


def _scan_truth_shards(directory, radius, step_seconds, object_count):
    shards = []
    for path in glob.glob(os.path.join(directory, "h*-*.truthdelta")):
        match = re.fullmatch(r"h([0-9]+(?:p[0-9]+)?)-([0-9]+(?:p[0-9]+)?)\.truthdelta",
                             os.path.basename(path))
        if not match:
            continue
        start = float(match.group(1).replace("p", "."))
        end = float(match.group(2).replace("p", "."))
        header = _truth_header(path)
        if (not header or start < 0.0 or end <= start
                or abs(header["horizon_min"] - end) > 1e-9
                or header["object_count"] != object_count
                or abs(header["step_seconds"] - step_seconds) > 1e-9
                or abs(header["radius_km"] - radius) > 1e-6):
            raise DeriveError("invalid truth shard: %s" % path)
        shards.append({"start_horizon_min": start, "end_horizon_min": end,
                       "path": path, "header": header})
    shards.sort(key=lambda shard: shard["start_horizon_min"])
    expected_start = 0.0
    signature = None
    for shard in shards:
        if abs(shard["start_horizon_min"] - expected_start) > 1e-9:
            raise DeriveError("truth shards are not contiguous in %s" % directory)
        if signature is None:
            signature = shard["header"]["catalogue_signature"]
        elif shard["header"]["catalogue_signature"] != signature:
            raise DeriveError("truth shards use different catalogues in %s" % directory)
        expected_start = shard["end_horizon_min"]
    return shards


def _legacy_truth_files(catalogue_name, radius, step_seconds, object_count):
    pattern = os.path.join(CACHE_DIR, "truth", "%s_h*_r%s_s%s.truthbin" %
                           (catalogue_name, _number(radius), _number(step_seconds)))
    files = []
    for path in glob.glob(pattern):
        header = _truth_header(path)
        if (header and header["object_count"] == object_count
                and abs(header["step_seconds"] - step_seconds) <= 1e-9
                and abs(header["radius_km"] - radius) <= 1e-6):
            files.append((header["horizon_min"], path))
    return sorted(files)


def _write_truth_manifest(directory, catalogue_name, catalogue_digest, radius,
                          step_seconds, shards):
    entries = []
    for shard in shards:
        digest = hashlib.sha256()
        with open(shard["path"], "rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(block)
        entries.append({"start_horizon_min": shard["start_horizon_min"],
                        "end_horizon_min": shard["end_horizon_min"],
                        "file": os.path.basename(shard["path"]),
                        "pair_count": shard["header"]["pair_count"],
                        "bytes": os.path.getsize(shard["path"]),
                        "sha256": digest.hexdigest()})
    first_header = shards[0]["header"] if shards else {}
    manifest = {"format": "truth-shards-v1", "catalogue": catalogue_name,
                "catalogue_sha256": catalogue_digest,
                "catalogue_signature": ("%016x" % first_header["catalogue_signature"]
                                        if first_header else None),
                "object_count": first_header.get("object_count"),
                "radius_km": radius, "step_seconds": step_seconds,
                "epoch_julian_date": first_header.get("epoch_julian_date"),
                "shards": entries}
    path = os.path.join(directory, "manifest.json")
    partial = path + ".partial"
    with open(partial, "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(partial, path)


def truth_many(horizons, radius, route_km, step_seconds=15.0,
               catalogue_name="active_omm", rebuild=False):
    """Return truth shards, generating missing horizon intervals in one pass."""
    del route_km
    require(MAKE_TRUTH, ORACLE)
    catalogue_path = catalogue(catalogue_name)
    object_count = _catalogue_object_count(catalogue_path)
    if object_count is None:
        raise DeriveError("invalid packed catalogue: %s" % catalogue_path)
    requested = sorted(set(float(horizon) for horizon in horizons))
    if not requested or requested[0] <= 0.0:
        raise DeriveError("truth horizons must be positive")
    catalogue_digest = _catalogue_digest(catalogue_path)
    directory = _truth_set_directory(
        catalogue_name, catalogue_path, radius, step_seconds)
    os.makedirs(directory, exist_ok=True)
    changed = False
    if rebuild:
        for path in glob.glob(os.path.join(directory, "*.truthdelta")):
            os.remove(path)
        manifest_path = os.path.join(directory, "manifest.json")
        if os.path.exists(manifest_path):
            os.remove(manifest_path)
        changed = True
    shards = _scan_truth_shards(directory, radius, step_seconds, object_count)
    legacy = {} if rebuild else dict(_legacy_truth_files(
        catalogue_name, radius, step_seconds, object_count))
    covered = {shard["end_horizon_min"] for shard in shards}
    missing = [horizon for horizon in requested
               if horizon not in covered and horizon not in legacy]
    if missing and not shards:
        prefixes = [(horizon, path) for horizon, path in legacy.items()
                    if horizon < missing[0]]
        if prefixes:
            horizon, source = prefixes[-1]
            destination = os.path.join(
                directory, "h0-%s.truthdelta" % _number(horizon))
            shutil.copyfile(source, destination)
            shards = _scan_truth_shards(directory, radius, step_seconds, object_count)
            covered.add(horizon)
            changed = True
    if missing:
        start = shards[-1]["end_horizon_min"] if shards else 0.0
        if any(horizon <= start for horizon in missing):
            raise DeriveError("cannot insert a horizon inside an existing truth shard chain")
        command = [MAKE_TRUTH, catalogue_path, str(step_seconds), str(radius),
                   str(len(missing))]
        generated = []
        for horizon in missing:
            path = os.path.join(directory, "h%s-%s.truthdelta" %
                                (_number(start), _number(horizon)))
            generated.append((horizon, path))
            command.extend((str(horizon), path))
            start = horizon
        return_code, text = run_streamed(
            command, {"TRUTH_DISABLE_PREFIX": "1"} if rebuild else None)
        invalid = [(horizon, path) for horizon, path in generated
                   if not _truth_header_matches(
                       path, horizon, radius, step_seconds, object_count)]
        if return_code != 0 or invalid:
            raise DeriveError("truth generation failed:\n%s" % text.strip()[-800:])
        shards = _scan_truth_shards(directory, radius, step_seconds, object_count)
        changed = True
    if shards and (changed or not os.path.exists(os.path.join(directory, "manifest.json"))):
        _write_truth_manifest(directory, catalogue_name, catalogue_digest,
                              radius, step_seconds, shards)
    result = {}
    for horizon in requested:
        selected = [shard["path"] for shard in shards
                    if shard["end_horizon_min"] <= horizon]
        if selected and abs(shards[len(selected) - 1]["end_horizon_min"] - horizon) <= 1e-9:
            result[horizon] = selected
        elif horizon in legacy:
            result[horizon] = [legacy[horizon]]
        else:
            raise DeriveError("truth horizon %.1f is not available" % horizon)
    return result


def truth(horizon, radius, route_km, step_seconds=15.0,
          catalogue_name="active_omm", rebuild=False):
    """Return the truth shards for one horizon."""
    return truth_many((horizon,), radius, route_km, step_seconds,
                      catalogue_name, rebuild)[float(horizon)]


def migrate_truth(catalogue_name="active_omm", radius=5.0, step_seconds=15.0,
                  rebuild=False):
    """Convert sorted cumulative truth files into disjoint horizon shards."""
    require(MAKE_TRUTH)
    catalogue_path = catalogue(catalogue_name)
    object_count = _catalogue_object_count(catalogue_path)
    if object_count is None:
        raise DeriveError("invalid packed catalogue: %s" % catalogue_path)
    cumulative = _legacy_truth_files(catalogue_name, radius, step_seconds, object_count)
    if not cumulative:
        raise DeriveError("no cumulative truth files found for %s" % catalogue_name)
    catalogue_digest = _catalogue_digest(catalogue_path)
    directory = _truth_set_directory(
        catalogue_name, catalogue_path, radius, step_seconds)
    os.makedirs(directory, exist_ok=True)
    existing = _scan_truth_shards(directory, radius, step_seconds, object_count)
    if existing and not rebuild:
        raise DeriveError("truth shards already exist in %s" % directory)
    if rebuild:
        for path in glob.glob(os.path.join(directory, "*.truthdelta")):
            os.remove(path)

    previous_horizon, previous_path = cumulative[0]
    first_path = os.path.join(directory, "h0-%s.truthdelta" % _number(previous_horizon))
    shutil.copyfile(previous_path, first_path)
    for horizon, current_path in cumulative[1:]:
        output_path = os.path.join(directory, "h%s-%s.truthdelta" %
                                   (_number(previous_horizon), _number(horizon)))
        completed = subprocess.run(
            [MAKE_TRUTH, "--difference", current_path, previous_path, output_path],
            cwd=REPO_ROOT)
        if completed.returncode != 0 or not _truth_header_matches(
                output_path, horizon, radius, step_seconds, object_count):
            raise DeriveError("cannot migrate truth horizon %.1f" % horizon)
        previous_horizon, previous_path = horizon, current_path
    shards = _scan_truth_shards(directory, radius, step_seconds, object_count)
    _write_truth_manifest(directory, catalogue_name, catalogue_digest,
                          radius, step_seconds, shards)
    return directory


def baseline_input(horizon, catalogue_name="active_omm", rebuild=False):
    """Return the Keplerian element file used by the baseline implementation."""
    require(CONVERTER)
    path = cache_path("baseline", key(catalogue_name, horizon) + ".csv")
    if os.path.exists(path) and not rebuild:
        return path
    text = run([CONVERTER, catalogue(catalogue_name), path, str(horizon)])
    if not os.path.exists(path):
        raise DeriveError("conversion failed:\n%s" % text.strip()[-400:])
    return path


def _list_cache():
    if not os.path.isdir(CACHE_DIR):
        print("cache is empty")
        return
    total = 0
    for directory, _, filenames in os.walk(CACHE_DIR):
        for filename in sorted(filenames):
            path = os.path.join(directory, filename)
            size = os.path.getsize(path)
            total += size
            print("  %-58s %8.1f MB" % (os.path.relpath(path, CACHE_DIR), size / 1048576.0))
    print("  %-58s %8.1f MB" % ("total", total / 1048576.0))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["catalogue", "truth", "migrate-truth",
                                         "baseline", "list", "clean"])
    parser.add_argument("--catalogue", default="active_omm", help="stem of a file in data/")
    parser.add_argument("--horizon", type=float, default=30.0, help="minutes")
    parser.add_argument("--horizons", help="comma-separated minutes")
    parser.add_argument("--radius", type=float, default=5.0, help="screening radius, km")
    parser.add_argument("--route-km", type=float, default=90.0, help="routing threshold, km")
    parser.add_argument("--step", type=float, default=15.0, help="truth sampling interval, s")
    parser.add_argument("--rebuild", action="store_true", help="ignore cached files")
    arguments = parser.parse_args()
    try:
        if arguments.what == "list":
            _list_cache()
        elif arguments.what == "clean":
            import shutil
            if os.path.isdir(CACHE_DIR):
                shutil.rmtree(CACHE_DIR)
            print("cache removed")
        elif arguments.what == "catalogue":
            print(catalogue(arguments.catalogue, arguments.rebuild))
        elif arguments.what == "truth":
            horizons = ([float(value) for value in arguments.horizons.split(",")]
                        if arguments.horizons else [arguments.horizon])
            derived = truth_many(horizons, arguments.radius, arguments.route_km,
                                 arguments.step, arguments.catalogue, arguments.rebuild)
            for horizon in sorted(derived):
                print("h%s:" % _number(horizon))
                for path in derived[horizon]:
                    print("  " + path)
        elif arguments.what == "migrate-truth":
            print(migrate_truth(arguments.catalogue, arguments.radius,
                                arguments.step, arguments.rebuild))
        elif arguments.what == "baseline":
            print(baseline_input(arguments.horizon, arguments.catalogue, arguments.rebuild))
    except DeriveError as reason:
        print("cannot derive: %s" % reason)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
