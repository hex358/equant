"""Create a Linux runtime bundle with selected catalogues and cached truth."""
import argparse
import io
import json
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HORIZONS = (30, 1440, 2880, 4320, 5760, 7200, 8640, 10080)
CATALOGUES = ("2k", "4k", "8k", "16k", "32k", "64k", "128k", "256k", "512k", "1024k")


def selected_catalogues(value):
    catalogues = tuple(item.strip() for item in value.split(",") if item.strip())
    invalid = tuple(item for item in catalogues if item not in CATALOGUES)
    if invalid:
        raise ValueError("unknown catalogue: " + ", ".join(invalid))
    if not catalogues:
        raise ValueError("at least one catalogue is required")
    return catalogues


def launcher_text(catalogues, build_on_target):
    values = ",".join("omm_" + name for name in catalogues)
    bootstrap = "source ./install-profilers-linux.sh\n\n"
    if build_on_target:
        bootstrap += (
            "if [[ ! -x bin/verify_lts ]]; then\n"
            "    bash build-linux.sh\n"
            "fi\n\n")
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n\n"
        "cd \"$(dirname \"$0\")\"\n\n" + bootstrap +
        "exec python3 experiments/reproduce.py "
        "--catalogues \"%s\" --baseline-exe bin/conjunction_detection_cli \"$@\"\n" % values)


def runpod_notes_text(build_on_target):
    first_run = "The first run builds the bundled source with nvcc.\n" if build_on_target else ""
    return (
        "# RunPod\n\n"
        "Extract this archive in an Ubuntu CUDA development image and run:\n\n"
        "```bash\n"
        "tar -xzf screening_reproduction_linux_*.tar.gz\n"
        "cd screening_reproduction_linux\n"
        "./reproduce.sh\n"
        "```\n\n" + first_run +
        "The launcher installs the Nsight Systems and Nsight Compute command-line tools "
        "through apt when they are absent. The first run requires root or sudo and network access.\n"
        "The bundle contains catalogues and cached truth for its selected matrix. "
        "No truth is regenerated on the target.\n")


def add_file(archive, source, destination, executable=False):
    info = archive.gettarinfo(str(source), arcname=destination)
    if executable:
        info.mode = 0o755
    with source.open("rb") as handle:
        archive.addfile(info, handle)


def add_text(archive, destination, value, executable=False):
    payload = value.encode("utf-8")
    info = tarfile.TarInfo(destination)
    info.size = len(payload)
    info.mode = 0o755 if executable else 0o644
    archive.addfile(info, io.BytesIO(payload))


def source_filter(info):
    name = Path(info.name).name
    if name == "__pycache__" or name.endswith((".o", ".obj", ".pyc")):
        return None
    return info


def truth_inputs(catalogue, roots):
    for root in roots:
        manifests = sorted((root / ("omm_" + catalogue)).glob("*/r5_s15/manifest.json"))
        for manifest_path in manifests:
            with manifest_path.open(encoding="utf-8") as stream:
                manifest = json.load(stream)
            endpoints = {float(item["end_horizon_min"])
                         for item in manifest.get("shards", ())}
            shard_paths = [manifest_path.parent / item["file"]
                           for item in manifest.get("shards", ())]
            if (all(float(horizon) in endpoints for horizon in HORIZONS)
                    and all(path.is_file() for path in shard_paths)):
                return root, [manifest_path] + shard_paths
    for root in roots:
        legacy = [root / ("omm_%s_h%d_r5_s15.truthbin" % (catalogue, horizon))
                  for horizon in HORIZONS]
        if all(path.is_file() for path in legacy):
            return root, legacy
    return None, []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogues", default=",".join(CATALOGUES))
    parser.add_argument("--build-on-target", action="store_true")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "dist")
    parser.add_argument("--truth-cache-root", action="append", type=Path,
                        help="additional experiments/cache/truth directory")
    arguments = parser.parse_args()
    catalogues = selected_catalogues(arguments.catalogues)
    default_truth_root = REPO_ROOT / "experiments" / "cache" / "truth"
    truth_roots = [default_truth_root]
    for root in arguments.truth_cache_root or ():
        resolved = root.resolve()
        if resolved not in truth_roots:
            truth_roots.append(resolved)
    binaries = ("verify_lts", "oracle.so", "make_truth", "omm_to_bin",
                "omm_to_kepler_csv", "conjunction_detection_cli")
    required = ([] if arguments.build_on_target
                else [REPO_ROOT / "bin" / name for name in binaries])
    required += [REPO_ROOT / "data" / ("omm_%s.bin" % name)
                 for name in catalogues]
    truth_sets = []
    for name in catalogues:
        truth_root, paths = truth_inputs(name, truth_roots)
        if paths:
            truth_sets.append((truth_root, paths))
        else:
            required.append(default_truth_root / ("omm_%s_h30_r5_s15.truthbin" % name))
    missing = [str(path.relative_to(REPO_ROOT)) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("missing bundle inputs:\n  " + "\n  ".join(missing))

    suffix = "_build_on_target" if arguments.build_on_target else ""
    output_root = arguments.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    archive = output_root / ("screening_reproduction_linux_%s_to_%s%s.tar.gz" %
                             (catalogues[0], catalogues[-1], suffix))
    partial = Path(str(archive) + ".partial")
    if partial.exists():
        partial.unlink()
    root = "screening_reproduction_linux"
    try:
        with tarfile.open(partial, "w:gz", compresslevel=6) as bundle:
            for path in required:
                add_file(bundle, path, (Path(root) / path.relative_to(REPO_ROOT)).as_posix(),
                         path.name in binaries)
            for truth_root, paths in truth_sets:
                for path in paths:
                    destination = (Path(root) / "experiments" / "cache" / "truth"
                                   / path.relative_to(truth_root))
                    add_file(bundle, path, destination.as_posix())
            for name in ("reproduce.py", "run_all.py", "derive.py"):
                path = REPO_ROOT / "experiments" / name
                add_file(bundle, path, (Path(root) / "experiments" / name).as_posix())
            add_file(bundle, REPO_ROOT / "install-profilers-linux.sh",
                     root + "/install-profilers-linux.sh", True)
            if arguments.build_on_target:
                add_file(bundle, REPO_ROOT / "build-linux.sh", root + "/build-linux.sh", True)
                for name in ("src", "third_party"):
                    bundle.add(REPO_ROOT / name, arcname=root + "/" + name,
                               recursive=True, filter=source_filter)
            add_file(bundle, REPO_ROOT / "README.md", root + "/README.md")
            add_text(bundle, root + "/reproduce.sh",
                     launcher_text(catalogues, arguments.build_on_target), True)
            add_text(bundle, root + "/RUNPOD.md", runpod_notes_text(arguments.build_on_target))
        partial.replace(archive)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    print(archive)


if __name__ == "__main__":
    main()
