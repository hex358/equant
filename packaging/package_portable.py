"""Package the standalone timing executable and reference catalogue."""
import os
import shutil
import sys
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST_DIR = os.path.join(REPO_ROOT, "dist")
BINARY = os.path.join(DIST_DIR, "screening_bench.exe")
CATALOGUE = os.path.join(REPO_ROOT, "data", "active_omm.bin")

RUN_CMD = """@echo off
screening_bench.exe data\\active_omm.bin none 1440 5.0 0 0 1
pause
"""

README = """# Conjunction screening pipeline benchmark

Timing package for the 15,081-object reference catalogue. It requires Windows and a compatible
NVIDIA driver; CUDA Toolkit, Visual Studio, and Python are not required.

## Run

Double-click `run.cmd`, or from a terminal:

    screening_bench.exe data\\active_omm.bin none 1440 5.0 0 0 1

The final argument enables one untimed warmup pass.

## Reading the output

    K0 Descriptor   catalogue parse, SGP4 initialization, descriptor build (CPU, OpenMP)
    K1 Prune        annulus and harmonic pair screening (GPU)
    K2 Emit         arc emission for surviving pairs (GPU)
    K3 Confirm      per-cycle confirmation of candidate arcs (GPU)
    Total Wall      sum of the four

## Other horizons

Change the `1440` to any horizon in minutes. Cost grows with the horizon in K2 and K3.

    screening_bench.exe data\\active_omm.bin none 30 5.0 0 0 1

This package measures speed only. Use the full reproduction package for truth validation,
catalogue scaling, baseline comparison, and profiler captures.
"""


def main():
    if not os.path.exists(BINARY):
        print("missing %s\nbuild it first:  build.bat portable" % BINARY)
        return 1
    if not os.path.exists(CATALOGUE):
        print("missing %s" % CATALOGUE)
        return 1

    staging = os.path.join(DIST_DIR, "screening_bench")
    if os.path.isdir(staging):
        shutil.rmtree(staging)
    os.makedirs(os.path.join(staging, "data"))

    shutil.copy2(BINARY, staging)
    shutil.copy2(CATALOGUE, os.path.join(staging, "data"))
    with open(os.path.join(staging, "run.cmd"), "w", newline="\r\n") as handle:
        handle.write(RUN_CMD)
    with open(os.path.join(staging, "README.md"), "w", newline="\n") as handle:
        handle.write(README)

    archive = os.path.join(DIST_DIR, "screening_bench.zip")
    if os.path.exists(archive):
        os.remove(archive)
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for directory, _, filenames in os.walk(staging):
            for filename in filenames:
                path = os.path.join(directory, filename)
                zip_file.write(path, os.path.relpath(path, DIST_DIR))

    print("%s (%.1f MB)" %
          (os.path.relpath(archive, REPO_ROOT), os.path.getsize(archive) / 1048576.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
