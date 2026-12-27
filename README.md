# Conjunction screening pipeline

This GPU conjunction pre-screening pipeline converts OMM
orbital elements into analytic descriptors, prunes object pairs, emits candidate time windows,
and confirms close-approach cycles. The verifier reports per-stage timings, work counts, and
comparison against matching oracle truth.

## Repository layout

```text
src/screening/               Screening library
  types/                  Configuration, descriptors, stage records, and constants
  math/                   Allocation-free orbital and screening mathematics
  ingest/                 Catalogue decoding, SGP4 adaptation, and K0 initialization
  stages/                 CUDA implementations of K0, K1, K2, and K3
  schedule/               Whole-catalogue and memory-bounded execution schedules
  api/                    Exported C interface

src/apps/                 Executable frontends
  verify/                 Verification and benchmark driver
  oracle/                 GPU ground-truth oracle
  make_truth/             Truth generation
  to_kepler_csv/          Baseline input conversion
  catalogue_pack/         OMM JSON to binary catalogue (omm_to_bin)
  route_census/           Routing causes and harmonic spectrum per object
  implementation_census/  K1 tile, K3 arc-order and phase-precision measurements
  pair_curve/             SGP4 separation of one pair over a time window
  catalogue_positions/    Whole-catalogue positions at one instant

experiments/              Experiment driver and derived-input management
  reproduce.py            Complete suite (see below); run_all.py runs one catalogue
  generate_synthetic_omm.py  Builds the 2k-1024k catalogues from the active set
  k2_pair_mirror.py       FP64 mirror of K2's arc emission for one pair
  build_*.bat             Builds the paper's one-off tools (census, pair_curve, positions)
                          and the ablation variants (build_ablation.bat, time_ablation.sh)
paper/                    Paper source; figures/make_figures.py regenerates every figure,
                          and EVAL_DATA.md records where each measured number comes from
packaging/                Binary-catalogue and portable-package construction
data/                     Source catalogues
third_party/              Vallado SGP4, simdjson, and comparison implementation
bin/                      Local build output
dist/                     Portable build output
```

The main data flow is:

```text
catalogue ingest
    -> K0 harmonic descriptors
    -> K1 pair pruning
    -> K2 candidate-arc emission
    -> K3 per-cycle confirmation
```

`src/screening/schedule/whole_catalogue.cpp` processes the complete pair space with catalogue-wide
queues. `src/screening/schedule/blocked.cpp` traverses radially ordered block pairs and reuses bounded
queues, reducing peak device memory while invoking the same K1–K3 stage implementations.

## Requirements and build

- Windows with an NVIDIA GPU and driver
- CUDA Toolkit; CUDA 13.2 was used for the reference build
- MSVC x64 toolchain from Visual Studio 2022
- Python 3 for experiment orchestration

Set the CUDA installation and Visual Studio environment script before invoking `build.bat`:

```cmd
set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2
set VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat
```

The default GPU target is `sm_86`. Override it when required:

```cmd
set GPU_ARCH=sm_89
```

Build targets:

```cmd
build.bat lts        REM bin\verify_lts.exe
build.bat k0         REM bin\k0.dll
build.bat oracle     REM bin\oracle.dll
build.bat tools      REM bin\omm_to_bin.exe, make_truth.exe, and omm_to_kepler_csv.exe
build.bat baseline   REM bin\conjunction_detection_cli.exe
build.bat portable   REM dist\screening_bench.exe
build.bat portable-all REM dist\screening_reproduction.zip
```

### Note: double-single arithmetic and FMA contraction

The phase arithmetic in `src/screening/math/double_single.cuh` carries a value as a pair of FP32
limbs. Its error-free transformations are exact only if every operation rounds exactly once, as
written. nvcc contracts a multiply followed by an add into one FMA by default, and in these
routines that fused the product into the following two-sum, which discarded the low limb. After a
week, the reduced mean anomaly drifted by up to about 3e-5 rad, roughly 0.2 km along-track.

Since commit `f8d6661` the device path uses `__fmul_rn`, `__fadd_rn` and `__fsub_rn`, which the
compiler never contracts. The result no longer depends on build flags such as `--fmad`, and the
phase matches FP64 to within the rounding of its FP32 result (at most 5 m). We compared builds
from before and after the fix on the 2k–128k catalogues at 24 h and 168 h:

- recall is unchanged: no false negatives in either build;
- runtime shows no measurable difference;
- K1 survivors and K2 arcs are bit-identical, and K3 output differs by at most 0.001%.

The RunPod results reported in the paper were measured with the build from before the fix.

## Reproduce all results

Run the following commands from the repository root:

```cmd
build.bat lts
build.bat oracle
build.bat tools
build.bat baseline
python experiments\reproduce.py
```

`experiments/reproduce.py` is the single complete-suite entry point. It creates a new,
timestamped results directory for every invocation and runs:

- horizon scaling from 30 minutes through 7 days on every 2k–1024k catalogue;
- catalogue scaling at 1440 minutes, taken from the same measurements;
- baseline scaling at its 168-minute ceiling;
- full Nsight Compute and Nsight Systems captures on 16k and 128k.

Each `experiments/results/<timestamp>/` directory contains:

- `manifest.json` — machine, GPU, driver, tools, catalogue hashes, and completion status
- `plan.json` — fixed experiment matrix
- `logs/` — complete stdout/stderr for every launched process
- `raw/` — unaggregated run rows, timed samples, and profiler reports
- `summaries/` — compact horizon, catalogue, and baseline tables

`run_all.py` reuses derived inputs from `experiments/cache/`. A truth file is generated only when
its catalogue, horizon, radius, and sampling-step cache entry is absent or invalid. Existing result
directories are never overwritten.

`experiments/run_all.py` remains the low-level runner for one catalogue and one or more horizons.
Run a single component with `--stage`:

```cmd
python experiments\run_all.py --stage speed --horizons 1440 --repetitions 9
python experiments\run_all.py --stage soundness --horizons 30
python experiments\run_all.py --stage pruning --horizons 30
```

## Run the pipeline directly

```cmd
bin\verify_lts.exe data\active_omm.bin none 1440 5.0 0 0 1
```

Arguments, in order:

1. catalogue path (`.bin` or OMM `.json`; truth generation uses the packed `.bin` form)
2. truth path, or `none` for a timing-only run
3. horizon in minutes
4. screening radius in kilometres
5. block size: `0` for one whole-catalogue block, positive for a fixed block size, `-1` for
   device-memory-based sizing
6. `1` to skip validation bookkeeping, otherwise `0`
7. `1` to warm the complete pipeline before the measured pass, otherwise `0`

## Optional reproduction paths

Run the external baseline on the same derived input:

```cmd
python experiments\run_all.py --stage baseline --horizons 30 --baseline-exe C:\path\to\conjunction_detection_cli.exe
```

Build a self-contained speed package for another NVIDIA machine:

```cmd
build.bat portable
python packaging\package_portable.py
```

The package is written to `dist/screening_bench.zip` and contains the portable executable, source
catalogue, launch script, and its runtime instructions.

Build a complete portable reproduction package, including regenerated truth, pruning analysis,
the comparison baseline, and an embedded Python interpreter:

```cmd
build.bat portable-all
```

Extract `dist/screening_reproduction.zip` on the target machine and run `reproduce.cmd`. CUDA Toolkit,
Visual Studio, the Visual C++ redistributable, and a system Python installation are not required;
the target machine needs only Windows and a compatible NVIDIA driver.

For an RTX 3090 Linux machine, build the runtime once under Linux or WSL and package it with the
cached truth files:

```bash
bash build-linux.sh
python3 packaging/package_reproduction_linux.py
```

Upload `dist/screening_reproduction_linux_*.tar.gz` to an Ubuntu 24.04 RunPod, extract it, and run
`./reproduce.sh`. The launcher installs the Nsight Systems and Nsight Compute command-line tools
through apt when they are absent. Its first run requires root or sudo and network access. The bundle
requires Python 3 and an NVIDIA driver; compilation and truth generation are not required on the
target machine.
