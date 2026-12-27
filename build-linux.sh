#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

CXX="${CXX:-g++}"
GPU_ARCH="${GPU_ARCH:-sm_86}"

if [[ -z "${NVCC:-}" ]]; then
  if command -v nvcc >/dev/null 2>&1; then
    NVCC=nvcc
  elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
    NVCC=/usr/local/cuda/bin/nvcc
  else
    echo "[build] nvcc not found" >&2
    exit 1
  fi
fi

mkdir -p bin

pipeline_sources=(
  src/screening/stages/k0_descriptor.cu
  src/screening/stages/k1_prune.cu
  src/screening/stages/k2_emit.cu
  src/screening/stages/k3_confirm.cu
  src/screening/ingest/catalogue_json.cpp
  src/screening/ingest/catalogue_binary.cpp
  src/screening/ingest/sgp4_adapter.cpp
  src/screening/ingest/k0_pipeline.cpp
  src/screening/schedule/whole_catalogue.cpp
  src/screening/schedule/blocked.cpp
  src/screening/api/screening.cpp
  third_party/vallado/SGP4.cpp
  third_party/simdjson/simdjson.cpp
)

tool_sources=(
  src/screening/ingest/catalogue_json.cpp
  src/screening/ingest/catalogue_binary.cpp
  src/screening/ingest/sgp4_adapter.cpp
  third_party/vallado/SGP4.cpp
  third_party/simdjson/simdjson.cpp
)

baseline_root=third_party/conjunction_detection/conjunction_detection_cuda
baseline_sources=(
  "$baseline_root/cli/main.cu"
  "$baseline_root/src/collision_detection.cu"
  "$baseline_root/src/helper/configuration_management.cu"
  "$baseline_root/src/helper/memory_management.cu"
  "$baseline_root/src/kernels/filter.cu"
  "$baseline_root/src/kernels/grid.cu"
  "$baseline_root/src/kernels/propagator.cu"
  "$baseline_root/src/kernels/tca_search.cu"
)

common_nvcc=(-O3 -arch="$GPU_ARCH" -std=c++17 -allow-unsupported-compiler
             -Xcompiler=-fopenmp -Ithird_party/vallado)

echo "[build] verifier"
"$NVCC" "${common_nvcc[@]}" "${pipeline_sources[@]}" src/apps/verify/main.cu -o bin/verify_lts

echo "[build] oracle"
"$NVCC" -O3 -arch="$GPU_ARCH" -std=c++17 -shared -Xcompiler=-fPIC \
  src/apps/oracle/oracle.cu -o bin/oracle.so

echo "[build] tools"
"$CXX" -O3 -std=c++17 -pthread -Ithird_party/vallado \
  src/apps/catalogue_pack/main.cpp "${tool_sources[@]}" -o bin/omm_to_bin
"$CXX" -O3 -std=c++17 -pthread -Ithird_party/vallado \
  src/apps/make_truth/main.cpp "${tool_sources[@]}" -ldl -o bin/make_truth
"$CXX" -O3 -std=c++17 -pthread -Ithird_party/vallado \
  src/apps/to_kepler_csv/main.cpp "${tool_sources[@]}" -o bin/omm_to_kepler_csv

echo "[build] baseline"
"$NVCC" -O3 -arch="$GPU_ARCH" -std=c++14 -allow-unsupported-compiler \
  -I"$baseline_root/include" -I"$baseline_root/cli" \
  "${baseline_sources[@]}" -o bin/conjunction_detection_cli
