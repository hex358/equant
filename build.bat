@echo off
rem ============================================================================
rem  Conjunction screening pipeline build.
rem
rem    build.bat lts    [out.exe]        the verifier            (default)
rem    build.bat k0     [out.dll]        the shared library, same model as the exe
rem    build.bat oracle                  the truth oracle DLL
rem    build.bat tools                   omm_to_bin, make_truth, omm_to_kepler_csv, route_census
rem    build.bat baseline                the comparison implementation
rem    build.bat portable [out.exe]      a self-contained verifier for another machine
rem    build.bat portable-all            a zip that reproduces every experiment
rem
rem  TOOLCHAIN. Both paths come from the environment rather than being written in here, so a
rem  different CUDA or Visual Studio install needs no edit to this file:
rem      set CUDA_PATH=... & set VCVARS=... & build.bat lts
rem
rem  ABLATIONS. Two bounds on the routed set, each reproducible from a single edit. Neither is
rem  a supported configuration; both measure what the routed share would cost to remove.
rem    EQUANT_ABLATE_DECAY_BOUND   zeroes the semi-major-axis decay term of the residual, which
rem                                is not conservative. Add -DEQUANT_ABLATE_DECAY_BOUND (nvcc)
rem                                or /DEQUANT_ABLATE_DECAY_BOUND (cl) to any target.
rem    K_MAX in types/constants.h  raising it screens objects that would route on harmonic
rem                                order; the surrounding code carries no hardcoded bucket count.
rem  route_census attributes every routed object to its cause, so either ablation is read off it.
rem ============================================================================
if not defined CUDA_PATH (
  echo [build] set CUDA_PATH to your CUDA toolkit installation
  exit /b 1
)
if not defined VCVARS (
  echo [build] set VCVARS to your Visual Studio build environment script
  exit /b 1
)
if not defined GPU_ARCH  set "GPU_ARCH=sm_86"

if not exist "%CUDA_PATH%\bin\nvcc.exe" (
  echo [build] nvcc not found at "%CUDA_PATH%\bin\nvcc.exe"
  echo [build] set CUDA_PATH to your CUDA toolkit installation
  exit /b 1
)
if not exist "%VCVARS%" (
  echo [build] vcvars64.bat not found at "%VCVARS%"
  echo [build] set VCVARS to your Visual Studio build environment script
  exit /b 1
)
set "PATH=%CUDA_PATH%\bin;%PATH%"
rem vcvars64.bat resets local variable scope. Call it first before opening the setlocal scope.
call "%VCVARS%" >nul 2>&1
setlocal EnableDelayedExpansion
cd /d "%~dp0"

rem ---- COMMON BUILD SETTINGS --------------------------------------------------
rem  There are no conditional gating macros in any configuration. Every algorithmic parameter is
rem  a named constant at its point of use, so bin\k0.dll and the verifier are built from one set of
rem  sources with the same compile-time configuration.

set NVCC_COMMON_FLAGS=-O3 -arch=%GPU_ARCH% -std=c++17 -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -DCCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING ^
 -Xcompiler "/wd4819 /wd4101 /Zc:preprocessor /openmp" -I third_party/vallado
set PIPELINE_SOURCES=src/screening/stages/k0_descriptor.cu src/screening/stages/k1_prune.cu ^
 src/screening/stages/k2_emit.cu src/screening/stages/k3_confirm.cu ^
 src/screening/ingest/catalogue_json.cpp src/screening/ingest/catalogue_binary.cpp ^
 src/screening/ingest/sgp4_adapter.cpp ^
 src/screening/ingest/k0_pipeline.cpp src/screening/schedule/whole_catalogue.cpp ^
 src/screening/schedule/blocked.cpp ^
 src/screening/api/screening.cpp third_party/vallado/SGP4.cpp third_party/simdjson/simdjson.cpp

set "BUILD_MODE=%~1"
if "%BUILD_MODE%"=="" set "BUILD_MODE=lts"

if /I "%BUILD_MODE%"=="lts" (
  if not exist bin mkdir bin
  set "OUTPUT_FILE=%~2"
  if "!OUTPUT_FILE!"=="" set "OUTPUT_FILE=verify_lts.exe"
  echo [build] lts -^> bin\!OUTPUT_FILE!
  "%CUDA_PATH%\bin\nvcc.exe" %NVCC_COMMON_FLAGS% %PIPELINE_SOURCES% src/apps/verify/main.cu -o bin/!OUTPUT_FILE!
  exit /b !ERRORLEVEL!
)

if /I "%BUILD_MODE%"=="k0" (
  if not exist bin mkdir bin
  set "OUTPUT_FILE=%~2"
  if "!OUTPUT_FILE!"=="" set "OUTPUT_FILE=k0.dll"
  echo [build] k0 -^> bin\!OUTPUT_FILE!
  "%CUDA_PATH%\bin\nvcc.exe" %NVCC_COMMON_FLAGS% -shared %PIPELINE_SOURCES% -o bin/!OUTPUT_FILE!
  exit /b !ERRORLEVEL!
)

if /I "%BUILD_MODE%"=="oracle" (
  if not exist bin mkdir bin
  echo [build] oracle -^> bin\oracle.dll
  "%CUDA_PATH%\bin\nvcc.exe" -O3 -arch=%GPU_ARCH% -std=c++17 -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -shared src/apps/oracle/oracle.cu -o bin/oracle.dll
  exit /b !ERRORLEVEL!
)

rem ---- REPRODUCTION TOOLS -----------------------------------------------------
rem  omm_to_bin          packs an OMM JSON catalogue into the binary input format
rem  make_truth          regenerates an oracle truth file at any horizon
rem  omm_to_kepler_csv   converts the catalogue to the baseline's CSV element format
rem  route_census        attributes every routed object to the condition that routed it
rem  These tools share the pipeline's catalogue and SGP4 sources, so the records and
rem  elements they emit are the ones K0 consumes.
if /I "%BUILD_MODE%"=="tools" (
  if not exist bin mkdir bin
  if not exist bin\obj mkdir bin\obj
  set "TOOL_SOURCES=src\screening\ingest\catalogue_json.cpp src\screening\ingest\catalogue_binary.cpp src\screening\ingest\sgp4_adapter.cpp third_party\vallado\SGP4.cpp third_party\simdjson\simdjson.cpp"
  echo [build] tools -^> bin\omm_to_bin.exe
  cl /nologo /EHsc /O2 /std:c++17 /Zc:preprocessor /wd4819 src\apps\catalogue_pack\main.cpp !TOOL_SOURCES! /I third_party\vallado /Fe:bin\omm_to_bin.exe /Fo:bin\obj\\
  if errorlevel 1 exit /b 1
  echo [build] tools -^> bin\make_truth.exe
  cl /nologo /EHsc /O2 /std:c++17 /Zc:preprocessor /wd4819 src\apps\make_truth\main.cpp !TOOL_SOURCES! /I third_party\vallado /Fe:bin\make_truth.exe /Fo:bin\obj\\
  if errorlevel 1 exit /b 1
  echo [build] tools -^> bin\omm_to_kepler_csv.exe
  cl /nologo /EHsc /O2 /std:c++17 /Zc:preprocessor /wd4819 src\apps\to_kepler_csv\main.cpp !TOOL_SOURCES! /I third_party\vallado /Fe:bin\omm_to_kepler_csv.exe /Fo:bin\obj\\
  if errorlevel 1 exit /b 1
  echo [build] tools -^> bin\route_census.exe
  cl /nologo /EHsc /O2 /std:c++17 /Zc:preprocessor /wd4819 /openmp src\apps\route_census\main.cpp !TOOL_SOURCES! /I third_party\vallado /Fe:bin\route_census.exe /Fo:bin\obj\\
  exit /b !ERRORLEVEL!
)

rem ---- PORTABLE TIMING BUILD --------------------------------------------------
rem  build.bat portable [out.exe]
rem
rem  Produces an exe that runs on ANOTHER machine with no CUDA toolkit, no Visual
rem  Studio redistributable and no Python installed:
rem    -gencode sm_86 + sm_89   native SASS for RTX 3090 (Ampere GA102) and 4090 (Ada AD102)
rem    -gencode compute_89      PTX, so a future/unknown arch still JITs rather than failing
rem    -cudart static           no cudart64_*.dll beside the exe; the DRIVER is the only
rem                             dependency left (needs one supporting CUDA 13.x)
rem    -Xcompiler /MT           static MSVC runtime, so no VC++ redist on the target
rem
rem  Run it as: screening_bench CATALOGUE none HORIZON RHO BLOCK 0 1
rem  The "none" truth argument selects speed-only execution. Binary truth is keyed by stable
rem  catalogue identifiers and its header records the horizon, step, radius, and catalogue.
if /I "%BUILD_MODE%"=="portable" (
  set "OUTPUT_FILE=%~2"
  if "!OUTPUT_FILE!"=="" set "OUTPUT_FILE=screening_bench.exe"
  if not exist dist mkdir dist
  echo [build] portable -^> dist\!OUTPUT_FILE!
  "%CUDA_PATH%\bin\nvcc.exe" -O3 -std=c++17 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89 -cudart static -DCCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING -Xcompiler "/MT /wd4819 /wd4101 /Zc:preprocessor" -I third_party/vallado %PIPELINE_SOURCES% src/apps/verify/main.cu -o dist\!OUTPUT_FILE!
  exit /b !ERRORLEVEL!
)

if /I "%BUILD_MODE%"=="baseline" (
  if not exist bin mkdir bin
  set "BASELINE_ROOT=third_party\conjunction_detection\conjunction_detection_cuda"
  set "BASELINE_SOURCES=!BASELINE_ROOT!\cli\main.cu !BASELINE_ROOT!\src\collision_detection.cu !BASELINE_ROOT!\src\helper\configuration_management.cu !BASELINE_ROOT!\src\helper\memory_management.cu !BASELINE_ROOT!\src\kernels\filter.cu !BASELINE_ROOT!\src\kernels\grid.cu !BASELINE_ROOT!\src\kernels\propagator.cu !BASELINE_ROOT!\src\kernels\tca_search.cu"
  echo [build] baseline -^> bin\conjunction_detection_cli.exe
  "%CUDA_PATH%\bin\nvcc.exe" -O3 -arch=%GPU_ARCH% -std=c++14 -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -DCCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING -Xcompiler "/wd4819 /Zc:preprocessor" -I "!BASELINE_ROOT!\include" -I "!BASELINE_ROOT!\cli" !BASELINE_SOURCES! -o bin\conjunction_detection_cli.exe
  exit /b !ERRORLEVEL!
)

rem ---- PORTABLE FULL REPRODUCTION -------------------------------------------
rem  Builds every executable used by experiments\reproduce.py with static runtimes, then packages
rem  them with the catalogue, experiment scripts, and an embedded Python interpreter.
if /I "%BUILD_MODE%"=="portable-all" (
  set "PORTABLE_ROOT=dist\screening_reproduction"
  if exist "!PORTABLE_ROOT!" rmdir /s /q "!PORTABLE_ROOT!"
  mkdir "!PORTABLE_ROOT!\bin"
  set "PORTABLE_CUDA_FLAGS=-O3 -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89 -cudart static -DCCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING -Xcompiler /MT"

  echo [build] portable verifier
  "%CUDA_PATH%\bin\nvcc.exe" !PORTABLE_CUDA_FLAGS! -std=c++17 -Xcompiler "/wd4819 /wd4101 /Zc:preprocessor" -I third_party/vallado %PIPELINE_SOURCES% src/apps/verify/main.cu -o "!PORTABLE_ROOT!\bin\verify_lts.exe"
  if errorlevel 1 exit /b 1
  echo [build] portable oracle
  "%CUDA_PATH%\bin\nvcc.exe" !PORTABLE_CUDA_FLAGS! -std=c++17 -shared src/apps/oracle/oracle.cu -o "!PORTABLE_ROOT!\bin\oracle.dll"
  if errorlevel 1 exit /b 1

  set "TOOL_SOURCES=src\screening\ingest\catalogue_json.cpp src\screening\ingest\catalogue_binary.cpp src\screening\ingest\sgp4_adapter.cpp third_party\vallado\SGP4.cpp third_party\simdjson\simdjson.cpp"
  mkdir "!PORTABLE_ROOT!\obj"
  echo [build] portable truth generator
  cl /nologo /EHsc /O2 /MT /std:c++17 /Zc:preprocessor /wd4819 src\apps\make_truth\main.cpp !TOOL_SOURCES! /I third_party\vallado /Fe:"!PORTABLE_ROOT!\bin\make_truth.exe" /Fo:"!PORTABLE_ROOT!\obj\\"
  if errorlevel 1 exit /b 1
  echo [build] portable OMM packer
  cl /nologo /EHsc /O2 /MT /std:c++17 /Zc:preprocessor /wd4819 src\apps\catalogue_pack\main.cpp !TOOL_SOURCES! /I third_party\vallado /Fe:"!PORTABLE_ROOT!\bin\omm_to_bin.exe" /Fo:"!PORTABLE_ROOT!\obj\\"
  if errorlevel 1 exit /b 1
  echo [build] portable baseline converter
  cl /nologo /EHsc /O2 /MT /std:c++17 /Zc:preprocessor /wd4819 src\apps\to_kepler_csv\main.cpp !TOOL_SOURCES! /I third_party\vallado /Fe:"!PORTABLE_ROOT!\bin\omm_to_kepler_csv.exe" /Fo:"!PORTABLE_ROOT!\obj\\"
  if errorlevel 1 exit /b 1

  set "BASELINE_ROOT=third_party\conjunction_detection\conjunction_detection_cuda"
  set "BASELINE_SOURCES=!BASELINE_ROOT!\cli\main.cu !BASELINE_ROOT!\src\collision_detection.cu !BASELINE_ROOT!\src\helper\configuration_management.cu !BASELINE_ROOT!\src\helper\memory_management.cu !BASELINE_ROOT!\src\kernels\filter.cu !BASELINE_ROOT!\src\kernels\grid.cu !BASELINE_ROOT!\src\kernels\propagator.cu !BASELINE_ROOT!\src\kernels\tca_search.cu"
  echo [build] portable comparison baseline
  "%CUDA_PATH%\bin\nvcc.exe" !PORTABLE_CUDA_FLAGS! -std=c++14 -I "!BASELINE_ROOT!\include" -I "!BASELINE_ROOT!\cli" !BASELINE_SOURCES! -o "!PORTABLE_ROOT!\bin\conjunction_detection_cli.exe"
  if errorlevel 1 exit /b 1

  rmdir /s /q "!PORTABLE_ROOT!\obj"
  "%CUDA_PATH%\bin\nvcc.exe" --version > "!PORTABLE_ROOT!\CUDA_TOOLKIT_VERSION.txt"
  powershell -NoProfile -ExecutionPolicy Bypass -File packaging\package_reproduction.ps1 -StagingDirectory "!PORTABLE_ROOT!"
  exit /b !ERRORLEVEL!
)

echo [build] unknown mode "%BUILD_MODE%"  (expected: lts ^| k0 ^| oracle ^| tools ^| baseline ^| portable ^| portable-all)
exit /b 1
