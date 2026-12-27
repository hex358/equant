@echo off
rem ============================================================================
rem  Build one verifier binary with an extra compile definition.
rem
rem    build_ablation.bat <out.exe> [extra nvcc flags...]
rem
rem  Same sources and flags as "build.bat lts"; only the extra definitions differ.
rem  Used to produce the ablation binaries whose results land in
rem  experiments\results\ablations. Neither ablation is a supported configuration.
rem ============================================================================
setlocal

rem shift also shifts %0, so the script directory has to be captured before the argument loop.
set "SCRIPT_DIR=%~dp0"

if "%~1"=="" (
  echo [ablation] usage: build_ablation.bat ^<out.exe^> [extra nvcc flags...]
  exit /b 1
)
set "OUTPUT_FILE=%~1"
shift

set "EXTRA_FLAGS="
:collect
if "%~1"=="" goto collected
set "EXTRA_FLAGS=%EXTRA_FLAGS% %~1"
shift
goto collect
:collected

if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2"
if not defined VCVARS    set "VCVARS=D:\vs\VC\Auxiliary\Build\vcvars64.bat"
if not defined GPU_ARCH  set "GPU_ARCH=sm_86"

if not exist "%CUDA_PATH%\bin\nvcc.exe" (
  echo [ablation] nvcc not found at "%CUDA_PATH%\bin\nvcc.exe"
  exit /b 1
)
if not exist "%VCVARS%" (
  echo [ablation] vcvars64.bat not found at "%VCVARS%"
  exit /b 1
)

set "PATH=%CUDA_PATH%\bin;%PATH%"
call "%VCVARS%" >nul 2>&1
cd /d "%SCRIPT_DIR%.."
if not exist bin mkdir bin

set NVCC_COMMON_FLAGS=-O3 -arch=%GPU_ARCH% -std=c++17 -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -DCCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING ^
 -Xcompiler "/wd4819 /wd4101 /Zc:preprocessor /openmp" -I third_party/vallado
set PIPELINE_SOURCES=src/screening/stages/k0_descriptor.cu src/screening/stages/k1_prune.cu ^
 src/screening/stages/k2_emit.cu src/screening/stages/k3_confirm.cu ^
 src/screening/ingest/catalogue_json.cpp src/screening/ingest/catalogue_binary.cpp ^
 src/screening/ingest/sgp4_adapter.cpp ^
 src/screening/ingest/k0_pipeline.cpp src/screening/schedule/whole_catalogue.cpp ^
 src/screening/schedule/blocked.cpp ^
 src/screening/api/screening.cpp third_party/vallado/SGP4.cpp third_party/simdjson/simdjson.cpp

echo [ablation] %OUTPUT_FILE% %EXTRA_FLAGS%
"%CUDA_PATH%\bin\nvcc.exe" %NVCC_COMMON_FLAGS% %EXTRA_FLAGS% %PIPELINE_SOURCES% src/apps/verify/main.cu -o bin/%OUTPUT_FILE%
exit /b %ERRORLEVEL%
