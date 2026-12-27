@echo off
rem ============================================================================
rem  Build route_census under a variant configuration.
rem
rem    build_census_variant.bat <out.exe> [extra cl flags...]
rem
rem  Same sources and flags as "build.bat tools" for route_census. Used to read
rem  the routed-set composition under an ablation.
rem ============================================================================
setlocal

rem shift also shifts %0, so capture the script directory before the argument loop.
set "SCRIPT_DIR=%~dp0"

if "%~1"=="" (
  echo [census] usage: build_census_variant.bat ^<out.exe^> [extra cl flags...]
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

if not defined VCVARS set "VCVARS=D:\vs\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" (
  echo [census] vcvars64.bat not found at "%VCVARS%"
  exit /b 1
)
call "%VCVARS%" >nul 2>&1
cd /d "%SCRIPT_DIR%.."
if not exist bin\obj mkdir bin\obj

set "TOOL_SOURCES=src\screening\ingest\catalogue_json.cpp src\screening\ingest\catalogue_binary.cpp src\screening\ingest\sgp4_adapter.cpp third_party\vallado\SGP4.cpp third_party\simdjson\simdjson.cpp"

echo [census] %OUTPUT_FILE% %EXTRA_FLAGS%
cl /nologo /EHsc /O2 /std:c++17 /Zc:preprocessor /wd4819 /openmp %EXTRA_FLAGS% src\apps\route_census\main.cpp %TOOL_SOURCES% /I third_party\vallado /Fe:bin\%OUTPUT_FILE% /Fo:bin\obj\\
exit /b %ERRORLEVEL%
