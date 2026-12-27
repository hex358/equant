@echo off
rem ============================================================================
rem  Build catalogue_positions, the whole-catalogue position dump tool.
rem
rem    build_catalogue_positions.bat
rem
rem  Same host sources and flags as "build.bat tools". Used to source a real
rem  point cloud of the actual catalogue for a paper figure from the shipped
rem  SGP4 adapter.
rem ============================================================================
setlocal
set "SCRIPT_DIR=%~dp0"

if not defined VCVARS set "VCVARS=D:\vs\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" (
  echo [catalogue_positions] vcvars64.bat not found at "%VCVARS%"
  exit /b 1
)
call "%VCVARS%" >nul 2>&1
cd /d "%SCRIPT_DIR%.."
if not exist bin\obj mkdir bin\obj

set "TOOL_SOURCES=src\screening\ingest\catalogue_json.cpp src\screening\ingest\catalogue_binary.cpp src\screening\ingest\sgp4_adapter.cpp third_party\vallado\SGP4.cpp third_party\simdjson\simdjson.cpp"

echo [catalogue_positions] bin\catalogue_positions.exe
cl /nologo /EHsc /O2 /std:c++17 /Zc:preprocessor /wd4819 src\apps\catalogue_positions\main.cpp %TOOL_SOURCES% /I third_party\vallado /Fe:bin\catalogue_positions.exe /Fo:bin\obj\\
exit /b %ERRORLEVEL%
