param(
    [Parameter(Mandatory = $true)]
    [string]$StagingDirectory
)

$ErrorActionPreference = 'Stop'
$repositoryRoot = Split-Path -Parent $PSScriptRoot
$stagingRoot = [System.IO.Path]::GetFullPath((Join-Path $repositoryRoot $StagingDirectory))
$distributionRoot = Join-Path $repositoryRoot 'dist'
$pythonVersion = '3.12.10'
$pythonArchive = Join-Path $distributionRoot "python-$pythonVersion-embed-amd64.zip"
$pythonUrl = "https://www.python.org/ftp/python/$pythonVersion/python-$pythonVersion-embed-amd64.zip"

foreach ($directory in @('data', 'experiments', 'python')) {
    New-Item -ItemType Directory -Force -Path (Join-Path $stagingRoot $directory) | Out-Null
}
Get-ChildItem -LiteralPath (Join-Path $repositoryRoot 'data') -Filter '*.bin' -File |
    Copy-Item -Destination (Join-Path $stagingRoot 'data')
foreach ($script in @('reproduce.py', 'run_all.py', 'derive.py')) {
    Copy-Item -LiteralPath (Join-Path $repositoryRoot "experiments\$script") -Destination (Join-Path $stagingRoot 'experiments')
}
$truthSource = Join-Path $repositoryRoot 'experiments\cache\truth'
$truthDestination = Join-Path $stagingRoot 'experiments\cache\truth'
$catalogues = @('2k', '4k', '8k', '16k', '32k', '64k', '128k', '256k', '512k', '1024k')
$horizons = @(30, 1440, 2880, 4320, 5760, 7200, 8640, 10080)
$truthFiles = [System.Collections.Generic.List[string]]::new()
$missingTruth = [System.Collections.Generic.List[string]]::new()
foreach ($catalogue in $catalogues) {
    $selected = $null
    $manifestRoot = Join-Path $truthSource "omm_$catalogue"
    if (Test-Path -LiteralPath $manifestRoot) {
        foreach ($manifestPath in Get-ChildItem -LiteralPath $manifestRoot -Filter 'manifest.json' -File -Recurse | Sort-Object FullName) {
            $manifest = Get-Content -Raw -LiteralPath $manifestPath.FullName | ConvertFrom-Json
            $endpoints = @($manifest.shards | ForEach-Object { [double]$_.end_horizon_min })
            $shardPaths = @($manifest.shards | ForEach-Object {
                Join-Path $manifestPath.DirectoryName $_.file
            })
            $complete = -not ($horizons | Where-Object { $endpoints -notcontains [double]$_ })
            $complete = $complete -and -not ($shardPaths | Where-Object {
                -not (Test-Path -LiteralPath $_ -PathType Leaf)
            })
            if ($complete) {
                $selected = @($manifestPath.FullName) + $shardPaths
                break
            }
        }
    }
    if (-not $selected) {
        $legacy = @($horizons | ForEach-Object {
            Join-Path $truthSource "omm_${catalogue}_h${_}_r5_s15.truthbin"
        })
        if (-not ($legacy | Where-Object { -not (Test-Path -LiteralPath $_ -PathType Leaf) })) {
            $selected = $legacy
        }
    }
    if ($selected) {
        $selected | ForEach-Object { $truthFiles.Add($_) }
    } else {
        $missingTruth.Add("omm_$catalogue")
    }
}
if ($missingTruth) {
    throw "Missing truth cache entries:`n  $($missingTruth -join "`n  ")"
}
New-Item -ItemType Directory -Force -Path $truthDestination | Out-Null
$truthFiles | Sort-Object -Unique | ForEach-Object {
    $relativePath = $_.Substring($truthSource.Length).TrimStart('\')
    $destinationPath = Join-Path $truthDestination $relativePath
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $destinationPath) | Out-Null
    Copy-Item -LiteralPath $_ -Destination $destinationPath
}
foreach ($extension in @('*.lib', '*.exp')) {
    Get-ChildItem -Path (Join-Path $stagingRoot "bin\$extension") -File |
        Remove-Item -Force
}

if (-not (Test-Path -LiteralPath $pythonArchive)) {
    Write-Host "[package] downloading embedded Python $pythonVersion"
    Invoke-WebRequest -Uri $pythonUrl -OutFile $pythonArchive
}
Expand-Archive -LiteralPath $pythonArchive -DestinationPath (Join-Path $stagingRoot 'python') -Force

$runCommand = @'
@echo off
setlocal
cd /d "%~dp0"
python\python.exe experiments\reproduce.py --baseline-exe bin\conjunction_detection_cli.exe %*
set "RESULT=%ERRORLEVEL%"
echo.
exit /b %RESULT%
'@
[System.IO.File]::WriteAllText((Join-Path $stagingRoot 'reproduce.cmd'), $runCommand, [System.Text.Encoding]::ASCII)

$readme = @'
# Conjunction screening pipeline reproduction

This bundle runs the complete experiment driver without CUDA Toolkit, Visual Studio,
the Visual C++ redistributable, or a system Python installation. It requires Windows,
an NVIDIA GPU, and a compatible NVIDIA driver.

Run `reproduce.cmd`. It executes the complete fixed experiment matrix, reuses the bundled
oracle truth cache, records every timed sample and raw process log, runs the comparison baseline, and
captures Nsight Systems/Compute reports when those tools are installed on the target machine.
The baseline is evaluated at its 168-minute ceiling.

Each invocation creates a new directory under `experiments/results/`. Its `manifest.json`
describes the machine and catalogue hashes; `raw/` retains samples and logs; `summaries/`
contains the compact tables used for analysis.

Arguments appended to the command override the packaged run, for example:

    reproduce.cmd --repetitions 3 --skip-profilers
'@
[System.IO.File]::WriteAllText((Join-Path $stagingRoot 'README.md'), $readme, [System.Text.UTF8Encoding]::new($false))

$archive = Join-Path $distributionRoot 'screening_reproduction.zip'
if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive }
Compress-Archive -Path $stagingRoot -DestinationPath $archive -CompressionLevel Optimal
Write-Host "[package] $archive"
