# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

#Requires -Version 7.0

# ============================================================
# Launcher parameters and repository paths
# ============================================================
[CmdletBinding()]
param(
    [ValidateSet('Launch', 'Install', 'RebuildFrontend', 'InitializeDatabase', 'Test', 'ClearCache', 'Uninstall', 'Update', 'CheckForUpdates', 'RemoveAllData', 'KillApplicationProcesses', 'BuildDesktopRelease', 'RemoveDesktopRelease')]
    [string]$Action,
    [switch]$Launch,
    [switch]$RebuildFrontend,
    [ValidateSet('Standard', 'Development')]
    [string]$InstallationType,
    [ValidatePattern('^\d+\.\d+\.\d+$')]
    [string]$Version,
    [ValidateSet('Portable', 'Msi', 'All')]
    [string]$DesktopTarget = 'All',
    [switch]$OfflineWebView2,
    [switch]$AllDesktopReleases,
    [switch]$DryRun,
    [switch]$AllowDirtyTree
)

$ErrorActionPreference = 'Stop'
$script:RepoRoot = $PSScriptRoot
$script:CleanupModulePath = Join-Path $PSScriptRoot 'app/scripts/launcher_cleanup.psm1'
Import-Module -Name $script:CleanupModulePath -Force
$script:RuntimesDir = Join-Path $RepoRoot 'runtimes'
$script:PythonDir = Join-Path $RuntimesDir 'python'
$script:PythonExe = Join-Path $PythonDir 'python.exe'
$script:PythonPth = Join-Path $PythonDir 'python314._pth'
$script:UvDir = Join-Path $RuntimesDir 'uv'
$script:UvExe = Join-Path $UvDir 'uv.exe'
$script:NodeDir = Join-Path $RuntimesDir 'nodejs'
$script:NodeExe = Join-Path $NodeDir 'node.exe'
$script:NpmCmd = Join-Path $NodeDir 'npm.cmd'
$script:ServerDir = Join-Path $RepoRoot 'app/server'
$script:ClientDir = Join-Path $RepoRoot 'app/client'
$script:TestsDir = Join-Path $RepoRoot 'app/tests'
$script:VenvDir = Join-Path $ServerDir '.venv'
$script:VenvPython = Join-Path $VenvDir 'Scripts/python.exe'
$script:RuntimeCacheDir = Join-Path $RuntimesDir 'cache'
$script:AngularCacheDir = Join-Path $RuntimeCacheDir 'angular'
$script:CargoTargetDir = Join-Path $RuntimeCacheDir 'cargo/target'
$script:EmbeddingCacheDir = Join-Path $RuntimeCacheDir 'embeddings'
$script:HuggingFaceHomeDir = Join-Path $RuntimeCacheDir 'huggingface'
$script:HuggingFaceHubCacheDir = Join-Path $HuggingFaceHomeDir 'hub'
$script:HuggingFaceAssetsCacheDir = Join-Path $HuggingFaceHomeDir 'assets'
$script:NpmCacheDir = Join-Path $RuntimeCacheDir 'npm'
$script:PipCacheDir = Join-Path $RuntimeCacheDir 'pip'
$script:PlaywrightCacheDir = Join-Path $RuntimeCacheDir 'playwright'
$script:PytestCacheDir = Join-Path $RuntimeCacheDir 'pytest'
$script:PytestBaseTempDir = Join-Path $PytestCacheDir 'basetemp'
$script:PythonBytecodeCacheDir = Join-Path $RuntimeCacheDir 'python'
$script:RuffCacheDir = Join-Path $RuntimeCacheDir 'ruff'
$script:UvCacheDir = Join-Path $RuntimeCacheDir 'uv'
$script:EnvFile = Join-Path $RepoRoot 'settings/.env'
# Variables supplied by the caller win over settings/.env, as in the backend and Angular tooling.
$script:CallerEnvironmentNames = [Collections.Generic.HashSet[string]]::new(
    [string[]]@([Environment]::GetEnvironmentVariables('Process').Keys),
    [StringComparer]::OrdinalIgnoreCase
)
$script:EnvExample = Join-Path $RepoRoot 'settings/.env.example'
$script:PythonVersion = '3.14.7'
$script:NodeVersion = '22.13.0'
$script:UvVersion = '0.11.30'
$script:RustVersion = '1.95.0'
$script:PythonArchiveSha256 = 'd297e5ff019966817ad8502465176139f2d3d840fa4ed84b13bed399a6ab1f15'
$script:NodeArchiveSha256 = 'b0feb09ebf41328628e7383f7a092fb7342ce1e05c867a90cf8f1379205a8429'
$script:UvArchiveSha256 = 'be8d78c992312212e5cc05e9f9de3fa996db73b7c86a186dfb9231eb9f91d33e'
$script:DesktopDir = Join-Path $RepoRoot 'app/desktop'
$script:DesktopTauriDir = Join-Path $DesktopDir 'src-tauri'
$script:DesktopBuildDir = Join-Path $RepoRoot 'assets/QA/desktop/staging'
$script:DesktopArtifactsDir = Join-Path $RepoRoot 'release'
$script:DesktopStageRoot = Join-Path $DesktopBuildDir 'staging'
$script:DesktopNpmCmd = Join-Path $NodeDir 'npm.cmd'
$script:DesktopTauriCli = Join-Path $DesktopDir 'node_modules/.bin/tauri.cmd'
$script:DesktopFrontendOutputDir = $null
$script:PyInstallerVersion = '6.21.0'
$script:DesktopTargetTriple = 'x86_64-pc-windows-msvc'
$script:NextProgressId = 1
$script:ActiveProgressActivities = [Collections.Generic.Dictionary[int, string]]::new()
$script:LauncherInteractive = -not [Console]::IsInputRedirected -and -not [Console]::IsOutputRedirected
$script:OwnedApplicationProcess = $null
$script:OwnedApplicationPort = 0
$script:OwnedApplicationToken = $null
$script:OwnedApplicationUrl = $null
$script:StoppingOwnedApplication = $false
# STATUS_CONTROL_C_EXIT: exit code of a console child terminated by Ctrl+C.
$script:CtrlCExitCode = -1073741510

# ============================================================
# Shared output and process helpers
# ============================================================
function Write-Step([string]$Message) {
    Clear-LauncherProgress
    Write-Host "[STEP] $Message" -ForegroundColor Cyan
}

function Write-Ok([string]$Message) {
    Clear-LauncherProgress
    Write-Host "[OK] $Message" -ForegroundColor Green
}

function Write-Info([string]$Message) {
    Clear-LauncherProgress
    Write-Host "[INFO] $Message" -ForegroundColor DarkCyan
}

function Write-Fatal([string]$Message) {
    Clear-LauncherProgress
    Write-Host "[FATAL] $Message" -ForegroundColor Red
}

function Write-LaunchTiming {
    param(
        [Parameter(Mandatory = $true)][string]$Phase,
        [Parameter(Mandatory = $true)][long]$ElapsedMilliseconds
    )
    Write-Host ('[TIME] {0,-42} {1,8} ms' -f "$($Phase):", $ElapsedMilliseconds) -ForegroundColor Gray
}

function Start-LauncherProgress {
    param([Parameter(Mandatory = $true)][string]$Activity, [Parameter(Mandatory = $true)][string]$Status)
    $id = $script:NextProgressId++
    $script:ActiveProgressActivities[$id] = $Activity
    if ($script:LauncherInteractive) { Write-Progress -Id $id -Activity $Activity -Status $Status }
    return $id
}

function Update-LauncherProgress {
    param(
        [Parameter(Mandatory = $true)][int]$Id,
        [Parameter(Mandatory = $true)][string]$Activity,
        [Parameter(Mandatory = $true)][string]$Status,
        [Nullable[int]]$PercentComplete
    )
    if (-not $script:ActiveProgressActivities.ContainsKey($Id)) { return }
    $activity = $script:ActiveProgressActivities[$Id]
    $progress = @{ Id = $Id; Activity = $activity; Status = $Status }
    if ($null -ne $PercentComplete) { $progress.PercentComplete = $PercentComplete }
    if ($script:LauncherInteractive) { Write-Progress @progress }
}

function Complete-LauncherProgress([int]$Id) {
    if ($script:ActiveProgressActivities.ContainsKey($Id)) {
        $activity = $script:ActiveProgressActivities[$Id]
        try {
            if ($script:LauncherInteractive) {
                try { Write-Progress -Id $Id -Activity $activity -Completed } catch { }
            }
        }
        finally {
            [void]$script:ActiveProgressActivities.Remove($Id)
        }
    }
}

function Clear-LauncherProgress {
    foreach ($id in @($script:ActiveProgressActivities.Keys)) {
        Complete-LauncherProgress -Id $id
    }
}

function Invoke-TrackedLauncherAction {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][scriptblock]$Operation
    )
    Write-Step "Starting $Name"
    try {
        & $Operation
        Write-Ok "$Name completed"
    }
    catch {
        Write-Fatal "$Name failed: $($_.Exception.Message)"
        throw
    }
    finally {
        Clear-LauncherProgress
    }
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,
        [string[]]$ArgumentList = @(),
        [string]$WorkingDirectory = $RepoRoot
    )

    $display = "$FilePath " + ($ArgumentList -join ' ')
    Write-Step "Running $display"
    Push-Location $WorkingDirectory
    try {
        & $FilePath @ArgumentList
    }
    finally {
        Pop-Location
    }
    $exitCode = if ($null -eq $LASTEXITCODE) { 0 } else { [int]$LASTEXITCODE }
    if ($exitCode -eq $script:CtrlCExitCode) {
        throw [OperationCanceledException]::new("Interrupted by Ctrl+C: $display")
    }
    if ($exitCode -ne 0) {
        throw "Command failed with exit code $exitCode`: $display"
    }
    Write-Ok "Completed $display"
}

function Invoke-DownloadAndExtract {
    param(
        [Parameter(Mandatory = $true)][string]$Uri,
        [Parameter(Mandatory = $true)][string]$ArchivePath,
        [Parameter(Mandatory = $true)][string]$DestinationPath,
        [string]$ExpectedSha256
    )
    $prevProgress = $ProgressPreference
    $activity = "DILIGENT: download and extract $([IO.Path]::GetFileName($ArchivePath))"
    $progressId = Start-LauncherProgress -Activity $activity -Status "Downloading $Uri"
    try {
        $ProgressPreference = 'SilentlyContinue'
        New-Item -ItemType Directory -Path (Split-Path -Parent $ArchivePath) -Force | Out-Null
        New-Item -ItemType Directory -Path $DestinationPath -Force | Out-Null
        Invoke-WebRequest -Uri $Uri -OutFile $ArchivePath
        $ProgressPreference = $prevProgress
        if ($ExpectedSha256) {
            Update-LauncherProgress -Id $progressId -Activity $activity -Status 'Verifying archive checksum'
            $actualSha256 = (Get-FileHash -LiteralPath $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($actualSha256 -ne $ExpectedSha256.ToLowerInvariant()) {
                throw "Downloaded archive checksum mismatch for $Uri"
            }
        }
        Update-LauncherProgress -Id $progressId -Activity $activity -Status 'Extracting archive'
        Expand-Archive -LiteralPath $ArchivePath -DestinationPath $DestinationPath -Force
        Remove-Item -LiteralPath $ArchivePath -Force
    }
    finally {
        $ProgressPreference = $prevProgress
        Complete-LauncherProgress $progressId
    }
}

function Patch-PythonPth {
    param([Parameter(Mandatory = $true)][string]$Path)
    if (Test-Path -LiteralPath $Path) {
        (Get-Content -LiteralPath $Path) -replace '^#import site$', 'import site' | Set-Content -LiteralPath $Path
    }
}

function Invoke-PythonVersionCheck {
    param([Parameter(Mandatory = $true)][string]$PythonExecutable)
    & $PythonExecutable -c 'import platform; print(platform.python_version())'
    if ($LASTEXITCODE -ne 0) {
        throw "Python version check failed with exit code $LASTEXITCODE"
    }
}

function Find-UvExecutable {
    param([Parameter(Mandatory = $true)][string]$SearchRoot)
    $uv = Get-ChildItem -LiteralPath $SearchRoot -Recurse -Filter 'uv.exe' -File |
        Select-Object -First 1
    if ($null -eq $uv) {
        throw "uv.exe was not found under $SearchRoot"
    }
    $uv.FullName
}

function Invoke-HealthCheck {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [ValidateRange(1, 600)][int]$Attempts = 60,
        [ValidateRange(1, 60)][int]$DelaySeconds = 1
    )
    $prevEA = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $activity = "DILIGENT: wait for health $Url"
    $progressId = Start-LauncherProgress -Activity $activity -Status "Waiting up to $Attempts attempts"
    try {
        for ($attempt = 1; $attempt -le $Attempts; $attempt++) {
            Update-LauncherProgress -Id $progressId -Activity $activity -Status "Attempt $attempt of $Attempts"
            try {
                $response = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 2
                if ($response.StatusCode -ge 200 -and $response.StatusCode -lt 300) {
                    return $true
                }
            }
            catch {
            }
            if ($attempt -lt $Attempts) {
                Start-Sleep -Seconds $DelaySeconds
            }
        }
        return $false
    }
    finally {
        $ErrorActionPreference = $prevEA
        Complete-LauncherProgress $progressId
    }
}

# ============================================================
# Portable runtimes and launcher environment
# ============================================================
function Initialize-PortableNodeRuntime {
    New-Item -ItemType Directory -Path $NodeDir -Force | Out-Null

    $nodeNeedsInstall = -not (Test-Path -LiteralPath $NodeExe)
    if (-not $nodeNeedsInstall) {
        $installedNodeVersion = (& $NodeExe --version).Trim()
        $nodeNeedsInstall = $installedNodeVersion -ne "v$NodeVersion"
        if ($nodeNeedsInstall) {
            Write-Info "Replacing unsupported portable Node.js $installedNodeVersion with v$NodeVersion"
        }
    }

    if ($nodeNeedsInstall) {
        $nodeZipName = "node-v$NodeVersion-win-x64.zip"
        $nodeUrl = "https://nodejs.org/dist/v$NodeVersion/$nodeZipName"
        $nodeStageDir = Join-Path $RuntimesDir "nodejs-staging-$PID"
        Write-Info "Downloading $nodeUrl"
        try {
            Invoke-DownloadAndExtract `
                -Uri $nodeUrl `
                -ArchivePath (Join-Path $RuntimesDir $nodeZipName) `
                -DestinationPath $nodeStageDir `
                -ExpectedSha256 $NodeArchiveSha256

            $expandedNodeDir = Join-Path $nodeStageDir "node-v$NodeVersion-win-x64"
            if (-not (Test-Path -LiteralPath (Join-Path $expandedNodeDir 'node.exe'))) {
                throw "Downloaded Node.js archive did not contain the expected runtime"
            }

            [void](Remove-LauncherPath -Path $NodeDir -Activity 'DILIGENT: replace portable Node.js runtime' -Strict)
            Move-Item -LiteralPath $expandedNodeDir -Destination $NodeDir
        }
        finally {
            if (Test-Path -LiteralPath $nodeStageDir) {
                [void](Remove-LauncherPath -Path $nodeStageDir -Activity 'DILIGENT: remove Node.js staging directory')
            }
        }
    }

    if (-not (Test-Path -LiteralPath $NodeExe) -or -not (Test-Path -LiteralPath $NpmCmd)) {
        throw "Portable Node.js or npm is missing under $NodeDir"
    }
    $env:PATH = "$NodeDir;$env:PATH"
    Write-Ok "Node.js ready: $(& $NodeExe --version)"
}

function Initialize-PortableRuntimes {
    param([switch]$SkipNode)
    Write-Step 'Ensuring portable Python and uv runtimes'
    New-Item -ItemType Directory -Path $PythonDir, $UvDir -Force | Out-Null

    $pythonNeedsInstall = -not (Test-Path -LiteralPath $PythonExe)
    if (-not $pythonNeedsInstall) {
        try {
            $installedPythonVersion = (& $PythonExe -c 'import platform; print(platform.python_version())').Trim()
        }
        catch {
            $installedPythonVersion = 'unknown'
        }
        $pythonNeedsInstall = $installedPythonVersion -ne $PythonVersion
        if ($pythonNeedsInstall) {
            Write-Info "Replacing unsupported portable Python $installedPythonVersion with $PythonVersion"
        }
    }

    if ($pythonNeedsInstall) {
        $pythonZipName = "python-$PythonVersion-embed-amd64.zip"
        $pythonUrl = "https://www.python.org/ftp/python/$PythonVersion/$pythonZipName"
        $pythonStageDir = Join-Path $RuntimesDir "python-staging-$PID"
        Write-Info "Downloading $pythonUrl"
        try {
            Invoke-DownloadAndExtract `
                -Uri $pythonUrl `
                -ArchivePath (Join-Path $RuntimesDir $pythonZipName) `
                -DestinationPath $pythonStageDir `
                -ExpectedSha256 $PythonArchiveSha256

            $stagedPythonExe = Join-Path $pythonStageDir 'python.exe'
            if (-not (Test-Path -LiteralPath $stagedPythonExe)) {
                throw 'Downloaded Python archive did not contain the expected runtime'
            }
            Patch-PythonPth -Path (Join-Path $pythonStageDir 'python314._pth')
            $stagedPythonVersion = (& $stagedPythonExe -c 'import platform; print(platform.python_version())').Trim()
            if ($stagedPythonVersion -ne $PythonVersion) {
                throw "Downloaded Python version $stagedPythonVersion does not match the pinned $PythonVersion"
            }

            [void](Remove-LauncherPath -Path $PythonDir -Activity 'DILIGENT: replace portable Python runtime' -Strict)
            Move-Item -LiteralPath $pythonStageDir -Destination $PythonDir
        }
        finally {
            if (Test-Path -LiteralPath $pythonStageDir) {
                [void](Remove-LauncherPath -Path $pythonStageDir -Activity 'DILIGENT: remove Python staging directory')
            }
        }
    }

    Patch-PythonPth -Path $PythonPth
    $pythonVersionFound = Invoke-PythonVersionCheck -PythonExecutable $PythonExe
    Write-Ok "Python ready: $pythonVersionFound"

    $uvNeedsInstall = -not (Test-Path -LiteralPath $UvExe)
    if (-not $uvNeedsInstall) {
        $installedUv = (& $UvExe --version).Trim()
        $uvNeedsInstall = $installedUv -notmatch "^uv $([regex]::Escape($UvVersion))\b"
        if ($uvNeedsInstall) {
            Write-Info "Replacing unsupported portable uv $installedUv with $UvVersion"
        }
    }
    if ($uvNeedsInstall) {
        $uvTarget = 'uv-x86_64-pc-windows-msvc.zip'
        $uvUrl = "https://github.com/astral-sh/uv/releases/download/$UvVersion/$uvTarget"
        Write-Info "Downloading $uvUrl"
        Invoke-DownloadAndExtract `
            -Uri $uvUrl `
            -ArchivePath (Join-Path $UvDir 'uv.zip') `
            -DestinationPath $UvDir `
            -ExpectedSha256 $UvArchiveSha256
        $foundUv = Find-UvExecutable -SearchRoot $UvDir
        if ($foundUv -ne $UvExe) {
            Copy-Item -LiteralPath $foundUv -Destination $UvExe -Force
        }
    }
    Write-Ok (& $UvExe --version)

    if (-not $SkipNode) {
        Initialize-PortableNodeRuntime
    }
    Write-Ok 'Portable runtimes ready.'
}

function Import-DotEnv {
    param([switch]$CreateIfMissing)

    if (-not (Test-Path -LiteralPath $EnvFile)) {
        if (-not $CreateIfMissing) {
            return
        }
        if (-not (Test-Path -LiteralPath $EnvExample)) {
            throw "Missing environment template: $EnvExample"
        }
        Copy-Item -LiteralPath $EnvExample -Destination $EnvFile
        Write-Info "Created settings/.env from settings/.env.example"
    }

    foreach ($rawLine in Get-Content -LiteralPath $EnvFile) {
        $line = $rawLine.Trim()
        if (-not $line -or $line.StartsWith('#') -or $line.StartsWith(';')) {
            continue
        }
        $separator = $line.IndexOf('=')
        if ($separator -lt 1) {
            continue
        }
        $key = $line.Substring(0, $separator).Trim()
        if ($script:CallerEnvironmentNames.Contains($key)) {
            continue
        }
        $value = $line.Substring($separator + 1).Trim()
        if (($value.StartsWith('"') -and $value.EndsWith('"')) -or
            ($value.StartsWith("'") -and $value.EndsWith("'"))) {
            $value = $value.Substring(1, $value.Length - 2)
        }
        [Environment]::SetEnvironmentVariable($key, $value, 'Process')
    }
}

function Set-LauncherEnvironment {
    New-Item -ItemType Directory -Path @(
        $RuntimeCacheDir,
        $AngularCacheDir,
        $EmbeddingCacheDir,
        $CargoTargetDir,
        $NpmCacheDir,
        $PipCacheDir,
        $PlaywrightCacheDir,
        $PytestCacheDir,
        $PythonBytecodeCacheDir,
        $RuffCacheDir,
        $UvCacheDir,
        $HuggingFaceHomeDir,
        $HuggingFaceHubCacheDir,
        $HuggingFaceAssetsCacheDir
    ) -Force | Out-Null
    $env:UV_CACHE_DIR = $UvCacheDir
    $env:UV_PROJECT_ENVIRONMENT = $VenvDir
    $env:UV_LINK_MODE = 'copy'
    $env:PIP_CACHE_DIR = $PipCacheDir
    $env:NPM_CONFIG_CACHE = $NpmCacheDir
    $env:HF_HOME = $HuggingFaceHomeDir
    $env:HF_HUB_CACHE = $HuggingFaceHubCacheDir
    $env:HF_ASSETS_CACHE = $HuggingFaceAssetsCacheDir
    $env:PLAYWRIGHT_BROWSERS_PATH = $PlaywrightCacheDir
    $env:RUFF_CACHE_DIR = $RuffCacheDir
    $env:PYTHONPYCACHEPREFIX = $PythonBytecodeCacheDir
    $env:CARGO_TARGET_DIR = $CargoTargetDir
    $env:PYTEST_ADDOPTS = "--basetemp=`"$PytestBaseTempDir`" -o cache_dir=`"$PytestCacheDir`""
    Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
    Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
    Remove-Item Env:PYTHONNOUSERSITE -ErrorAction SilentlyContinue

    if (Test-Path -LiteralPath $PythonExe) {
        # Keep venv extension modules aligned with the pinned embeddable
        # interpreter instead of an unrelated host Python installation.
        $env:PYTHONHOME = $PythonDir
    }
    $env:PATH = "$NodeDir;$($env:PATH)"
}

function Install-ApplicationDependencies {
    param(
        [bool]$BuildFrontend = $false,
        [bool]$InstallFrontendDependencies = $true,
        [switch]$ForceFrontendDependencySync,
        [ValidateSet('Standard', 'Development')]
        [string]$InstallationType = 'Standard',
        [switch]$PortableRuntimesReady,
        [switch]$DesktopBuild,
        [switch]$EnvironmentReady
    )

    if ($BuildFrontend -and -not $InstallFrontendDependencies) {
        throw 'BuildFrontend requires InstallFrontendDependencies.'
    }
    if (-not $PortableRuntimesReady) {
        $runtimeOptions = @{}
        if (-not $InstallFrontendDependencies) { $runtimeOptions.SkipNode = $true }
        Initialize-PortableRuntimes @runtimeOptions
    }
    if (-not $EnvironmentReady) {
        Import-DotEnv
        Set-LauncherEnvironment
    }

    Write-Step 'Installing Python dependencies'
    $syncArguments = @('sync', '--locked', '--python', $PythonExe)
    if ($DesktopBuild) {
        $syncArguments += @('--group', 'desktop-build')
    }
    if ($InstallationType -eq 'Development') {
        $syncArguments += '--all-extras'
    }
    Invoke-Checked -FilePath $UvExe -ArgumentList $syncArguments -WorkingDirectory $ServerDir

    $venvPythonVersion = 'unknown'
    if (Test-Path -LiteralPath $VenvPython) {
        try {
            $venvPythonVersion = (& $VenvPython -c 'import platform; print(platform.python_version())').Trim()
        }
        catch {
            $venvPythonVersion = 'unknown'
        }
    }
    if ($venvPythonVersion -ne $PythonVersion) {
        Write-Info "Recreating Python environment with $PythonVersion (found $venvPythonVersion)"
        if (Test-Path -LiteralPath $VenvDir) {
            [void](Remove-LauncherPath -Path $VenvDir -Activity 'DILIGENT: align Python environment version' -Strict)
        }
        Invoke-Checked -FilePath $UvExe -ArgumentList $syncArguments -WorkingDirectory $ServerDir
    }

    if ($InstallFrontendDependencies) {
        Install-FrontendDependencies -ForceSync:$ForceFrontendDependencySync
    }

    if ($BuildFrontend) {
        Build-Frontend
        Write-Ok 'Dependencies and frontend build are ready'
    }
    else {
        Write-Info 'Skipping frontend build; use the frontend rebuild option to rebuild the frontend'
        Write-Ok 'Dependencies are ready'
    }
}

function Install-FrontendDependencies {
    param([switch]$ForceSync)

    Write-Step 'Installing frontend dependencies'
    $nodeModules = Join-Path $ClientDir 'node_modules'
    $angularCli = Join-Path $nodeModules '@angular/cli/bin/ng.js'
    $dependencyStampPath = Join-Path $nodeModules '.diligent-dependency-state'
    $dependencyFingerprint = Get-FrontendDependencyFingerprint
    $recordedFingerprint = if (Test-Path -LiteralPath $dependencyStampPath -PathType Leaf) {
        (Get-Content -LiteralPath $dependencyStampPath -Raw).Trim()
    }
    if (-not $ForceSync -and (Test-Path -LiteralPath $angularCli) -and $recordedFingerprint -eq $dependencyFingerprint) {
        Write-Info 'Frontend dependencies match package.json, lockfile and Node.js version; reusing node_modules'
        return
    }

    if (Test-Path -LiteralPath $dependencyStampPath) {
        Remove-Item -LiteralPath $dependencyStampPath -Force
    }
    if (Test-Path -LiteralPath (Join-Path $ClientDir 'package-lock.json')) {
        Write-Info 'Installing frontend dependencies from lockfile without lifecycle scripts'
        Invoke-Checked -FilePath $NpmCmd -ArgumentList @('ci', '--ignore-scripts', '--no-audit', '--no-fund') -WorkingDirectory $ClientDir
    }
    else {
        Invoke-Checked -FilePath $NpmCmd -ArgumentList @('install', '--ignore-scripts', '--no-audit', '--no-fund') -WorkingDirectory $ClientDir
    }
    Set-Content -LiteralPath $dependencyStampPath -Value $dependencyFingerprint -NoNewline -Encoding utf8
}

function Get-FrontendBuildInputFiles {
    $paths = [Collections.Generic.List[string]]::new()
    $sourceRoot = Join-Path $ClientDir 'src'
    if (Test-Path -LiteralPath $sourceRoot -PathType Container) {
        Get-ChildItem -LiteralPath $sourceRoot -Recurse -File | Where-Object {
            $_.Name -notmatch '\.spec\.ts$'
        } | ForEach-Object {
            $relativePath = [IO.Path]::GetRelativePath($RepoRoot, $_.FullName).Replace('\', '/')
            [void]$paths.Add($relativePath)
        }
    }

    $publicRoot = Join-Path $ClientDir 'public'
    if (Test-Path -LiteralPath $publicRoot -PathType Container) {
        Get-ChildItem -LiteralPath $publicRoot -Recurse -File | ForEach-Object {
            $relativePath = [IO.Path]::GetRelativePath($RepoRoot, $_.FullName).Replace('\', '/')
            [void]$paths.Add($relativePath)
        }
    }

    foreach ($relativePath in @(
        'app/client/package.json',
        'app/client/package-lock.json',
        'app/client/angular.json',
        'app/client/tsconfig.json',
        'app/client/tsconfig.app.json',
        'app/client/scripts/build.mjs',
        'app/client/scripts/runtime-config.mjs'
    )) {
        [void]$paths.Add($relativePath)
    }

    return @($paths | Sort-Object -Unique)
}

function Get-FrontendBuildArtifactInventory {
    param([string]$BrowserOutputRoot = (Join-Path $ClientDir 'dist/browser'))

    if (-not (Test-Path -LiteralPath $BrowserOutputRoot -PathType Container)) {
        return @()
    }

    $inventory = Get-ChildItem -LiteralPath $BrowserOutputRoot -Recurse -File | ForEach-Object {
        [IO.Path]::GetRelativePath($BrowserOutputRoot, $_.FullName).Replace('\', '/')
    }
    return @($inventory | Sort-Object -Unique)
}

function Get-FrontendInputFingerprint {
    param(
        [Parameter(Mandatory = $true)][string[]]$RelativePaths,
        [switch]$IncludeBuildContract
    )

    $entries = foreach ($relativePath in @($RelativePaths | Sort-Object -Unique)) {
        $normalizedPath = ([string]$relativePath).Replace('\', '/')
        $fullPath = Join-Path $RepoRoot ($normalizedPath.Replace('/', [IO.Path]::DirectorySeparatorChar))
        if (Test-Path -LiteralPath $fullPath -PathType Leaf) {
            $digest = (Get-FileHash -LiteralPath $fullPath -Algorithm SHA256).Hash.ToLowerInvariant()
        }
        else {
            $digest = '<missing>'
        }
        '{0}|{1}' -f $normalizedPath, $digest
    }

    if ($IncludeBuildContract) {
        $entries += '__launcher__/node-version|{0}' -f $NodeVersion
        $entries += '__launcher__/build-command|npm run build'
        $apiBaseUrl = if ([string]::IsNullOrWhiteSpace($env:VITE_API_BASE_URL)) {
            '/api'
        }
        else {
            $env:VITE_API_BASE_URL.Trim()
        }
        $entries += '__launcher__/api-base-url|{0}' -f $apiBaseUrl
    }
    else {
        $entries += '__launcher__/node-version|{0}' -f $NodeVersion
    }

    $payload = [string]::Join("`n", @($entries | Sort-Object))
    $sha256 = [Security.Cryptography.SHA256]::Create()
    try {
        $bytes = [Text.Encoding]::UTF8.GetBytes($payload)
        return ([BitConverter]::ToString($sha256.ComputeHash($bytes))).Replace('-', '').ToLowerInvariant()
    }
    finally {
        $sha256.Dispose()
    }
}

function Get-FrontendDependencyFingerprint {
    Get-FrontendInputFingerprint -RelativePaths @(
        'app/client/package.json',
        'app/client/package-lock.json'
    )
}

function Get-FrontendBuildFingerprint {
    Get-FrontendInputFingerprint -RelativePaths (Get-FrontendBuildInputFiles) -IncludeBuildContract
}

function Read-FrontendBuildState {
    $statePath = Join-Path $ClientDir 'dist/.diligent-build-state.json'
    if (-not (Test-Path -LiteralPath $statePath -PathType Leaf)) {
        return $null
    }

    try {
        $state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
        foreach ($property in @('schema_version', 'build_fingerprint', 'dependency_fingerprint', 'node_version', 'build_command')) {
            if (-not $state.PSObject.Properties.Name.Contains($property)) {
                throw "missing property $property"
            }
        }
        $schemaVersion = [int]$state.schema_version
        if ($schemaVersion -notin @(1, 2)) {
            throw "unsupported schema version $($state.schema_version)"
        }
        if ($schemaVersion -eq 2) {
            if (-not $state.PSObject.Properties.Name.Contains('browser_artifacts')) {
                throw 'missing property browser_artifacts'
            }
            $artifacts = @($state.browser_artifacts)
            if ($artifacts.Count -eq 0 -or $artifacts -notcontains 'index.html') {
                throw 'browser artifact inventory is empty or missing index.html'
            }
            foreach ($artifact in $artifacts) {
                if (
                    $artifact -isnot [string] -or
                    [string]::IsNullOrWhiteSpace($artifact) -or
                    $artifact.Contains('\') -or
                    [IO.Path]::IsPathRooted($artifact) -or
                    @($artifact.Split('/') | Where-Object { $_ -in @('', '.', '..') }).Count -gt 0
                ) {
                    throw 'browser artifact inventory contains an invalid path'
                }
            }
        }
        return $state
    }
    catch {
        Write-Info 'Frontend build-state marker is unreadable; treating the build as stale'
        return $null
    }
}

function Get-FrontendBuildStatus {
    $frontendIndex = Join-Path $ClientDir 'dist/browser/index.html'
    $statePath = Join-Path $ClientDir 'dist/.diligent-build-state.json'
    $currentFingerprint = Get-FrontendBuildFingerprint
    $currentDependencyFingerprint = Get-FrontendDependencyFingerprint
    $state = Read-FrontendBuildState
    $stateExists = Test-Path -LiteralPath $statePath -PathType Leaf
    $dependencyInputsChanged = $false

    if ($null -ne $state) {
        $dependencyInputsChanged = (
            [string]$state.dependency_fingerprint -ne $currentDependencyFingerprint -or
            [string]$state.node_version -ne $NodeVersion
        )
    }

    $reason = 'Current'
    $isCurrent = $true
    if (-not (Test-Path -LiteralPath $frontendIndex -PathType Leaf)) {
        $isCurrent = $false
        $reason = 'BuildOutputMissing'
    }
    elseif ($null -eq $state) {
        $isCurrent = $false
        $reason = if ($stateExists) { 'BuildStateInvalid' } else { 'BuildStateMissing' }
    }
    elseif ([int]$state.schema_version -ne 2) {
        $isCurrent = $false
        $reason = 'BuildStateOutdated'
    }
    elseif ([string]$state.node_version -ne $NodeVersion -or [string]$state.build_command -ne 'npm run build') {
        $isCurrent = $false
        $reason = 'BuildContractChanged'
    }
    elseif ($dependencyInputsChanged) {
        $isCurrent = $false
        $reason = 'DependencyInputsChanged'
    }
    elseif ([string]$state.build_fingerprint -ne $currentFingerprint) {
        $isCurrent = $false
        $reason = 'BuildInputsChanged'
    }
    else {
        $actualArtifacts = @(Get-FrontendBuildArtifactInventory)
        $missingArtifacts = @($state.browser_artifacts | Where-Object { $_ -notin $actualArtifacts })
        if ($missingArtifacts.Count -gt 0) {
            $isCurrent = $false
            $reason = 'BuildArtifactsMissing'
        }
    }

    [pscustomobject]@{
        IsCurrent = $isCurrent
        Reason = $reason
        RecordedFingerprint = if ($null -eq $state) { $null } else { [string]$state.build_fingerprint }
        CurrentFingerprint = $currentFingerprint
    }
}

function Write-FrontendBuildState {
    param(
        [Parameter(Mandatory = $true)][string]$BuildFingerprint,
        [Parameter(Mandatory = $true)][string]$DependencyFingerprint,
        [Parameter(Mandatory = $true)][string[]]$BrowserArtifacts
    )

    $statePath = Join-Path $ClientDir 'dist/.diligent-build-state.json'
    $stateDirectory = Split-Path -Parent $statePath
    New-Item -ItemType Directory -Path $stateDirectory -Force | Out-Null
    $state = [ordered]@{
        schema_version = 2
        build_fingerprint = $BuildFingerprint
        dependency_fingerprint = $DependencyFingerprint
        node_version = $NodeVersion
        build_command = 'npm run build'
        browser_artifacts = @($BrowserArtifacts | Sort-Object -Unique)
    }
    $temporaryPath = '{0}.{1}.tmp' -f $statePath, $PID
    try {
        ($state | ConvertTo-Json -Depth 3) | Set-Content -LiteralPath $temporaryPath -Encoding utf8
        if ([IO.File]::Exists($statePath)) {
            [IO.File]::Replace($temporaryPath, $statePath, $null, $true)
        }
        else {
            [IO.File]::Move($temporaryPath, $statePath)
        }
    }
    finally {
        if (Test-Path -LiteralPath $temporaryPath) {
            Remove-Item -LiteralPath $temporaryPath -Force -ErrorAction SilentlyContinue
        }
    }
}

function Build-Frontend {
    Write-Step 'Building frontend'
    $sourceModeBuild = -not $script:DesktopFrontendOutputDir
    $buildFingerprintBefore = $null
    if ($sourceModeBuild) {
        $buildFingerprintBefore = Get-FrontendBuildFingerprint
    }

    $buildArguments = @('run', 'build')
    if ($script:DesktopFrontendOutputDir) {
        $buildArguments += @('--', '--output-path', $script:DesktopFrontendOutputDir)
    }
    $previousDesktopBuild = $env:DILIGENT_DESKTOP_BUILD
    try {
        if ($script:DesktopFrontendOutputDir) {
            $env:DILIGENT_DESKTOP_BUILD = 'true'
        }
        else {
            Remove-Item Env:DILIGENT_DESKTOP_BUILD -ErrorAction SilentlyContinue
        }
        Invoke-Checked -FilePath $NpmCmd -ArgumentList $buildArguments -WorkingDirectory $ClientDir
    }
    finally {
        if ($null -eq $previousDesktopBuild) {
            Remove-Item Env:DILIGENT_DESKTOP_BUILD -ErrorAction SilentlyContinue
        }
        else {
            $env:DILIGENT_DESKTOP_BUILD = $previousDesktopBuild
        }
    }
    $outputRoot = if ($script:DesktopFrontendOutputDir) { $script:DesktopFrontendOutputDir } else { Join-Path $ClientDir 'dist' }
    if (-not (Test-Path -LiteralPath (Join-Path $outputRoot 'browser/index.html') -PathType Leaf)) {
        throw 'Angular production output was not generated'
    }
    if ($sourceModeBuild) {
        $buildFingerprintAfter = Get-FrontendBuildFingerprint
        if ($buildFingerprintBefore -ne $buildFingerprintAfter) {
            throw 'Frontend production inputs changed while Angular was building; no valid build-state marker was written. Retry the frontend build.'
        }
        $browserArtifacts = @(Get-FrontendBuildArtifactInventory -BrowserOutputRoot (Join-Path $outputRoot 'browser'))
        if ($browserArtifacts.Count -eq 0 -or $browserArtifacts -notcontains 'index.html') {
            throw 'Frontend production artifact inventory is incomplete; no valid build-state marker was written.'
        }
        Write-FrontendBuildState `
            -BuildFingerprint $buildFingerprintAfter `
            -DependencyFingerprint (Get-FrontendDependencyFingerprint) `
            -BrowserArtifacts $browserArtifacts
    }
}

# ============================================================
# Application lifecycle
# ============================================================
function Rebuild-Frontend {
    Import-DotEnv
    Set-LauncherEnvironment
    Initialize-PortableNodeRuntime
    Install-FrontendDependencies
    Build-Frontend
    Write-Ok 'Frontend rebuild completed'
}

function Test-LaunchRuntimeReady {
    $requiredPaths = [ordered]@{
        'venv Python' = $VenvPython
        'backend app.py' = (Join-Path $ServerDir 'app.py')
        'source server entrypoint' = (Join-Path $ServerDir 'source_entry.py')
    }
    $missing = @($requiredPaths.GetEnumerator() | Where-Object {
        -not (Test-Path -LiteralPath $_.Value -PathType Leaf)
    } | ForEach-Object { $_.Key })
    if ($missing.Count -gt 0) {
        Write-Info "Launch runtime is missing: $($missing -join ', ')"
        return $false
    }

    & $VenvPython -c "import platform, fastapi, uvicorn; raise SystemExit(0 if platform.python_version() == '$PythonVersion' else 1)" *> $null
    $venvExitCode = $LASTEXITCODE
    if ($venvExitCode -ne 0) {
        Write-Info "The venv Python runtime check failed with exit code $venvExitCode"
        return $false
    }

    return $true
}

function Get-ListeningPortRecords {
    param([Parameter(Mandatory = $true)][int[]]$Ports)

    $requestedPorts = [Collections.Generic.HashSet[int]]::new()
    foreach ($port in $Ports) {
        if ($port -gt 0) { [void]$requestedPorts.Add([int]$port) }
    }
    if ($requestedPorts.Count -eq 0) { return }

    $seen = [Collections.Generic.HashSet[string]]::new()
    $pattern = '^\s*TCP\s+\S+:(\d+)\s+\S+\s+LISTENING\s+(\d+)\s*$'
    foreach ($line in (& netstat.exe -ano -p tcp)) {
        if ([string]$line -notmatch $pattern) { continue }
        $port = [int]$Matches[1]
        $processId = [int]$Matches[2]
        if (-not $requestedPorts.Contains($port) -or $processId -le 0) { continue }
        $key = '{0}:{1}' -f $port, $processId
        if ($seen.Add($key)) {
            [pscustomobject]@{
                Port = $port
                ProcessId = $processId
            }
        }
    }
}

function Get-ListeningProcessIds([int]$Port) {
    @(Get-ListeningPortRecords -Ports @($Port)) |
        Sort-Object ProcessId -Unique |
        ForEach-Object { [int]$_.ProcessId }
}

function Convert-ToCommandLineArgument([string]$Value) {
    if ($Value -notmatch '[\s"]') {
        return $Value
    }
    '"{0}"' -f ($Value -replace '"', '\\"')
}

function Get-ApplicationProcessRecords {
    param(
        [Parameter(Mandatory = $true)][int]$BackendPort,
        [Parameter(Mandatory = $true)][int]$FrontendPort
    )

    $processes = @(Get-CimInstance -ClassName Win32_Process -ErrorAction SilentlyContinue)
    $processById = @{}
    foreach ($process in $processes) {
        $processId = [int]$process.ProcessId
        if ($processId -gt 0) {
            $processById[$processId] = $process
        }
    }

    $repositoryPattern = [regex]::Escape(([IO.Path]::GetFullPath($RepoRoot)).TrimEnd('\'))
    $backendPortPattern = [regex]::Escape([string]$BackendPort)
    $frontendPortPattern = [regex]::Escape([string]$FrontendPort)
    $candidateIds = [Collections.Generic.HashSet[int]]::new()

    foreach ($process in $processes) {
        $processId = [int]$process.ProcessId
        if ($processId -eq $PID) { continue }
        $commandLine = [string]$process.CommandLine
        $isBackendProcess = $commandLine -match "(?i)$repositoryPattern.*(?:-m\s+source_entry.*|uvicorn.*app:app.*)--port[^0-9]*$backendPortPattern\b"
        $isFrontendProcess = $commandLine -match "(?i)$repositoryPattern.*(?:run\s+preview|vite).*--port[^0-9]*$frontendPortPattern\b"
        if ($isBackendProcess -or $isFrontendProcess) {
            [void]$candidateIds.Add($processId)
        }
    }

    $pending = [Collections.Generic.Queue[int]]::new()
    foreach ($processId in $candidateIds) {
        $pending.Enqueue($processId)
    }
    $expanded = [Collections.Generic.HashSet[int]]::new()
    while ($pending.Count -gt 0) {
        $processId = $pending.Dequeue()
        if (-not $expanded.Add($processId)) { continue }
        if (-not $processById.ContainsKey($processId)) { continue }

        $parentId = [int]$processById[$processId].ParentProcessId
        if ($parentId -le 0 -or $parentId -eq $PID -or -not $processById.ContainsKey($parentId)) {
            continue
        }
        $parent = $processById[$parentId]
        if ([string]$parent.Name -match '^(?i:cmd|node|npm|python|python3|uvicorn)(?:\.exe)?$') {
            [void]$candidateIds.Add($parentId)
            $pending.Enqueue($parentId)
        }
    }

    $descendantsAdded = $true
    while ($descendantsAdded) {
        $descendantsAdded = $false
        foreach ($process in $processes) {
            $processId = [int]$process.ProcessId
            $parentId = [int]$process.ParentProcessId
            if ($processId -eq $PID -or $candidateIds.Contains($processId)) { continue }
            if ($parentId -gt 0 -and $candidateIds.Contains($parentId)) {
                [void]$candidateIds.Add($processId)
                $descendantsAdded = $true
            }
        }
    }

    foreach ($processId in $candidateIds) {
        if ($processById.ContainsKey($processId)) {
            $processById[$processId]
        }
    }
}

function Get-PortConflictProcesses {
    param([Parameter(Mandatory = $true)][object[]]$PortRecords)

    $portsByProcessId = @{}
    foreach ($record in $PortRecords) {
        $processId = [int]$record.ProcessId
        $port = [int]$record.Port
        if ($processId -le 0 -or $port -le 0) { continue }
        if (-not $portsByProcessId.ContainsKey($processId)) {
            $portsByProcessId[$processId] = [Collections.Generic.HashSet[int]]::new()
        }
        [void]$portsByProcessId[$processId].Add($port)
    }

    foreach ($processId in @($portsByProcessId.Keys | Sort-Object)) {
        $name = 'unavailable'
        try {
            $process = Get-Process -Id ([int]$processId) -ErrorAction Stop
            if (-not [string]::IsNullOrWhiteSpace($process.ProcessName)) {
                $name = [string]$process.ProcessName
            }
        }
        catch {
        }
        [pscustomobject]@{
            ProcessId = [int]$processId
            Name = $name
            Ports = @($portsByProcessId[$processId] | Sort-Object)
        }
    }
}

function Get-LauncherPortStates {
    param(
        [Parameter(Mandatory = $true)][int]$BackendPort,
        [Parameter(Mandatory = $true)][int]$FrontendPort,
        [object[]]$ApplicationProcesses = @()
    )

    $ownedProcessIds = [Collections.Generic.HashSet[int]]::new()
    foreach ($process in $ApplicationProcesses) {
        $processId = [int]$process.ProcessId
        if ($processId -gt 0 -and $processId -ne $PID) {
            [void]$ownedProcessIds.Add($processId)
        }
    }

    $listeningRecords = @(Get-ListeningPortRecords -Ports @($BackendPort, $FrontendPort))
    foreach ($port in @($BackendPort, $FrontendPort) | Sort-Object -Unique) {
        $listenerIds = @($listeningRecords |
            Where-Object { [int]$_.Port -eq $port } |
            ForEach-Object { [int]$_.ProcessId } |
            Sort-Object -Unique)
        $ownedListenerIds = @($listenerIds | Where-Object { $ownedProcessIds.Contains([int]$_) })
        $foreignListenerIds = @($listenerIds | Where-Object { -not $ownedProcessIds.Contains([int]$_) })
        [pscustomobject]@{
            Port = $port
            ListenerIds = $listenerIds
            OwnedListenerIds = $ownedListenerIds
            ForeignListenerIds = $foreignListenerIds
        }
    }
}

function New-PortConflictMessage {
    param(
        [Parameter(Mandatory = $true)][object[]]$PortStates,
        [switch]$OwnedProcessesStillRunning
    )

    $occupied = @($PortStates | Where-Object { $_.ListenerIds.Count -gt 0 })
    if ($occupied.Count -eq 0) { return $null }

    $details = @($occupied | ForEach-Object {
        $processIds = @($_.ListenerIds | ForEach-Object { [string]$_ }) -join ', '
        "port $($_.Port) (PID(s): $processIds)"
    }) -join '; '

    if ($OwnedProcessesStillRunning) {
        return "DILIGENT process tree(s) still occupy $details after the stop request. Run .\setup_and_maintenance.ps1 -Action KillApplicationProcesses interactively, or change FASTAPI_PORT/UI_PORT in settings/.env, then retry."
    }

    return "Configured port conflict: $details. Stop the owning service or change FASTAPI_PORT/UI_PORT in settings/.env, then retry."
}

function Assert-NoForeignPortListeners {
    param([Parameter(Mandatory = $true)][object[]]$PortStates)

    $foreignStates = @($PortStates | Where-Object { $_.ForeignListenerIds.Count -gt 0 })
    if ($foreignStates.Count -eq 0) { return }

    $foreignOnlyStates = @($foreignStates | ForEach-Object {
        [pscustomobject]@{
            Port = $_.Port
            ListenerIds = @($_.ForeignListenerIds)
        }
    })
    $message = New-PortConflictMessage -PortStates $foreignOnlyStates
    throw $message
}

function Wait-ForLauncherPorts {
    param(
        [Parameter(Mandatory = $true)][int[]]$Ports,
        [int[]]$ExpectedProcessIds = @(),
        [ValidateRange(1, 120)][int]$Attempts = 20,
        [ValidateRange(50, 5000)][int]$DelayMilliseconds = 1000
    )

    $expected = [Collections.Generic.HashSet[int]]::new()
    foreach ($processId in $ExpectedProcessIds) {
        if ($processId -gt 0) { [void]$expected.Add([int]$processId) }
    }

    $uniquePorts = @($Ports | Sort-Object -Unique)
    for ($attempt = 1; $attempt -le $Attempts; $attempt++) {
        $records = @(Get-ListeningPortRecords -Ports $uniquePorts)
        if ($records.Count -eq 0) { return }

        if ($expected.Count -gt 0) {
            $foreignRecords = @($records | Where-Object { -not $expected.Contains([int]$_.ProcessId) })
            if ($foreignRecords.Count -gt 0) {
                $foreignStates = @($foreignRecords | Group-Object Port | ForEach-Object {
                    [pscustomobject]@{
                        Port = [int]$_.Name
                        ListenerIds = @($_.Group | ForEach-Object { [int]$_.ProcessId } | Sort-Object -Unique)
                    }
                })
                throw (New-PortConflictMessage -PortStates $foreignStates)
            }
        }

        if ($attempt -eq $Attempts) {
            $states = @($records | Group-Object Port | ForEach-Object {
                [pscustomobject]@{
                    Port = [int]$_.Name
                    ListenerIds = @($_.Group | ForEach-Object { [int]$_.ProcessId } | Sort-Object -Unique)
                }
            })
            throw (New-PortConflictMessage -PortStates $states -OwnedProcessesStillRunning:($expected.Count -gt 0))
        }
        Start-Sleep -Milliseconds $DelayMilliseconds
    }
}

function Stop-ApplicationProcessRecords {
    param([Parameter(Mandatory = $true)][object[]]$Processes)

    $orderedProcesses = @($Processes | Sort-Object `
        @{ Expression = { if ([string]$_.Name -match '^(?i:cmd)(?:\.exe)?$') { 0 } else { 1 } } }, `
        @{ Expression = { [int]$_.ProcessId } })
    $stopped = 0
    foreach ($process in $orderedProcesses) {
        if ([int]$process.ProcessId -eq $PID) { continue }
        Write-Info "Stopping owned $($process.Name) (PID $($process.ProcessId))"
        & taskkill.exe /PID $process.ProcessId /T /F 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) {
            $stopped++
        }
    }
    return $stopped
}

function Stop-PortConflictProcesses {
    param(
        [Parameter(Mandatory = $true)][object[]]$Processes
    )

    foreach ($process in @($Processes | Sort-Object ProcessId)) {
        $processId = [int]$process.ProcessId
        $ports = @($process.Ports | Sort-Object) -join ', '
        if ($processId -eq $PID) {
            [pscustomobject]@{
                ProcessId = $processId
                Success = $false
                Error = 'The launcher process cannot terminate itself.'
            }
            continue
        }

        Write-Info "Stopping port holder $($process.Name) (PID $processId; port(s) $ports)"
        try {
            Stop-Process -Id $processId -Force -ErrorAction Stop
            [pscustomobject]@{
                ProcessId = $processId
                Success = $true
                Error = $null
            }
        }
        catch {
            Write-Info "Termination request for PID $processId failed: $($_.Exception.Message)"
            [pscustomobject]@{
                ProcessId = $processId
                Success = $false
                Error = $_.Exception.Message
            }
        }
    }
}

function Resolve-LaunchPortConflicts {
    param([Parameter(Mandatory = $true)][int]$BackendPort)

    $ports = @($BackendPort)
    $initialRecords = @(Get-ListeningPortRecords -Ports $ports)
    if ($initialRecords.Count -eq 0) { return }

    $initialProcesses = @(Get-PortConflictProcesses -PortRecords $initialRecords)
    Write-Host 'Configured source-mode port holders were found:' -ForegroundColor Yellow
    foreach ($process in $initialProcesses) {
        $processPorts = @($process.Ports | Sort-Object) -join ', '
        Write-Host "  PID $($process.ProcessId) [$($process.Name)] -> port(s) $processPorts" -ForegroundColor Yellow
    }

    $uiPort = if ($env:UI_PORT) { [int]$env:UI_PORT } else { 9847 }
    $identifiedProcessIds = @(Get-ApplicationProcessRecords -BackendPort $BackendPort -FrontendPort $uiPort |
        ForEach-Object { [int]$_.ProcessId })
    $unknownProcesses = @($initialProcesses | Where-Object { $identifiedProcessIds -notcontains [int]$_.ProcessId })
    if ($unknownProcesses.Count -gt 0) {
        Write-Host 'Unknown port owner(s) were left running:' -ForegroundColor Yellow
        foreach ($process in $unknownProcesses) {
            Write-Host "  PID $($process.ProcessId) [$($process.Name)]" -ForegroundColor Yellow
        }
        throw 'An unknown process owns the configured source-mode port. It was left running; no DILIGENT process was started.'
    }
    if (-not $script:LauncherInteractive) {
        throw 'Configured source-mode ports are occupied, but launch is noninteractive and cannot request termination. No port holders were terminated.'
    }
    if (-not (Confirm-DestructiveAction 'terminate the listed configured-port holders before launch')) {
        throw 'Launch cancelled. All configured-port holders were left running.'
    }

    $freshRecords = @(Get-ListeningPortRecords -Ports $ports)
    if ($freshRecords.Count -eq 0) {
        Write-Info 'The configured port holders exited before termination; no processes were terminated.'
        return
    }

    $freshProcesses = @(Get-PortConflictProcesses -PortRecords $freshRecords)
    $terminationResults = @(Stop-PortConflictProcesses -Processes $freshProcesses)
    Start-Sleep -Milliseconds 300
    try {
        Wait-ForLauncherPorts -Ports $ports -Attempts 20 -DelayMilliseconds 250
    }
    catch {
        $finalRecords = @(Get-ListeningPortRecords -Ports $ports)
        $finalProcesses = @(Get-PortConflictProcesses -PortRecords $finalRecords)
        $details = @($finalProcesses | ForEach-Object {
            $processPorts = @($_.Ports | Sort-Object) -join ', '
            "PID $($_.ProcessId) [$($_.Name)] -> port(s) $processPorts"
        }) -join '; '
        if ([string]::IsNullOrWhiteSpace($details)) {
            $details = $_.Exception.Message
        }
        $failed = @($terminationResults | Where-Object { -not $_.Success })
        $failedDetails = @($failed | ForEach-Object { "PID $($_.ProcessId): $($_.Error)" }) -join '; '
        if (-not [string]::IsNullOrWhiteSpace($failedDetails)) {
            $details = "$details Termination errors: $failedDetails"
        }
        throw "Configured source-mode ports remain occupied after the termination request: $details"
    }

    $finalRecords = @(Get-ListeningPortRecords -Ports $ports)
    if ($finalRecords.Count -gt 0) {
        $finalProcesses = @(Get-PortConflictProcesses -PortRecords $finalRecords)
        $details = @($finalProcesses | ForEach-Object {
            $processPorts = @($_.Ports | Sort-Object) -join ', '
            "PID $($_.ProcessId) [$($_.Name)] -> port(s) $processPorts"
        }) -join '; '
        throw "Configured source-mode ports remain occupied after the termination request: $details"
    }

    $failed = @($terminationResults | Where-Object { -not $_.Success })
    if ($failed.Count -gt 0) {
        Write-Info 'One or more termination requests reported an error, but the authoritative port recheck is clear; the holders exited concurrently.'
    }
    Write-Ok 'Configured source-mode ports are available'
}

function Stop-ApplicationProcesses {
    if (-not (Confirm-DestructiveAction 'stop all application processes')) { return }

    Import-DotEnv
    $fastApiPort = if ($env:FASTAPI_PORT) { [int]$env:FASTAPI_PORT } else { 7690 }
    $uiPort = if ($env:UI_PORT) { [int]$env:UI_PORT } else { 9847 }
    $processes = @(Get-ApplicationProcessRecords -BackendPort $fastApiPort -FrontendPort $uiPort)
    $portStates = @(Get-LauncherPortStates `
        -BackendPort $fastApiPort `
        -FrontendPort $uiPort `
        -ApplicationProcesses $processes)
    Assert-NoForeignPortListeners -PortStates $portStates
    if ($processes.Count -eq 0) {
        Write-Info 'No application processes were found'
        return
    }

    $ownedProcessIds = @($processes | ForEach-Object { [int]$_.ProcessId })
    $stopped = Stop-ApplicationProcessRecords -Processes $processes
    Wait-ForLauncherPorts `
        -Ports @($fastApiPort, $uiPort) `
        -ExpectedProcessIds $ownedProcessIds
    Write-Ok "Stopped $stopped application process tree(s) and verified the configured application ports are free"
}

function Start-Application {
    if ($script:OwnedApplicationProcess -and -not $script:OwnedApplicationProcess.HasExited) {
        Write-Info "DILIGENT is already running at $($script:OwnedApplicationUrl). Press Ctrl+C in the launcher to stop it."
        return
    }
    $launchStopwatch = [Diagnostics.Stopwatch]::StartNew()

    $environmentStarted = $launchStopwatch.ElapsedMilliseconds
    try {
        Import-DotEnv -CreateIfMissing
        $fastApiHost = if ($env:FASTAPI_HOST) { $env:FASTAPI_HOST } else { '127.0.0.1' }
        $fastApiPort = if ($env:FASTAPI_PORT) { [int]$env:FASTAPI_PORT } else { 7690 }
        if ($fastApiHost -notin @('127.0.0.1', 'localhost')) {
            throw 'Source-mode launch requires FASTAPI_HOST to be 127.0.0.1 or localhost.'
        }
        if ($fastApiPort -lt 1 -or $fastApiPort -gt 65535) {
            throw 'FASTAPI_PORT must be between 1 and 65535.'
        }
        $browserHost = if ($fastApiHost -eq 'localhost') { '127.0.0.1' } else { $fastApiHost }
        $origin = "http://$browserHost`:$fastApiPort"

        Set-LauncherEnvironment
        if (-not (Test-LaunchRuntimeReady)) {
            Write-Step 'Launch runtime is missing or unusable; repairing backend/runtime dependencies'
            Install-ApplicationDependencies `
                -BuildFrontend $false `
                -InstallFrontendDependencies $false `
                -InstallationType 'Standard' `
                -EnvironmentReady
            if (-not (Test-LaunchRuntimeReady)) {
                throw 'Launch runtime is still not ready after backend/runtime repair.'
            }
        }
        else {
            Write-Ok 'Launch runtime is ready; skipped backend dependency synchronization'
        }
    }
    finally {
        Write-LaunchTiming -Phase 'Environment and runtime preparation' `
            -ElapsedMilliseconds ($launchStopwatch.ElapsedMilliseconds - $environmentStarted)
    }

    $frontendBuildStarted = $launchStopwatch.ElapsedMilliseconds
    try {
        $frontendBuildReason = if ($RebuildFrontend) { 'RebuildRequested' } else {
            $frontendBuildStatus = Get-FrontendBuildStatus
            if ($frontendBuildStatus.IsCurrent) { $null } else { $frontendBuildStatus.Reason }
        }
        if ($frontendBuildReason) {
            Write-Step "Frontend build is $frontendBuildReason; refreshing production output"
            Initialize-PortableNodeRuntime
            Install-FrontendDependencies
            Build-Frontend
        }
        else {
            Write-Ok 'Frontend build is current; skipped frontend dependency synchronization and Angular build'
        }
        $frontendIndex = Join-Path $ClientDir 'dist/browser/index.html'
        if (-not (Test-Path -LiteralPath $frontendIndex)) {
            throw 'Frontend build output is still missing after the build attempt. Use -Action Install or -Action RebuildFrontend to retry.'
        }
    }
    finally {
        Write-LaunchTiming -Phase 'Frontend production build check' `
            -ElapsedMilliseconds ($launchStopwatch.ElapsedMilliseconds - $frontendBuildStarted)
    }

    $finalPortCheckStarted = $launchStopwatch.ElapsedMilliseconds
    try {
        if (-not (Test-Path -LiteralPath $VenvPython)) {
            throw "Virtual environment Python is missing: $VenvPython"
        }
        Resolve-LaunchPortConflicts -BackendPort $fastApiPort
    }
    finally {
        Write-LaunchTiming -Phase 'Final port check' `
            -ElapsedMilliseconds ($launchStopwatch.ElapsedMilliseconds - $finalPortCheckStarted)
    }

    $backendPreparationStarted = $launchStopwatch.ElapsedMilliseconds
    try {
        # Backend output stays in this console, so hide the live progress display.
        Clear-LauncherProgress
        $token = [guid]::NewGuid().ToString('N')
        $environmentNames = @('DILIGENT_DESKTOP', 'DILIGENT_DESKTOP_PORT', 'DILIGENT_DESKTOP_SESSION_SECRET')
        $previousEnvironment = @{}
        foreach ($name in $environmentNames) {
            $previousEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        }
        $env:DILIGENT_DESKTOP = 'false'
        Remove-Item Env:DILIGENT_DESKTOP_PORT -ErrorAction SilentlyContinue
        $env:DILIGENT_DESKTOP_SESSION_SECRET = $token
    }
    finally {
        Write-LaunchTiming -Phase 'Backend launch preparation' `
            -ElapsedMilliseconds ($launchStopwatch.ElapsedMilliseconds - $backendPreparationStarted)
    }

    $backendProcessStartStarted = $launchStopwatch.ElapsedMilliseconds
    try {
        try {
            Write-Step 'Starting FastAPI with the built SPA'
            $backendProcess = Start-Process -FilePath $VenvPython `
                -ArgumentList @('-u', '-m', 'source_entry', '--host', $fastApiHost, '--port', [string]$fastApiPort) `
                -WorkingDirectory $ServerDir -NoNewWindow -PassThru
            # Own the process before anything else can be interrupted, and cache its handle so ExitCode stays readable.
            $script:OwnedApplicationProcess = $backendProcess
            $script:OwnedApplicationPort = $fastApiPort
            $script:OwnedApplicationToken = $token
            $script:OwnedApplicationUrl = $origin
            $null = $backendProcess.Handle
        }
        finally {
            foreach ($name in $environmentNames) {
                if ($null -eq $previousEnvironment[$name]) {
                    Remove-Item "Env:$name" -ErrorAction SilentlyContinue
                }
                else {
                    [Environment]::SetEnvironmentVariable($name, [string]$previousEnvironment[$name], 'Process')
                }
            }
        }
    }
    finally {
        Write-LaunchTiming -Phase 'Backend process start' `
            -ElapsedMilliseconds ($launchStopwatch.ElapsedMilliseconds - $backendProcessStartStarted)
    }

    try {
        $backendReadinessStarted = $launchStopwatch.ElapsedMilliseconds
        try {
            $lastReadinessError = 'backend health, SPA entry, or production JavaScript asset was not ready'
            Write-Info "Waiting up to 60 seconds for health, the SPA entry page, and a built JavaScript asset at $origin"
            $ready = $false
            for ($attempt = 1; $attempt -le 60; $attempt++) {
                $backendProcess.Refresh()
                if ($backendProcess.HasExited) {
                    throw "Backend exited with code $($backendProcess.ExitCode) before becoming ready."
                }
                try {
                    $health = Invoke-WebRequest -UseBasicParsing -Uri "$origin/api/health" -TimeoutSec 2
                    $page = Invoke-WebRequest -UseBasicParsing -Uri "$origin/" -TimeoutSec 3
                    if ($health.StatusCode -lt 200 -or $health.StatusCode -ge 300 -or
                        $page.StatusCode -lt 200 -or $page.StatusCode -ge 300) {
                        throw 'health or SPA entry returned a non-success status'
                    }
                    $assetMatch = [regex]::Match([string]$page.Content, '(?i)\bsrc=["'']([^"'']+\.js(?:\?[^"'']*)?)["'']')
                    if (-not $assetMatch.Success) {
                        throw 'SPA entry does not reference a JavaScript build asset'
                    }
                    $assetUrl = ([uri]::new([uri]"$origin/", $assetMatch.Groups[1].Value)).AbsoluteUri
                    $asset = Invoke-WebRequest -UseBasicParsing -Uri $assetUrl -TimeoutSec 3
                    if ($asset.StatusCode -ge 200 -and $asset.StatusCode -lt 300) {
                        $ready = $true
                        break
                    }
                    throw "built JavaScript asset returned HTTP $($asset.StatusCode)"
                }
                catch {
                    $lastReadinessError = $_.Exception.Message
                }
                Start-Sleep -Seconds 1
            }
            if (-not $ready) {
                throw "Backend did not become ready at ${origin}: $($lastReadinessError)."
            }
        }
        finally {
            Write-LaunchTiming -Phase 'API and frontend readiness checks' `
                -ElapsedMilliseconds ($launchStopwatch.ElapsedMilliseconds - $backendReadinessStarted)
        }

        $launchStopwatch.Stop()
        Write-LaunchTiming -Phase 'Total time to application readiness' `
            -ElapsedMilliseconds $launchStopwatch.ElapsedMilliseconds
        Start-Process $origin
        Write-Host ''
        Write-Ok 'DILIGENT is running from FastAPI.'
        Write-Host "Application: $origin (backend PID $($backendProcess.Id))"
        Write-Host 'This launcher owns the backend lifecycle. Press Ctrl+C to stop DILIGENT.'
    }
    catch {
        $startupError = $_.Exception.Message
        try { Stop-OwnedApplication } catch { Write-Fatal $_.Exception.Message }
        throw $startupError
    }
}

function Stop-OwnedApplication {
    $process = $script:OwnedApplicationProcess
    if ($null -eq $process -or $script:StoppingOwnedApplication) { return }
    $script:StoppingOwnedApplication = $true
    # While stopping, a repeated Ctrl+C must not interrupt cleanup or force-exit the backend mid-shutdown.
    $ctrlCDeferred = $false
    if ($script:LauncherInteractive) {
        try {
            [Console]::TreatControlCAsInput = $true
            $ctrlCDeferred = $true
        }
        catch { }
    }
    $processId = [int]$process.Id
    $port = [int]$script:OwnedApplicationPort
    $gracefulError = $null
    $forced = $false
    try {
        $process.Refresh()
        if (-not $process.HasExited) {
            try {
                $response = Invoke-WebRequest -UseBasicParsing `
                    -Uri "http://127.0.0.1`:$port/api/desktop/shutdown" `
                    -Method Post -Headers @{ 'X-DILIGENT-Desktop-Session' = $script:OwnedApplicationToken } `
                    -ContentType 'application/json' -Body '{}' -TimeoutSec 3
                if ($response.StatusCode -ne 202) {
                    $gracefulError = "shutdown endpoint returned HTTP $($response.StatusCode)"
                }
            }
            catch {
                # A refused connection means the backend already began stopping (for example from the same Ctrl+C).
            }
            if (-not $process.WaitForExit(15000)) {
                $forced = $true
                & taskkill.exe /PID $processId /T /F 2>$null | Out-Null
                $process.WaitForExit(5000) | Out-Null
            }
        }
        $process.Refresh()
        if (-not $process.HasExited) {
            throw "Could not stop launcher-owned backend process tree PID $processId."
        }
        if ($port -gt 0) {
            Wait-ForLauncherPorts -Ports @($port) -ExpectedProcessIds @($processId) -Attempts 30 -DelayMilliseconds 200
        }
        if ($forced) {
            Write-Info "Graceful shutdown did not complete; stopped the launcher-owned backend process tree PID $processId."
        }
        elseif ($gracefulError) {
            Write-Info "Backend exited after the shutdown request failed ($gracefulError)."
        }
        else {
            Write-Ok "Backend stopped cleanly and port $port is free"
        }
    }
    finally {
        $process.Refresh()
        if ($process.HasExited) {
            $script:OwnedApplicationProcess = $null
            $script:OwnedApplicationPort = 0
            $script:OwnedApplicationToken = $null
            $script:OwnedApplicationUrl = $null
        }
        $script:StoppingOwnedApplication = $false
        if ($ctrlCDeferred) {
            try {
                while ([Console]::KeyAvailable) { [void][Console]::ReadKey($true) }
                [Console]::TreatControlCAsInput = $false
            }
            catch { }
        }
    }
}

function Wait-OwnedApplication {
    $process = $script:OwnedApplicationProcess
    if ($null -eq $process) { throw 'The backend process was not started.' }
    while (-not $process.HasExited) {
        Start-Sleep -Milliseconds 500
        $process.Refresh()
    }
    $exitCode = $process.ExitCode
    # The backend is gone; confirm its port is released and clear the ownership state.
    Stop-OwnedApplication
    if ($exitCode -ne 0 -and $exitCode -ne $script:CtrlCExitCode) {
        throw "Backend stopped with exit code $exitCode."
    }
}

# ============================================================
# Source control and update status
# ============================================================
function Get-GitRevision {
    param(
        [Parameter(Mandatory = $true)][string[]]$ArgumentList
    )

    $revision = & git.exe -C $RepoRoot @ArgumentList 2>$null
    if ($LASTEXITCODE -ne 0) {
        return $null
    }
    $firstRevision = $revision | Select-Object -First 1
    if ($null -eq $firstRevision) {
        return $null
    }
    $value = ([string]$firstRevision).Trim()
    if ($value) {
        return $value
    }
    return $null
}

function Check-ForUpdates {
    Write-Step 'Checking origin/main for updates'
    $remoteResult = @(& git.exe -C $RepoRoot ls-remote origin refs/heads/main 2>&1)
    if ($LASTEXITCODE -ne 0) {
        throw "Unable to check origin/main: $($remoteResult -join ' ')"
    }

    $remoteLine = $remoteResult |
        Where-Object { $_ -match '^[0-9a-f]{40}\s+refs/heads/main$' } |
        Select-Object -First 1
    if (-not $remoteLine) {
        throw 'Remote origin does not expose a main branch.'
    }
    $remoteRevision = ($remoteLine -split '\s+')[0]
    $localMainRevision = Get-GitRevision -ArgumentList @('rev-parse', '--verify', 'refs/remotes/origin/main^{commit}')
    $currentRevision = Get-GitRevision -ArgumentList @('rev-parse', '--verify', 'HEAD^{commit}')

    if (($localMainRevision -and $localMainRevision -eq $remoteRevision) -or
        ($currentRevision -and $currentRevision -eq $remoteRevision)) {
        Write-Ok "No updates available; origin/main is at $($remoteRevision.Substring(0, 8))."
    }
    else {
        Write-Info "An update is available on origin/main ($($remoteRevision.Substring(0, 8)))."
        Write-Info 'Check complete; no files were downloaded or changed.'
    }
}

function Update-Application {
    $currentBranch = Get-GitRevision -ArgumentList @('branch', '--show-current')
    if (-not $currentBranch) { throw 'Update requires a non-detached Git checkout.' }
    if ($currentBranch -ne 'main') {
        throw "Update requires the main branch to be checked out; current branch is '$currentBranch'. No files were changed."
    }
    $statusOutput = @(& git.exe -C $RepoRoot status --porcelain 2>$null)
    $statusExitCode = if ($null -eq $LASTEXITCODE) { 0 } else { [int]$LASTEXITCODE }
    if ($statusExitCode -ne 0) { throw 'Unable to inspect the Git working tree before updating.' }
    $changes = @($statusOutput | Where-Object { -not [string]::IsNullOrWhiteSpace([string]$_) })
    if ($changes.Count -gt 0) {
        throw 'Update requires a clean Git working tree. Commit or safely preserve local changes before retrying.'
    }
    Write-Step 'Pulling origin/main (fast-forward only)'
    Invoke-Checked -FilePath 'git.exe' -WorkingDirectory $RepoRoot -ArgumentList @('pull', '--ff-only', 'origin', 'main')
    Write-Ok 'Application update from origin/main completed'
}

# ============================================================
# Dependency, database, and test maintenance
# ============================================================
function Install-OrUpdateApplication {
    $selectedInstallationType = $InstallationType
    $portableRuntimesReady = $false
    if (-not $selectedInstallationType) {
        Initialize-PortableRuntimes
        $portableRuntimesReady = $true
        $selectedInstallationType = Read-InstallationType
    }
    Install-ApplicationDependencies `
        -BuildFrontend $true `
        -ForceFrontendDependencySync `
        -InstallationType $selectedInstallationType `
        -PortableRuntimesReady:$portableRuntimesReady
    Initialize-Database
    if (Test-Path -LiteralPath $UvCacheDir) {
        Write-Step 'Pruning uv cache'
        $skipped = Remove-CacheContents -RootPath $UvCacheDir
        if ($skipped -gt 0) {
            Write-Info "$skipped uv cache entr$(if ($skipped -eq 1) { 'y' } else { 'ies' }) could not be removed; continuing"
        }
    }
    Write-Ok 'Installation/update completed'
}

function Initialize-Database {
    Initialize-PortableRuntimes
    Import-DotEnv -CreateIfMissing
    Set-LauncherEnvironment
    $databaseScript = Join-Path $RepoRoot 'app/scripts/initialize_database.py'
    if (-not (Test-Path -LiteralPath $databaseScript)) {
        throw "Database initializer is missing: $databaseScript"
    }
    Write-Step 'Synchronizing database schema'
    Invoke-Checked -FilePath $UvExe -WorkingDirectory $RepoRoot -ArgumentList @(
        'run', '--project', 'app/server', '--python', $PythonExe, 'python',
        'app/scripts/initialize_database.py', '--seed-catalogs'
    )
    Write-Ok 'Database initialization completed'
}

function Invoke-TestSuite {
    $testScript = Join-Path $RepoRoot 'app/tests/run_tests.bat'
    if (-not (Test-Path -LiteralPath $testScript)) {
        throw "Test runner is missing: $testScript"
    }
    & $testScript
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) {
        throw "Test suite failed with exit code $exitCode"
    }
    Write-Ok 'Test suite completed'
}

# ============================================================
# User data and cleanup maintenance
# ============================================================
function Confirm-DestructiveAction([string]$Description) {
    if (-not $script:LauncherInteractive) {
        throw "The destructive action '$Description' requires an interactive console; no files were changed."
    }
    Clear-LauncherProgress
    $confirmation = ([string](Read-Host "Continue to $($Description)? [y/N]")).Trim()
    if ($confirmation -notmatch '^(?i:y|yes)$') {
        Write-Info 'Operation cancelled. No changes were made.'
        return $false
    }
    return $true
}

function Get-DiligentLocalAppRoot {
    if ([string]::IsNullOrWhiteSpace([string]$env:LOCALAPPDATA)) { return $null }
    return [IO.Path]::GetFullPath((Join-Path $env:LOCALAPPDATA 'DILIGENT'))
}

function Get-DiligentDataRoots {
    $roots = [Collections.Generic.List[string]]::new()
    $sourceValue = if ($env:DILIGENT_DATA_PATH) { [string]$env:DILIGENT_DATA_PATH } else { 'data' }
    [void]$roots.Add((Resolve-LauncherPath -Path $sourceValue))
    $localAppRoot = Get-DiligentLocalAppRoot
    if ($localAppRoot) { [void]$roots.Add((Join-Path $localAppRoot 'data')) }
    return @($roots | ForEach-Object { [IO.Path]::GetFullPath($_) } | Select-Object -Unique)
}

function Get-DiligentAllowedRoots {
    param([string[]]$AdditionalRoots = @())
    $roots = [Collections.Generic.List[string]]::new()
    [void]$roots.Add([IO.Path]::GetFullPath($RepoRoot))
    $localAppRoot = Get-DiligentLocalAppRoot
    if ($localAppRoot) { [void]$roots.Add($localAppRoot) }
    foreach ($root in $AdditionalRoots) {
        if (-not [string]::IsNullOrWhiteSpace($root)) { [void]$roots.Add([IO.Path]::GetFullPath($root)) }
    }
    return @($roots | Select-Object -Unique)
}

function Get-DiligentMsiProducts {
    $uninstallRoots = @(
        'HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall',
        'HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall',
        'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall',
        'HKCU:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall'
    )
    $entries = [Collections.Generic.List[object]]::new()
    foreach ($uninstallRoot in $uninstallRoots) {
        if (-not (Test-Path -LiteralPath $uninstallRoot)) { continue }
        try { $keys = @(Get-ChildItem -LiteralPath $uninstallRoot -ErrorAction Stop) }
        catch { Write-Info "Could not inspect MSI uninstall registrations at '$uninstallRoot': $($_.Exception.Message)"; continue }
        foreach ($key in $keys) {
            try { [void]$entries.Add((Get-ItemProperty -LiteralPath $key.PSPath -ErrorAction Stop)) }
            catch { Write-Info "Could not inspect MSI registration '$($key.PSChildName)': $($_.Exception.Message)" }
        }
    }
    return @(Select-DiligentMsiProducts -RegistryEntries $entries.ToArray())
}

function Write-DiligentCleanupPlan {
    param([Parameter(Mandatory = $true)][pscustomobject]$Plan)
    Write-Host '[PLAN] Resolved cleanup targets:' -ForegroundColor Cyan
    foreach ($item in $Plan.Items) { Write-Host "  [$($item.Label)] $($item.Path)" -ForegroundColor Gray }
    foreach ($item in $Plan.InitialResults) {
        $color = if ($item.Status -eq 'Failed') { [ConsoleColor]::Red } else { [ConsoleColor]::Yellow }
        Write-Host "  [$($item.Status)] $($item.Path): $($item.Message)" -ForegroundColor $color
    }
    if ($Plan.Items.Count -eq 0 -and $Plan.InitialResults.Count -eq 0) { Write-Info 'No matching cleanup targets were found.' }
}

function Write-DiligentCleanupResult {
    param([Parameter(Mandatory = $true)][pscustomobject]$Result)
    if ($Result.DryRun) {
        Write-Ok "Dry run: $($Result.Planned.Count) item(s) would be removed; no files were changed."
    } else {
        Write-Info "Cleanup result: $($Result.Cleaned.Count) cleaned, $($Result.Skipped.Count) skipped, $($Result.Failed.Count) failed, $($Result.Preserved.Count) preserved."
        foreach ($item in $Result.Results | Where-Object Status -eq 'Cleaned') {
            Write-Host "  [Cleaned] $($item.Path)" -ForegroundColor Green
        }
    }
    foreach ($item in $Result.Results | Where-Object { $_.Status -in @('Skipped', 'Failed') }) {
        $color = if ($item.Status -eq 'Failed') { [ConsoleColor]::Red } else { [ConsoleColor]::Yellow }
        Write-Host "  [$($item.Status)] $($item.Path): $($item.Message)" -ForegroundColor $color
    }
    foreach ($item in $Result.Results | Where-Object Status -eq 'Preserved') {
        Write-Host "  [Preserved] $($item.Path)" -ForegroundColor DarkGray
    }
}

function Get-DiligentSourceProcessIds {
    Import-DotEnv
    $backendPort = if ($env:FASTAPI_PORT) { [int]$env:FASTAPI_PORT } else { 7690 }
    $frontendPort = if ($env:UI_PORT) { [int]$env:UI_PORT } else { 9847 }
    $records = @(Get-ApplicationProcessRecords -BackendPort $backendPort -FrontendPort $frontendPort)
    return @($records | ForEach-Object { [int]$_.ProcessId } | Sort-Object -Unique)
}

function Assert-DiligentStoppedForCleanup {
    $processIds = [Collections.Generic.HashSet[int]]::new()
    foreach ($processId in @(Get-DiligentSourceProcessIds)) { [void]$processIds.Add([int]$processId) }
    $knownNames = @('DILIGENTBackend.exe', 'diligent-desktop.exe', 'DILIGENT Clinical Copilot.exe')
    try {
        foreach ($process in Get-CimInstance -ClassName Win32_Process -ErrorAction Stop) {
            $processId = [int]$process.ProcessId
            if ($processId -ne $PID -and [string]$process.Name -in $knownNames) { [void]$processIds.Add($processId) }
        }
    } catch { throw "Could not verify that packaged DILIGENT processes are stopped: $($_.Exception.Message). No cleanup was started." }
    if ($processIds.Count -gt 0) {
        $ids = @($processIds | Sort-Object) -join ', '
        throw "DILIGENT process(es) are still running (PID $ids). Close the application and source-mode servers, then retry. No cleanup was started."
    }
}

function Invoke-DiligentMaintenanceCleanup {
    param(
        [Parameter(Mandatory = $true)][object[]]$Targets,
        [Parameter(Mandatory = $true)][string]$Description,
        [string[]]$AllowedRoots = @(),
        [switch]$SkipProcessCheck
    )
    $plan = New-DiligentCleanupPlan -Targets $Targets -AllowedRoots (Get-DiligentAllowedRoots -AdditionalRoots $AllowedRoots)
    Write-DiligentCleanupPlan -Plan $plan
    if ($DryRun) {
        $dryResult = Invoke-DiligentCleanupPlan -Plan $plan -DryRun
        Write-DiligentCleanupResult -Result $dryResult
        return $dryResult
    }
    if (-not $SkipProcessCheck) { Assert-DiligentStoppedForCleanup }
    if (-not (Confirm-DestructiveAction $Description)) { return $null }
    if (-not $SkipProcessCheck) { Assert-DiligentStoppedForCleanup }
    $result = Invoke-DiligentCleanupPlan -Plan $plan
    Write-DiligentCleanupResult -Result $result
    if ($result.Failed.Count -gt 0) { throw "Cleanup was incomplete: $($result.Failed.Count) target(s) failed. Review the paths above and retry." }
    return $result
}

function Remove-ApplicationLogs {
    $targets = [Collections.Generic.List[object]]::new()
    $directories = @((Join-Path $RuntimeCacheDir 'logs'))
    foreach ($dataRoot in @(Get-DiligentDataRoots)) { $directories += Join-Path $dataRoot 'cache\logs' }
    foreach ($directory in @($directories | Select-Object -Unique)) {
        if (-not (Test-Path -LiteralPath $directory -PathType Container)) { continue }
        try {
            foreach ($log in Get-ChildItem -LiteralPath $directory -File -Force -ErrorAction Stop | Where-Object { $_.Name -match '(?i)\.log(?:\.\d+)?$' }) {
                [void]$targets.Add([pscustomobject]@{ Path = $log.FullName; Label = 'Application log' })
            }
        } catch { [void]$targets.Add([pscustomobject]@{ Path = $directory; Label = 'Application log scan failed'; KeepRoot = $true; PlanError = $_.Exception.Message }) }
    }
    if ($targets.Count -eq 0) { Write-Info 'No application log files were found.'; return }
    Invoke-DiligentMaintenanceCleanup -Targets $targets.ToArray() -Description 'remove application log files' -AllowedRoots (Get-DiligentDataRoots) | Out-Null
}

function Remove-LauncherPath {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [switch]$KeepRoot,
        [string[]]$PreserveNames = @('.gitkeep'),
        [string[]]$PreservePaths = @(),
        [switch]$Strict,
        [switch]$WhatIf,
        [string]$Activity = 'DILIGENT: remove files'
    )

    $fullPath = [IO.Path]::GetFullPath($Path)
    $removed = [Collections.Generic.List[string]]::new()
    $skipped = [Collections.Generic.List[string]]::new()
    $preserved = [Collections.Generic.List[string]]::new()
    $enumerationErrors = [Collections.Generic.List[string]]::new()
    $result = [ordered]@{
        Target = $fullPath
        Path = $fullPath
        Planned = 0
        PlannedCount = 0
        Removed = 0
        RemovedCount = 0
        RemovedPaths = $removed
        Preserved = 0
        PreservedEntries = $preserved
        Skipped = 0
        SkippedPaths = $skipped
        EnumerationErrors = $enumerationErrors
        WhatIf = [bool]$WhatIf
    }

    try {
        $item = Get-Item -LiteralPath $fullPath -Force -ErrorAction Stop
    }
    catch {
        if ($_.CategoryInfo.Category -eq [System.Management.Automation.ErrorCategory]::ObjectNotFound) {
            return [pscustomobject]$result
        }
        [void]$enumerationErrors.Add("$fullPath ($($_.Exception.Message))")
        Write-Info "Skipped inaccessible path: $fullPath ($($_.Exception.Message))"
        if ($Strict) { throw }
        return [pscustomobject]$result
    }

    $entries = if ($item.PSIsContainer) {
        $errors = @()
        $found = @(Get-ChildItem -LiteralPath $item.FullName -Force -Recurse -ErrorAction SilentlyContinue -ErrorVariable errors)
        foreach ($errorRecord in $errors) {
            [void]$enumerationErrors.Add("$($errorRecord.Exception.Message)")
            Write-Info "Skipped inaccessible path below $fullPath ($($errorRecord.Exception.Message))"
        }
        if (-not $KeepRoot) { $found += $item }
        $found
    }
    else { @($item) }

    $protectedDirectories = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    $preservedPaths = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($preservePath in $PreservePaths) {
        if (-not [string]::IsNullOrWhiteSpace($preservePath)) {
            [void]$preservedPaths.Add([IO.Path]::GetFullPath($preservePath))
        }
    }
    foreach ($entry in @($entries)) {
        if ($entry.Name -in $PreserveNames -or $preservedPaths.Contains($entry.FullName)) {
            [void]$preservedPaths.Add($entry.FullName)
            [void]$preserved.Add($entry.FullName)
            $ancestor = [IO.Path]::GetDirectoryName($entry.FullName)
            while ($ancestor -and $ancestor.StartsWith($item.FullName.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
                [void]$protectedDirectories.Add($ancestor)
                $ancestor = [IO.Path]::GetDirectoryName($ancestor)
            }
        }
    }

    $candidates = @($entries |
        Where-Object { -not $preservedPaths.Contains($_.FullName) -and -not $protectedDirectories.Contains($_.FullName) } |
        Sort-Object @{ Expression = { $_.FullName.Length }; Descending = $true }, @{ Expression = { $_.FullName.ToUpperInvariant() }; Descending = $false })
    $result.Planned = $candidates.Count
    $result.PlannedCount = $candidates.Count
    $result.Preserved = $preserved.Count
    $progressId = $null
    try {
        if ($candidates.Count -gt 0) {
            $progressId = Start-LauncherProgress -Activity $Activity -Status "0 of $($candidates.Count) items"
        }
        for ($index = 0; $index -lt $candidates.Count; $index++) {
            $entry = $candidates[$index]
            if ($null -ne $progressId -and ($index % 100 -eq 0 -or $index -eq $candidates.Count - 1)) {
                Update-LauncherProgress -Id $progressId -Activity $Activity -Status "$($index + 1) of $($candidates.Count): $($entry.Name)" -PercentComplete ([int](($index + 1) * 100 / [Math]::Max(1, $candidates.Count)))
            }
            if ($WhatIf) { continue }
            try {
                if ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) { Remove-Item -LiteralPath $entry.FullName -Force -Confirm:$false -ErrorAction Stop } else { Remove-DiligentPlannedEntry -Path $entry.FullName }
                [void]$removed.Add($entry.FullName)
            }
            catch {
                [void]$skipped.Add("$($entry.FullName) ($($_.Exception.Message))")
                Write-Info "Skipped locked or inaccessible path: $($entry.FullName) ($($_.Exception.Message))"
            }
        }
    }
    finally {
        if ($null -ne $progressId) { Complete-LauncherProgress -Id $progressId }
    }
    $result.Removed = $removed.Count
    $result.RemovedCount = $removed.Count
    $result.Skipped = $skipped.Count
    if ($Strict -and ($skipped.Count -gt 0 -or $enumerationErrors.Count -gt 0)) {
        throw "Removal of '$fullPath' was incomplete. Skipped $($skipped.Count) item(s) and encountered $($enumerationErrors.Count) enumeration error(s)."
    }
    return [pscustomobject]$result
}

function Remove-PathSafely {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [switch]$Recurse,
        [string[]]$PreserveNames = @('.gitkeep')
    )
    $result = Remove-LauncherPath -Path $Path -PreserveNames $PreserveNames -Activity "DILIGENT: remove $([IO.Path]::GetFileName($Path))"
    return $result.Skipped -eq 0 -and $result.EnumerationErrors.Count -eq 0
}

function Remove-CacheContents {
    param([Parameter(Mandatory = $true)][string]$RootPath)

    if (-not (Test-Path -LiteralPath $RootPath -ErrorAction SilentlyContinue)) {
        return 0
    }

    $skipped = 0
    $enumerationErrors = @()
    $items = @(Get-ChildItem -LiteralPath $RootPath -Force -ErrorAction SilentlyContinue -ErrorVariable enumerationErrors |
        Sort-Object @{ Expression = { $_.FullName.ToUpperInvariant() }; Descending = $false })
    $skipped += $enumerationErrors.Count
    foreach ($enumerationError in $enumerationErrors) {
        Write-Warning "Skipped inaccessible cache item below $RootPath ($($enumerationError.Exception.Message))"
    }
    for ($index = 0; $index -lt $items.Count; $index++) {
        $item = $items[$index]
        if ($item.Name -eq '.gitkeep') {
            continue
        }
        if (-not (Remove-PathSafely -Path $item.FullName -Recurse:$item.PSIsContainer -PreserveNames @())) {
            $skipped++
        }
    }
    return $skipped
}

function Clear-ApplicationCache {
    Import-DotEnv
    $targets = @(Get-DiligentCacheTargets -RepoRoot $RepoRoot -LocalAppData $env:LOCALAPPDATA -DataRoots (Get-DiligentDataRoots))
    Invoke-DiligentMaintenanceCleanup -Targets $targets -Description 'clear application caches and regenerable build output' -AllowedRoots (Get-DiligentDataRoots) | Out-Null
}

function Uninstall-Application {
    Import-DotEnv
    $dataRoots = @(Get-DiligentDataRoots)
    $products = @(Get-DiligentMsiProducts)
    $targets = @(Get-DiligentUninstallTargets -RepoRoot $RepoRoot -LocalAppData $env:LOCALAPPDATA -DataRoots $dataRoots)
    $plan = New-DiligentCleanupPlan -Targets $targets -AllowedRoots (Get-DiligentAllowedRoots -AdditionalRoots $dataRoots)
    Write-DiligentCleanupPlan -Plan $plan
    Write-Host '[PLAN] Registered DILIGENT MSI products:' -ForegroundColor Cyan
    if ($products.Count -eq 0) { Write-Info 'No matching DILIGENT Clinical Copilot MSI registration was found.' }
    foreach ($product in $products) {
        $location = if ($product.InstallLocation) { "; install location: $($product.InstallLocation)" } else { '' }
        Write-Host "  [$($product.DisplayName)] $($product.ProductCode)$location" -ForegroundColor Gray
    }
    if ($DryRun) {
        $dryResult = Invoke-DiligentCleanupPlan -Plan $plan -DryRun
        Write-DiligentCleanupResult -Result $dryResult
        Write-Ok 'Dry run: registered MSI products and listed files were left unchanged.'
        return
    }
    Assert-DiligentStoppedForCleanup
    if (-not (Confirm-DestructiveAction 'uninstall DILIGENT MSI products and remove launcher-managed runtimes, caches, logs, dependencies, and build outputs')) { return }
    Assert-DiligentStoppedForCleanup

    $msiFailures = [Collections.Generic.List[string]]::new()
    foreach ($product in $products) {
        $outcome = Invoke-DiligentMsiUninstall -Product $product
        if (-not $outcome.Success) { [void]$msiFailures.Add("$($product.DisplayName) $($product.ProductCode) ($($outcome.Message))") }
        elseif ($outcome.RestartRequired) { Write-Info "Uninstalled $($product.DisplayName); Windows reports that a restart is required." }
        else { Write-Ok "Uninstalled $($product.DisplayName)." }
    }
    $result = Invoke-DiligentCleanupPlan -Plan $plan
    Write-DiligentCleanupResult -Result $result
    foreach ($failure in $msiFailures) { Write-Fatal "MSI uninstall failed: $failure" }
    if ($result.Failed.Count -gt 0 -or $msiFailures.Count -gt 0) {
        throw "Uninstall was incomplete: $($result.Failed.Count) filesystem target(s) and $($msiFailures.Count) MSI product(s) failed. Persistent user data was preserved."
    }
    Write-Ok 'DILIGENT MSI registrations, launcher runtimes, generated outputs, packaged caches, and application logs were removed. Persistent user data and source files were preserved.'
}

function Resolve-LauncherPath {
    param([Parameter(Mandatory = $true)][string]$Path)

    $expandedPath = [Environment]::ExpandEnvironmentVariables($Path.Trim())
    if ([IO.Path]::IsPathRooted($expandedPath)) {
        return [IO.Path]::GetFullPath($expandedPath)
    }
    return [IO.Path]::GetFullPath((Join-Path $RepoRoot $expandedPath))
}

function Remove-AllData {
    Import-DotEnv
    $dataRoots = @(Get-DiligentDataRoots)
    $targets = [Collections.Generic.List[object]]::new()
    $additionalRoots = [Collections.Generic.List[string]]::new()
    $externalDatabase = $false
    $configWarnings = [Collections.Generic.List[string]]::new()
    [void]$targets.Add([pscustomobject]@{ Path = $EnvFile; Label = 'Source-mode local settings' })

    foreach ($dataRoot in $dataRoots) {
        [void]$additionalRoots.Add($dataRoot)
        foreach ($target in @(
            [pscustomobject]@{ Path = (Join-Path $dataRoot 'database_config.json'); Label = 'Database connection settings' },
            [pscustomobject]@{ Path = (Join-Path $dataRoot 'access-key-material.json'); Label = 'Access-key material' },
            [pscustomobject]@{ Path = (Join-Path $dataRoot 'settings/.env'); Label = 'Packaged local settings' },
            [pscustomobject]@{ Path = (Join-Path $dataRoot 'sources/archives'); Label = 'Downloaded source archives' },
            [pscustomobject]@{ Path = (Join-Path $dataRoot 'sources/documents'); Label = 'User source documents' },
            [pscustomobject]@{ Path = (Join-Path $dataRoot 'sources/vectors'); Label = 'Generated vector index' },
            [pscustomobject]@{ Path = (Join-Path $dataRoot 'exports'); Label = 'User exports' },
            [pscustomobject]@{ Path = (Join-Path $dataRoot 'state'); Label = 'Runtime state' }
        )) { [void]$targets.Add($target) }

        $databaseConfigPath = Join-Path $dataRoot 'database_config.json'
        $sqlitePath = Join-Path $dataRoot 'database.db'
        if (Test-Path -LiteralPath $databaseConfigPath -PathType Leaf) {
            try {
                $databaseConfig = Get-Content -LiteralPath $databaseConfigPath -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop
                $databaseSettings = $databaseConfig.database
                if ($databaseSettings.backend -eq 'postgresql') {
                    $externalDatabase = $true
                    $sqlitePath = $null
                } elseif ($databaseSettings.sqlite_path) {
                    $configuredPath = [Environment]::ExpandEnvironmentVariables(([string]$databaseSettings.sqlite_path).Trim())
                    $sqlitePath = if ([IO.Path]::IsPathRooted($configuredPath)) { [IO.Path]::GetFullPath($configuredPath) } else { [IO.Path]::GetFullPath((Join-Path $dataRoot $configuredPath)) }
                }
            } catch {
                [void]$configWarnings.Add("Could not read '$databaseConfigPath'; the SQLite database was preserved. $($_.Exception.Message)")
                $sqlitePath = $null
            }
        }
        if ($sqlitePath) {
            $databaseDirectory = [IO.Path]::GetDirectoryName($sqlitePath)
            if ($databaseDirectory) { [void]$additionalRoots.Add($databaseDirectory) }
            foreach ($databaseTarget in @($sqlitePath, "$sqlitePath-wal", "$sqlitePath-shm", "$sqlitePath-journal")) {
                [void]$targets.Add([pscustomobject]@{ Path = $databaseTarget; Label = 'Configured SQLite database and sidecar' })
            }
        }
    }

    $localAppRoot = Get-DiligentLocalAppRoot
    if ($localAppRoot) {
        [void]$targets.Add([pscustomobject]@{ Path = (Join-Path $localAppRoot 'data/cache/logs'); Label = 'Packaged application logs' })
    }
    if ($env:DILIGENT_ACCESS_KEY_MATERIAL_FILE) {
        $keyPath = Resolve-LauncherPath -Path $env:DILIGENT_ACCESS_KEY_MATERIAL_FILE
        [void]$targets.Add([pscustomobject]@{ Path = $keyPath; Label = 'Configured access-key material' })
        $keyDirectory = [IO.Path]::GetDirectoryName($keyPath)
        if ($keyDirectory) { [void]$additionalRoots.Add($keyDirectory) }
    }
    [void]$targets.Add([pscustomobject]@{ Path = (Join-Path $RuntimeCacheDir 'logs'); Label = 'Source-mode application logs' })

    foreach ($warning in $configWarnings) { Write-Info $warning }
    if ($externalDatabase) { Write-Info 'PostgreSQL is configured; its remote database contents will not be modified.' }
    Invoke-DiligentMaintenanceCleanup -Targets $targets.ToArray() -AllowedRoots ($additionalRoots.ToArray()) -Description 'remove all local DILIGENT user data' | Out-Null
}

# ============================================================
# Desktop release management
# ============================================================
function Read-InstallationType {
    Write-Host '  [1] Development - include Ruff, Pyright, and pytest'
    Write-Host '  [2] Standard    - install runtime dependencies only'
    $selection = (Read-Host '  Select installation profile [1-2]').Trim()
    switch ($selection) {
        '1' { return 'Development' }
        '2' { return 'Standard' }
        default { throw 'Invalid installation type. Enter 1 for Development or 2 for Standard.' }
    }
}

function Assert-DesktopParameterContract {
    param([switch]$Interactive)

    if ($OfflineWebView2 -and $Action -ne 'BuildDesktopRelease') {
        throw '-OfflineWebView2 is valid only with BuildDesktopRelease'
    }
    if ($OfflineWebView2 -and $DesktopTarget -eq 'Portable') {
        throw '-OfflineWebView2 requires an MSI target'
    }
    if ($AllDesktopReleases -and $Action -ne 'RemoveDesktopRelease' -and -not $Interactive) {
        throw '-AllDesktopReleases is valid only with RemoveDesktopRelease'
    }
    if ($Action -eq 'RemoveDesktopRelease' -and -not $AllDesktopReleases -and -not $Version -and -not $Interactive) {
        throw 'RemoveDesktopRelease requires -Version or -AllDesktopReleases'
    }
}

function Get-DesktopReleaseArtifactPaths {
    param([Parameter(Mandatory = $true)][string]$Version)
    $prefix = "DILIGENT-v$Version-windows-x64"
    return [pscustomobject]@{
        Portable = Join-Path $DesktopArtifactsDir "$prefix-portable.exe"
        Msi = Join-Path $DesktopArtifactsDir "$prefix.msi"
        Checksum = Join-Path $DesktopArtifactsDir "$prefix.sha256"
    }
}

function Resolve-DesktopReleaseVersion {
    if ($Version) {
        return $Version
    }
    $packagePath = Join-Path $ClientDir 'package.json'
    $defaultVersion = ((Get-Content -LiteralPath $packagePath -Raw | ConvertFrom-Json).version)
    $entered = Read-Host "Release version [$defaultVersion]"
    $resolved = if ([string]::IsNullOrWhiteSpace($entered)) { $defaultVersion } else { $entered.Trim() }
    if ($resolved -notmatch '^\d+\.\d+\.\d+$') {
        throw 'Release version must use major.minor.patch format'
    }
    return $resolved
}

function Assert-DesktopReleaseVersion {
    param([Parameter(Mandatory = $true)][string]$ExpectedVersion)

    $jsonManifests = @(
        (Join-Path $ClientDir 'package.json'),
        (Join-Path $DesktopDir 'package.json')
    )
    foreach ($path in $jsonManifests) {
        $actual = (Get-Content -LiteralPath $path -Raw | ConvertFrom-Json).version
        if ($actual -ne $ExpectedVersion) {
            throw "Version mismatch in ${path}: expected $ExpectedVersion, found $actual"
        }
    }

    $textManifests = @(
        [pscustomobject]@{ Path = (Join-Path $ServerDir 'pyproject.toml'); Pattern = '(?m)^version\s*=\s*"([^"]+)"' },
        [pscustomobject]@{ Path = (Join-Path $DesktopTauriDir 'Cargo.toml'); Pattern = '(?m)^version\s*=\s*"([^"]+)"' },
        [pscustomobject]@{ Path = (Join-Path $DesktopTauriDir 'tauri.conf.json'); Pattern = '"version"\s*:\s*"([^"]+)"' }
    )
    foreach ($manifest in $textManifests) {
        $content = Get-Content -LiteralPath $manifest.Path -Raw
        $match = [regex]::Match($content, $manifest.Pattern)
        if (-not $match.Success -or $match.Groups[1].Value -ne $ExpectedVersion) {
            throw "Version mismatch in $($manifest.Path): expected $ExpectedVersion"
        }
    }

    $lockFiles = @(
        [pscustomobject]@{ Path = (Join-Path $ServerDir 'uv.lock'); Pattern = '(?ms)\[\[package\]\]\s*name = "diligent"\s*version = "([^"]+)"' },
        [pscustomobject]@{ Path = (Join-Path $DesktopTauriDir 'Cargo.lock'); Pattern = '(?ms)name = "diligent-desktop"\s*version = "([^"]+)"' }
    )
    foreach ($lock in $lockFiles) {
        $content = Get-Content -LiteralPath $lock.Path -Raw
        $match = [regex]::Match($content, $lock.Pattern)
        if (-not $match.Success -or $match.Groups[1].Value -ne $ExpectedVersion) {
            throw "Version mismatch in $($lock.Path): expected $ExpectedVersion"
        }
    }
    Write-Ok "Release version contract verified: $ExpectedVersion"
}

function Get-RepositoryCommit {
    $commit = (& git -C $RepoRoot rev-parse HEAD).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $commit) { throw 'Unable to resolve the repository commit SHA' }
    return $commit
}

function Assert-CleanReleaseTree {
    $status = @(git -C $RepoRoot status --porcelain --untracked-files=all)
    if ($status.Count -gt 0 -and -not $AllowDirtyTree) {
        throw 'Desktop release builds require a clean worktree. Supply -AllowDirtyTree to record a dirty build explicitly.'
    }
    return ($status.Count -gt 0)
}

function Assert-DesktopBuildHost {
    if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64' -or [Environment]::Is64BitOperatingSystem -ne $true) {
        throw 'Desktop releases require a Windows x64 build host'
    }
    foreach ($tool in @('cargo', 'rustc')) {
        if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
            throw "Required desktop build tool is missing: $tool"
        }
    }
    if (-not (Get-Command msbuild -ErrorAction SilentlyContinue) -and -not $env:VisualStudioVersion) {
        Write-Info 'MSBuild was not found on PATH; Tauri will use the configured Visual Studio toolchain if available.'
    }
    $rustHost = (& rustc -vV | Select-String '^host:').ToString()
    if ($rustHost -notmatch [regex]::Escape($DesktopTargetTriple)) {
        throw "Rust host must be $DesktopTargetTriple; found $rustHost"
    }
    $actualRustVersion = (& rustc --version).Trim()
    if ($actualRustVersion -notmatch "^rustc $([regex]::Escape($RustVersion))(?:\s|$)") {
        throw "Rust release builds require rustc $RustVersion; found $actualRustVersion"
    }
}

function Initialize-DesktopBuildDependencies {
    Install-ApplicationDependencies -BuildFrontend $false -DesktopBuild
    if (-not (Test-Path -LiteralPath $DesktopTauriCli)) {
        Invoke-Checked -FilePath $DesktopNpmCmd -WorkingDirectory $DesktopDir -ArgumentList @(
            'ci', '--ignore-scripts', '--no-audit', '--no-fund'
        )
    }
}

function Build-DesktopFrontend {
    $previousCi = $env:CI
    $env:CI = '1'
    try {
        Build-Frontend
    }
    finally {
        if ($null -eq $previousCi) { Remove-Item Env:CI -ErrorAction SilentlyContinue } else { $env:CI = $previousCi }
    }
}

function Build-DesktopBackend {
    param([Parameter(Mandatory = $true)][string]$StageRoot)
    $distPath = Join-Path $StageRoot 'backend'
    $workPath = Join-Path $DesktopBuildDir 'pyinstaller-work'
    New-Item -ItemType Directory -Path $distPath, $workPath -Force | Out-Null
    $sourceEpoch = (& git -C $RepoRoot log -1 --format=%ct).Trim()
    if ($LASTEXITCODE -ne 0 -or $sourceEpoch -notmatch '^\d+$') {
        throw 'Unable to resolve the source commit timestamp for the frozen backend.'
    }
    $previousHashSeed = $env:PYTHONHASHSEED
    $previousSourceEpoch = $env:SOURCE_DATE_EPOCH
    try {
        $env:PYTHONHASHSEED = '0'
        $env:SOURCE_DATE_EPOCH = $sourceEpoch
        Invoke-Checked -FilePath $VenvPython -WorkingDirectory $RepoRoot -ArgumentList @(
            (Join-Path $DesktopDir 'build/run_pyinstaller.py'), '--noconfirm', '--clean', '--distpath', $distPath,
            '--workpath', $workPath,
            (Join-Path $DesktopDir 'build/diligent_backend.spec')
        )
    }
    finally {
        $env:PYTHONHASHSEED = $previousHashSeed
        $env:SOURCE_DATE_EPOCH = $previousSourceEpoch
    }
    $backendRoot = Join-Path $distPath 'DILIGENTBackend'
    $backendExecutable = Join-Path $backendRoot 'DILIGENTBackend.exe'
    if (-not (Test-Path -LiteralPath $backendExecutable)) { throw "Frozen backend was not created: $backendExecutable" }
    Copy-Item -Path (Join-Path $backendRoot '*') -Destination $distPath -Recurse -Force
    [void](Remove-LauncherPath -Path $backendRoot -Activity 'DILIGENT: remove frozen backend staging' -Strict)
}

function Test-FrozenBackend {
    param([Parameter(Mandatory = $true)][string]$StageRoot, [Parameter(Mandatory = $true)][string]$Version)
    $backendRoot = Join-Path $StageRoot 'runtime-stage/backend'
    $backend = Join-Path $backendRoot 'DILIGENTBackend.exe'
    $dataRoot = Join-Path $StageRoot 'frozen-data'
    $readyFile = Join-Path $dataRoot 'state/ready.json'
    $qaRoot = Join-Path $RepoRoot 'assets/QA/desktop/launcher-logs'
    $stdoutPath = Join-Path $qaRoot 'launcher-frozen-backend.stdout.log'
    $stderrPath = Join-Path $qaRoot 'launcher-frozen-backend.stderr.log'
    New-Item -ItemType Directory -Path $qaRoot -Force | Out-Null
    New-Item -ItemType Directory -Path (Split-Path -Parent $readyFile), $dataRoot -Force | Out-Null
    $psi = [Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = $backend
    $psi.Arguments = "--ready-file `"$readyFile`" --host 127.0.0.1"
    $psi.WorkingDirectory = $backendRoot
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $sessionSecret = [guid]::NewGuid().ToString('N')
    foreach ($pair in @{
        DILIGENT_DESKTOP='true'; DILIGENT_DESKTOP_SESSION_SECRET=$sessionSecret; DILIGENT_RELEASE_VERSION=$Version; DILIGENT_RUNTIME_ROOT=(Join-Path $StageRoot 'runtime-stage')
        DILIGENT_DATA_ROOT=$dataRoot
        DILIGENT_ACCESS_KEY_MATERIAL_FILE=(Join-Path $dataRoot 'access-key-material.json')
    }.GetEnumerator()) { $psi.Environment[$pair.Key] = [string]$pair.Value }
    $process = [Diagnostics.Process]::new()
    $process.StartInfo = $psi
    $stdoutTask = $null
    $stderrTask = $null
    try {
        if (-not $process.Start()) { throw 'Frozen backend did not start' }
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        $ready = $null
        for ($attempt = 0; $attempt -lt 120 -and $null -eq $ready; $attempt++) {
            if (Test-Path -LiteralPath $readyFile) { $ready = Get-Content -LiteralPath $readyFile -Raw | ConvertFrom-Json }
            elseif ($process.HasExited) { throw 'Frozen backend exited before its ready file appeared' }
            if ($null -eq $ready) { Start-Sleep -Milliseconds 500 }
        }
        if ($null -eq $ready) { throw 'Frozen backend ready-file timeout' }
        $baseUrl = "http://127.0.0.1:$($ready.port)"
        if (-not (Invoke-HealthCheck -Url "$baseUrl/api/health" -Attempts 60 -DelaySeconds 1)) {
            $process.Refresh()
            $exitState = if ($process.HasExited) { "exited with code $($process.ExitCode)" } else { 'still running' }
            throw "Frozen backend health check failed; process was $exitState"
        }
        $preflight = Invoke-WebRequest -UseBasicParsing -Uri "$baseUrl/api/model-config" -Method Options `
            -Headers @{
                Origin = 'http://tauri.localhost'
                'Access-Control-Request-Method' = 'GET'
                'Access-Control-Request-Headers' = 'x-diligent-desktop-session'
            } -TimeoutSec 5
        if ($preflight.StatusCode -ne 200 -or $preflight.Headers['Access-Control-Allow-Origin'] -ne 'http://tauri.localhost') {
            throw 'Frozen backend did not allow the packaged Tauri origin preflight'
        }
        $unauthorizedStatus = 0
        try {
            Invoke-WebRequest -UseBasicParsing -Uri "$baseUrl/api/model-config" -TimeoutSec 5 | Out-Null
        }
        catch {
            $unauthorizedStatus = [int]$_.Exception.Response.StatusCode.value__
        }
        if ($unauthorizedStatus -ne 401) { throw "Frozen backend unauthorized API check returned $unauthorizedStatus" }
        $bootstrapHeaders = @{ Origin = 'http://tauri.localhost' }
        Invoke-WebRequest -UseBasicParsing -Uri "$baseUrl/api/desktop/bootstrap" -Method Post `
            -Headers $bootstrapHeaders -ContentType 'application/json' -Body (@{ token = $sessionSecret } | ConvertTo-Json) `
            -TimeoutSec 5 | Out-Null
        $invalidHeaders = @{ Origin = 'http://tauri.localhost'; 'X-DILIGENT-Desktop-Session' = 'invalid' }
        $invalidSessionStatus = 0
        try {
            Invoke-WebRequest -UseBasicParsing -Uri "$baseUrl/api/model-config" -Headers $invalidHeaders -TimeoutSec 5 | Out-Null
        }
        catch {
            $invalidSessionStatus = [int]$_.Exception.Response.StatusCode.value__
        }
        if ($invalidSessionStatus -ne 401) { throw "Frozen backend invalid session check returned $invalidSessionStatus" }
        $desktopSessionHeaders = @{ Origin = 'http://tauri.localhost'; 'X-DILIGENT-Desktop-Session' = $sessionSecret }
        $authorizedConfig = Invoke-WebRequest -UseBasicParsing -Uri "$baseUrl/api/model-config" `
            -Headers $desktopSessionHeaders -TimeoutSec 30
        if ($authorizedConfig.StatusCode -ne 200) { throw 'Frozen backend authorized model-config check failed' }
        $databasePath = Join-Path $dataRoot 'database.db'
        if (-not (Test-Path -LiteralPath $databasePath -PathType Leaf)) {
            throw 'Frozen backend did not create its SQLite database during startup'
        }
        if ((Get-Item -LiteralPath $databasePath).Length -le 0) {
            throw 'Frozen backend created an empty SQLite database during startup'
        }
        $shutdown = Invoke-WebRequest -UseBasicParsing -Uri "$baseUrl/api/desktop/shutdown" -Method Post `
            -Headers $desktopSessionHeaders -ContentType 'application/json' -Body '{}' -TimeoutSec 5
        if ($shutdown.StatusCode -ne 202) { throw 'Frozen backend rejected its authenticated shutdown request' }
        if (-not $process.WaitForExit(10000)) { throw 'Frozen backend did not stop through the graceful shutdown route' }
        Write-Ok 'Frozen backend smoke passed: exact-origin CORS, header session, API access, first-run database, and graceful shutdown'
    }
    finally {
        if ($process -and -not $process.HasExited) { $process.Kill(); $process.WaitForExit(10000) | Out-Null }
        if ($stdoutTask) { $stdoutTask.Result | Set-Content -LiteralPath $stdoutPath -Encoding utf8 }
        if ($stderrTask) { $stderrTask.Result | Set-Content -LiteralPath $stderrPath -Encoding utf8 }
        [void](Remove-LauncherPath -Path $dataRoot -Activity 'DILIGENT: remove frozen backend test data')
    }
}

function New-DesktopRuntimeArchive {
    param([Parameter(Mandatory = $true)][string]$StageRoot, [Parameter(Mandatory = $true)][string]$Version, [Parameter(Mandatory = $true)][bool]$DirtyTree)
    $payloadRoot = Join-Path $StageRoot 'runtime-stage'
    New-Item -ItemType Directory -Path $payloadRoot -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $StageRoot 'backend') -Destination (Join-Path $payloadRoot 'backend') -Recurse
    foreach ($relative in @('data/catalogs', 'settings')) {
        New-Item -ItemType Directory -Path (Join-Path $payloadRoot $relative) -Force | Out-Null
    }
    Copy-Item -Path (Join-Path $RepoRoot 'data/catalogs/*') -Destination (Join-Path $payloadRoot 'data/catalogs') -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $RepoRoot 'settings/.env.example') -Destination (Join-Path $payloadRoot 'settings/.env.example')
    $runtimeOutput = Join-Path $StageRoot 'runtime/diligent-runtime.zip'
    $manifestOutput = Join-Path $StageRoot 'runtime/runtime-manifest.json'
    New-Item -ItemType Directory -Path (Split-Path -Parent $runtimeOutput) -Force | Out-Null
    $clientVersion = ((Get-Content -LiteralPath (Join-Path $ClientDir 'package.json') -Raw | ConvertFrom-Json).version)
    Invoke-Checked -FilePath $VenvPython -WorkingDirectory $RepoRoot -ArgumentList @(
        (Join-Path $DesktopDir 'build/create_runtime_bundle.py'), '--staging', $payloadRoot, '--version', $Version,
        '--output', $runtimeOutput, '--manifest', $manifestOutput, '--python-version', (& $VenvPython --version),
        '--pyinstaller-version', $PyInstallerVersion, '--tauri-version', '2.11.5', '--frontend-package-version', $clientVersion,
        '--source-commit-sha', (Get-RepositoryCommit), '--dirty-tree', ([string]$DirtyTree)
    )
    Invoke-Checked -FilePath $VenvPython -WorkingDirectory $RepoRoot -ArgumentList @(
        (Join-Path $DesktopDir 'build/validate_runtime_archive.py'), '--archive', $runtimeOutput, '--version', $Version
    )
    $env:DILIGENT_RUNTIME_ARCHIVE = $runtimeOutput
    Write-Info "Runtime archive is ready for OUT_DIR embedding: $runtimeOutput"
}

function New-TauriFrontendAssets {
    param([Parameter(Mandatory = $true)][string]$StageRoot)
    $frontendRoot = Join-Path $StageRoot 'tauri-frontend'
    $frontendOutputRoot = Join-Path $script:DesktopFrontendOutputDir 'browser'
    if (-not (Test-Path -LiteralPath (Join-Path $frontendOutputRoot 'index.html') -PathType Leaf)) {
        throw "Desktop Angular build is missing its entry page: $frontendOutputRoot"
    }
    New-Item -ItemType Directory -Path $frontendRoot -Force | Out-Null
    Copy-Item -Path (Join-Path $frontendOutputRoot '*') -Destination $frontendRoot -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $script:DesktopFrontendOutputDir '3rdpartylicenses.txt') -Destination $frontendRoot -ErrorAction Stop
    Copy-Item -LiteralPath (Join-Path $RepoRoot 'LICENSE') -Destination $frontendRoot -ErrorAction Stop
    Copy-Item -LiteralPath (Join-Path $DesktopDir 'splash/index.html') -Destination (Join-Path $frontendRoot 'splash.html') -Force
    if (-not (Test-Path -LiteralPath (Join-Path $frontendRoot 'splash.html') -PathType Leaf)) {
        throw 'Tauri startup splash was not staged with the Angular assets.'
    }
    return $frontendRoot
}

function New-TauriReleaseConfiguration {
    param([Parameter(Mandatory = $true)][string]$Version, [Parameter(Mandatory = $true)][string]$FrontendOutputDir)
    $configuration = Get-Content -LiteralPath (Join-Path $DesktopTauriDir 'tauri.conf.json') -Raw | ConvertFrom-Json
    $configuration.version = $Version
    # Tauri parses an absolute Windows path (drive letter) as a URL and embeds nothing, so use a path relative to src-tauri.
    $configuration.build.frontendDist = [IO.Path]::GetRelativePath($DesktopTauriDir, [IO.Path]::GetFullPath($FrontendOutputDir)).Replace('\', '/')
    $configuration.bundle | Add-Member -MemberType NoteProperty -Name 'icon' -Value @(
        (Join-Path $DesktopTauriDir 'icons/icon.ico'),
        (Join-Path $DesktopTauriDir 'icons/32x32.png'),
        (Join-Path $DesktopTauriDir 'icons/128x128.png'),
        (Join-Path $DesktopTauriDir 'icons/128x128@2x.png')
    ) -Force
    $configuration.bundle.windows.webviewInstallMode.type = if ($OfflineWebView2) { 'offlineInstaller' } else { 'embedBootstrapper' }
    $path = Join-Path $DesktopBuildDir "tauri-$Version-$PID.json"
    $configuration | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $path -Encoding utf8
    return $path
}

function Build-TauriApplication {
    param([Parameter(Mandatory = $true)][string]$ConfigurationPath, [Parameter(Mandatory = $true)][string]$Version)
    if ([string]::IsNullOrWhiteSpace($env:CARGO_BUILD_JOBS)) {
        $env:CARGO_BUILD_JOBS = '1'
        Write-Info 'Using one Cargo build job to keep release compilation within host memory limits.'
    }
    Invoke-Checked -FilePath $DesktopTauriCli -WorkingDirectory $DesktopDir -ArgumentList @(
        'build', '--target', $DesktopTargetTriple, '--config', $ConfigurationPath, '--no-bundle'
    )
    if ($DesktopTarget -in @('Msi', 'All')) {
        Invoke-Checked -FilePath $DesktopTauriCli -WorkingDirectory $DesktopDir -ArgumentList @(
            'bundle', '--target', $DesktopTargetTriple, '--config', $ConfigurationPath, '--bundles', 'msi'
        )
    }
}

function Test-PortableDesktopArtifact {
    param([Parameter(Mandatory = $true)][string]$Path)
    if (-not (Test-Path -LiteralPath $Path) -or (Get-Item -LiteralPath $Path).Length -lt 1MB) { throw "Portable desktop artifact is missing or unexpectedly small: $Path" }
    $stream = [IO.File]::OpenRead($Path)
    try {
        $reader = [IO.BinaryReader]::new($stream)
        if ($reader.ReadUInt16() -ne 0x5A4D) { throw 'Portable artifact is not a PE executable' }
        $stream.Seek(0x3C, [IO.SeekOrigin]::Begin) | Out-Null
        $peOffset = $reader.ReadInt32()
        $stream.Seek($peOffset, [IO.SeekOrigin]::Begin) | Out-Null
        if ($reader.ReadUInt32() -ne 0x00004550) { throw 'Portable artifact has an invalid PE signature' }
        if ($reader.ReadUInt16() -ne 0x8664) { throw 'Portable artifact is not AMD64' }
    }
    finally {
        $stream.Dispose()
    }
}

function Test-MsiMetadata {
    param([Parameter(Mandatory = $true)][string]$Path)
    if (-not (Test-Path -LiteralPath $Path) -or (Get-Item -LiteralPath $Path).Length -lt 1KB) { throw "MSI artifact is missing or unexpectedly small: $Path" }
    $installer = New-Object -ComObject WindowsInstaller.Installer
    $database = $null
    try {
        $database = $installer.OpenDatabase($Path, 0)
        $manufacturerView = $database.OpenView("SELECT `Value` FROM `Property` WHERE `Property`='Manufacturer'")
        $manufacturerView.Execute()
        $manufacturerRecord = $manufacturerView.Fetch()
        $manufacturer = if ($null -eq $manufacturerRecord) { '' } else { $manufacturerRecord.StringData(1) }
        $upgradeView = $database.OpenView('SELECT DISTINCT UpgradeCode FROM Upgrade')
        $upgradeView.Execute()
        $upgradeRecord = $upgradeView.Fetch()
        $upgradeCode = if ($null -eq $upgradeRecord) { '' } else { $upgradeRecord.StringData(1) }
        if ($manufacturer -ne 'CTCycle') { throw "MSI Manufacturer must be CTCycle; found $manufacturer" }
        if ($upgradeCode.Trim('{}').ToUpperInvariant() -ne '2CF8EF35-4160-59EB-89D8-01EC7D19A887') {
            throw "MSI UpgradeCode did not preserve the release identity: $upgradeCode"
        }
    }
    finally {
        if ($database) { [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($database) }
        if ($installer) { [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($installer) }
    }
}

function Copy-DesktopArtifact {
    param(
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$Destination
    )
    if (Test-Path -LiteralPath $Destination -PathType Leaf) {
        $sourceHash = (Get-FileHash -LiteralPath $Source -Algorithm SHA256).Hash.ToLowerInvariant()
        $destinationHash = (Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($sourceHash -eq $destinationHash) {
            Write-Info "Keeping byte-identical existing release artifact: $Destination"
            return
        }
        throw "Refusing to overwrite a non-identical release artifact: $Destination"
    }
    Copy-Item -LiteralPath $Source -Destination $Destination
}

function Publish-DesktopArtifacts {
    param([Parameter(Mandatory = $true)][string]$Version)
    New-Item -ItemType Directory -Path $DesktopArtifactsDir -Force | Out-Null
    $paths = Get-DesktopReleaseArtifactPaths -Version $Version
    $portable = $paths.Portable
    $msi = $paths.Msi
    $rawExe = Join-Path $CargoTargetDir "$DesktopTargetTriple/release/diligent-desktop.exe"
    if ($DesktopTarget -in @('Portable', 'All')) {
        if (-not (Test-Path -LiteralPath $rawExe -PathType Leaf)) { throw "Tauri x64 raw executable was not found: $rawExe" }
        Copy-DesktopArtifact -Source $rawExe -Destination $portable
        Test-PortableDesktopArtifact -Path $portable
    }
    if ($DesktopTarget -in @('Msi', 'All')) {
        $msiName = "DILIGENT Clinical Copilot_${Version}_x64_en-US.msi"
        $builtMsi = Join-Path $CargoTargetDir "$DesktopTargetTriple/release/bundle/msi/$msiName"
        if (-not (Test-Path -LiteralPath $builtMsi -PathType Leaf)) { throw "Tauri x64 MSI artifact was not found: $builtMsi" }
        Copy-DesktopArtifact -Source $builtMsi -Destination $msi
        Test-MsiMetadata -Path $msi
    }
    Write-DesktopChecksums -Version $Version
}

function Write-DesktopChecksums {
    param([Parameter(Mandatory = $true)][string]$Version)
    $paths = Get-DesktopReleaseArtifactPaths -Version $Version
    $entries = @()
    foreach ($artifact in @(
        [pscustomobject]@{ Name = (Split-Path -Leaf $paths.Portable); Path = $paths.Portable }
        [pscustomobject]@{ Name = (Split-Path -Leaf $paths.Msi); Path = $paths.Msi }
    )) {
        if (Test-Path -LiteralPath $artifact.Path -PathType Leaf) {
            $entries += [pscustomobject]@{
                Name = $artifact.Name
                Hash = (Get-FileHash -LiteralPath $artifact.Path -Algorithm SHA256).Hash.ToLowerInvariant()
            }
        }
    }
    if ($entries.Count -eq 0) {
        throw "No desktop release artifacts exist for version $Version"
    }
    $lines = foreach ($entry in $entries) {
        "SHA256  $($entry.Name)"
        "$($entry.Hash)  $($entry.Name)"
    }
    Set-Content -LiteralPath $paths.Checksum -Value $lines -Encoding ascii
}

function Build-DesktopRelease {
    Assert-DesktopParameterContract
    $resolvedVersion = Resolve-DesktopReleaseVersion
    Assert-DesktopReleaseVersion -ExpectedVersion $resolvedVersion
    $dirtyTree = Assert-CleanReleaseTree
    Assert-DesktopBuildHost
    $stageRoot = Join-Path $DesktopStageRoot "$resolvedVersion/$PID"
    New-Item -ItemType Directory -Path $stageRoot -Force | Out-Null
    $script:DesktopFrontendOutputDir = Join-Path $stageRoot 'frontend-dist'
    try {
        Initialize-DesktopBuildDependencies
        Build-DesktopFrontend
        $tauriFrontendRoot = New-TauriFrontendAssets -StageRoot $stageRoot
        Build-DesktopBackend -StageRoot $stageRoot
        New-DesktopRuntimeArchive -StageRoot $stageRoot -Version $resolvedVersion -DirtyTree $dirtyTree
        Test-FrozenBackend -StageRoot $stageRoot -Version $resolvedVersion
        $configuration = New-TauriReleaseConfiguration -Version $resolvedVersion -FrontendOutputDir $tauriFrontendRoot
        Build-TauriApplication -ConfigurationPath $configuration -Version $resolvedVersion
        Publish-DesktopArtifacts -Version $resolvedVersion
        Write-Ok "Desktop release $resolvedVersion built under $DesktopArtifactsDir"
    }
    finally {
        if (Test-Path -LiteralPath $stageRoot) { [void](Remove-LauncherPath -Path $stageRoot -Activity 'DILIGENT: remove desktop build staging') }
        $script:DesktopFrontendOutputDir = $null
    }
}

function Get-DesktopReleaseVersions {
    if (-not (Test-Path -LiteralPath $DesktopArtifactsDir)) { return @() }
    Get-ChildItem -LiteralPath $DesktopArtifactsDir -File | ForEach-Object {
        if ($_.Name -match '^DILIGENT-v(\d+\.\d+\.\d+)-windows-x64') { $Matches[1] }
    } | Sort-Object -Unique
}

function Remove-DesktopGeneratedState {
    foreach ($target in @($DesktopBuildDir, $CargoTargetDir, (Join-Path $DesktopDir 'node_modules'))) {
        if (Test-Path -LiteralPath $target) { [void](Remove-LauncherPath -Path $target -Activity "DILIGENT: remove desktop state $([IO.Path]::GetFileName($target))" -Strict) }
    }
}

function Remove-DesktopRelease {
    param(
        [ValidateSet('Portable', 'Msi', 'Checksum', 'All')]
        [string]$ArtifactTarget,
        [switch]$AllVersions,
        [switch]$Interactive
    )

    Assert-DesktopParameterContract -Interactive:$Interactive
    if (-not (Confirm-DestructiveAction 'remove selected desktop release artifacts')) { return }
    $selectedTarget = if ($ArtifactTarget) { $ArtifactTarget } else { $DesktopTarget }
    $removeAllVersions = $AllVersions -or $AllDesktopReleases
    $removeBuildState = $removeAllVersions -or $selectedTarget -eq 'All'
    if ($removeAllVersions) {
        if (Test-Path -LiteralPath $DesktopArtifactsDir) { Get-ChildItem -LiteralPath $DesktopArtifactsDir -File | Where-Object Name -match '^DILIGENT-v\d+\.\d+\.\d+-windows-x64' | Remove-Item -Force }
    }
    else {
        $resolvedVersion = if ($Version) { $Version } else { Resolve-DesktopReleaseVersion }
        $paths = Get-DesktopReleaseArtifactPaths -Version $resolvedVersion
        $targets = switch ($selectedTarget) {
            'Portable' { @($paths.Portable) }
            'Msi' { @($paths.Msi) }
            'Checksum' { @($paths.Checksum) }
            'All' { @($paths.Portable, $paths.Msi, $paths.Checksum) }
        }
        foreach ($target in $targets) {
            if (Test-Path -LiteralPath $target -PathType Leaf) { Remove-Item -LiteralPath $target -Force }
        }
        if ($selectedTarget -in @('Portable', 'Msi')) {
            if ((Test-Path -LiteralPath $paths.Portable -PathType Leaf) -or (Test-Path -LiteralPath $paths.Msi -PathType Leaf)) {
                Write-DesktopChecksums -Version $resolvedVersion
            }
            elseif (Test-Path -LiteralPath $paths.Checksum -PathType Leaf) {
                Remove-Item -LiteralPath $paths.Checksum -Force
            }
        }
    }
    if ($removeBuildState) {
        Remove-DesktopGeneratedState
        Write-Ok 'Selected desktop release artifacts and generated desktop build state removed; installed applications and user data were preserved'
    }
    else {
        Write-Ok 'Selected desktop release artifact(s) removed; the checksum manifest was synchronized when applicable and other generated state was preserved'
    }
}

# ============================================================
# Interactive menu and action dispatch
# ============================================================
$script:MenuContentWidth = 72
$script:MenuFramePadding = 4

function Write-MenuRule {
    $rule = '-' * ($script:MenuContentWidth + $script:MenuFramePadding)
    Write-Host ('  +{0}+' -f $rule) -ForegroundColor DarkCyan
}

function Write-MenuLine {
    param(
        [Parameter(Mandatory = $true)][AllowEmptyString()][string]$Text,
        [ConsoleColor]$Color = [ConsoleColor]::Gray
    )

    $displayText = $Text
    if ($displayText.Length -gt $script:MenuContentWidth) {
        $displayText = $displayText.Substring(0, $script:MenuContentWidth - 3) + '...'
    }
    Write-Host ('  |  ' + $displayText.PadRight($script:MenuContentWidth) + '  |') -ForegroundColor $Color
}

function Get-MainMenuEntries {
    return @(

        [pscustomobject]@{ Section = 'SETUP & VALIDATION'; Label = 'Install dependencies'; Description = 'Sync runtimes + packages'; Key = 'Install'; Destructive = $false }
        [pscustomobject]@{ Section = 'SETUP & VALIDATION'; Label = 'Rebuild frontend'; Description = 'Recreate Angular production output'; Key = 'Rebuild'; Destructive = $false }
        [pscustomobject]@{ Section = 'SETUP & VALIDATION'; Label = 'Initialize database'; Description = 'Prepare local data store'; Key = 'Database'; Destructive = $false }
        [pscustomobject]@{ Section = 'SETUP & VALIDATION'; Label = 'Run test suite'; Description = 'Execute project checks'; Key = 'Tests'; Destructive = $false }
        [pscustomobject]@{ Section = 'SOURCE CONTROL'; Label = 'Check for updates'; Description = 'Report origin/main status only'; Key = 'Check'; Destructive = $false }
        [pscustomobject]@{ Section = 'SOURCE CONTROL'; Label = 'Update application'; Description = 'Pull latest changes from origin/main'; Key = 'Update'; Destructive = $false }
        [pscustomobject]@{ Section = 'BUILD & DISTRIBUTION'; Label = 'Create release artifacts'; Description = 'Choose package, manifest, or all'; Key = 'CreateRelease'; Destructive = $false }
        [pscustomobject]@{ Section = 'BUILD & DISTRIBUTION'; Label = 'Remove release artifacts'; Description = 'Choose artifact(s) or all versions'; Key = 'RemoveRelease'; Destructive = $true }
        [pscustomobject]@{ Section = 'DATA & MAINTENANCE'; Label = 'Remove logs'; Description = 'Delete source and packaged logs'; Key = 'Logs'; Destructive = $true }
        [pscustomobject]@{ Section = 'DATA & MAINTENANCE'; Label = 'Clear cache'; Description = 'Remove caches + regenerable output'; Key = 'Cache'; Destructive = $true }
        [pscustomobject]@{ Section = 'DATA & MAINTENANCE'; Label = 'Remove all data'; Description = 'Preview and remove persistent local data'; Key = 'AllData'; Destructive = $true }
        [pscustomobject]@{ Section = 'DATA & MAINTENANCE'; Label = 'Uninstall application'; Description = 'Remove MSI + generated files; preserve data'; Key = 'Uninstall'; Destructive = $true }
        [pscustomobject]@{ Section = 'DATA & MAINTENANCE'; Label = 'Kill all application processes'; Description = 'Stop backend, frontend, and wrappers'; Key = 'KillApplicationProcesses'; Destructive = $true }
        [pscustomobject]@{ Section = 'EXIT'; Label = 'Exit'; Description = 'Close launcher'; Key = 'Exit'; Destructive = $false }
    )
}

function Write-MenuOption {
    param(
        [Parameter(Mandatory = $true)][pscustomobject]$Entry,
        [Parameter(Mandatory = $true)][int]$NumberWidth,
        [Parameter(Mandatory = $true)][int]$LabelWidth
    )

    $color = if ($Entry.Destructive) { 'Yellow' } elseif ($Entry.Key -eq 'Exit') { 'DarkGray' } else { 'White' }
    $content = ("{0,$NumberWidth}.  {1,-$LabelWidth} {2}" -f $Entry.Number, $Entry.Label, $Entry.Description)
    Write-MenuLine -Text $content -Color $color
}

function Write-MenuSection([string]$Title) {
    Write-MenuLine -Text '' -Color DarkCyan
    Write-MenuLine -Text $Title -Color Yellow
}

function Show-MainMenu {
    Clear-LauncherProgress
    $entries = @(Get-MainMenuEntries)
    for ($index = 0; $index -lt $entries.Count; $index++) {
        $entries[$index] = [pscustomobject]@{
            Number = $index + 1
            Section = $entries[$index].Section
            Label = $entries[$index].Label
            Description = $entries[$index].Description
            Key = $entries[$index].Key
            Destructive = $entries[$index].Destructive
        }
    }
    $numberWidth = ([string]$entries.Count).Length
    $labelWidth = ($entries | ForEach-Object { $_.Label.Length } | Measure-Object -Maximum).Maximum
    Write-Host ''
    Write-MenuRule
    Write-MenuLine -Text 'DILIGENT  /  CLINICAL COPILOT' -Color Cyan
    Write-MenuLine -Text 'Local development and maintenance console' -Color DarkGray
    Write-MenuRule
    $lastSection = $null
    foreach ($entry in $entries) {
        if ($entry.Section -ne $lastSection) {
            Write-MenuSection -Title $entry.Section
            $lastSection = $entry.Section
        }
        Write-MenuOption -Entry $entry -NumberWidth $numberWidth -LabelWidth $labelWidth
    }
    Write-MenuRule
    return $entries
}

function Wait-ForMenu {
    Clear-LauncherProgress
    Write-Host ''
    Write-Host 'Press any key to return to the menu...' -ForegroundColor DarkGray
    if (-not $script:LauncherInteractive) { return }
    [Console]::ReadKey($true) | Out-Null
}

function Read-DesktopArtifactSelection {
    param([ValidateSet('Create', 'Remove')][string]$Operation)

    $entries = if ($Operation -eq 'Create') {
        @(
            [pscustomobject]@{ Key = 'Portable'; Label = 'Portable executable'; Description = 'Build the standalone desktop executable'; Destructive = $false }
            [pscustomobject]@{ Key = 'Msi'; Label = 'MSI installer'; Description = 'Build the Windows installer'; Destructive = $false }
            [pscustomobject]@{ Key = 'Checksum'; Label = 'SHA-256 manifest'; Description = 'Create a manifest from existing artifacts'; Destructive = $false }
            [pscustomobject]@{ Key = 'All'; Label = 'All distribution artifacts'; Description = 'Build the portable executable and MSI'; Destructive = $false }
            [pscustomobject]@{ Key = 'Back'; Label = 'Back'; Description = 'Return to the main menu'; Destructive = $false }
        )
    }
    else {
        @(
            [pscustomobject]@{ Key = 'Portable'; Label = 'Portable executable'; Description = 'Remove the selected version''s executable'; Destructive = $true }
            [pscustomobject]@{ Key = 'Msi'; Label = 'MSI installer'; Description = 'Remove the selected version''s installer'; Destructive = $true }
            [pscustomobject]@{ Key = 'Checksum'; Label = 'SHA-256 manifest'; Description = 'Remove the selected version''s manifest'; Destructive = $true }
            [pscustomobject]@{ Key = 'All'; Label = 'All artifacts for one version'; Description = 'Remove every artifact for the selected version'; Destructive = $true }
            [pscustomobject]@{ Key = 'AllVersions'; Label = 'All versions and artifacts'; Description = 'Remove every generated desktop release'; Destructive = $true }
            [pscustomobject]@{ Key = 'Back'; Label = 'Back'; Description = 'Return to the main menu'; Destructive = $false }
        )
    }
    for ($index = 0; $index -lt $entries.Count; $index++) {
        $entries[$index] = [pscustomobject]@{
            Number = $index + 1
            Key = $entries[$index].Key
            Label = $entries[$index].Label
            Description = $entries[$index].Description
            Destructive = $entries[$index].Destructive
        }
    }
    $numberWidth = ([string]$entries.Count).Length
    $labelWidth = ($entries | ForEach-Object { $_.Label.Length } | Measure-Object -Maximum).Maximum
    Write-Host ''
    $menuHeading = if ($Operation -eq 'Create') { 'CREATE DESKTOP RELEASE ARTIFACTS' } else { 'REMOVE DESKTOP RELEASE ARTIFACTS' }
    Write-Host $menuHeading -ForegroundColor Yellow
    foreach ($entry in $entries) {
        Write-MenuOption -Entry $entry -NumberWidth $numberWidth -LabelWidth $labelWidth
    }
    Write-MenuRule
    $selection = (Read-Host ("Select an option (1-{0})" -f $entries.Count)).Trim()
    $selectedNumber = 0
    if (-not [int]::TryParse($selection, [ref]$selectedNumber) -or $selectedNumber -lt 1 -or $selectedNumber -gt $entries.Count) {
        throw "Invalid selection. Enter a number from 1 through $($entries.Count)."
    }
    $selectedEntry = $entries[$selectedNumber - 1]
    switch ($selectedEntry.Key) {
        'Back' { return $null }
        'AllVersions' { return [pscustomobject]@{ Target = 'All'; AllVersions = $true } }
        default { return [pscustomobject]@{ Target = $selectedEntry.Key; AllVersions = $false } }
    }
}

function Invoke-CreateDesktopReleaseMenu {
    $selection = Read-DesktopArtifactSelection -Operation 'Create'
    if ($null -eq $selection) { return }

    if ($selection.Target -eq 'Checksum') {
        $resolvedVersion = Resolve-DesktopReleaseVersion
        $paths = Get-DesktopReleaseArtifactPaths -Version $resolvedVersion
        if (-not (Test-Path -LiteralPath $paths.Portable -PathType Leaf) -and -not (Test-Path -LiteralPath $paths.Msi -PathType Leaf)) {
            throw "Cannot create a checksum manifest because no release artifact exists for version $resolvedVersion"
        }
        Write-DesktopChecksums -Version $resolvedVersion
        Write-Ok "SHA-256 manifest created for desktop release $resolvedVersion"
        return
    }

    $script:DesktopTarget = $selection.Target
    Build-DesktopRelease
}

function Invoke-RemoveDesktopReleaseMenu {
    $selection = Read-DesktopArtifactSelection -Operation 'Remove'
    if ($null -eq $selection) { return }

    Remove-DesktopRelease -ArtifactTarget $selection.Target -AllVersions:$selection.AllVersions -Interactive
}

try {
    if ($Launch -and $Action) { throw 'Use either -Launch or -Action, not both.' }
    if ($RebuildFrontend -and -not $Launch -and $Action -ne 'Launch') { throw 'Use -RebuildFrontend together with -Launch.' }
    if ($Launch) {
        Invoke-TrackedLauncherAction -Name 'Launch application' -Operation {
            Start-Application
            Wait-OwnedApplication
        }
    }
    elseif ($Action) {
        Invoke-TrackedLauncherAction -Name "action $Action" -Operation {
            switch ($Action) {
                'Launch' {
                    Start-Application
                    Wait-OwnedApplication
                }
                'Install' { Install-OrUpdateApplication }
                'RebuildFrontend' { Rebuild-Frontend }
                'InitializeDatabase' { Initialize-Database }
                'Test' { Invoke-TestSuite }
                'ClearCache' { Clear-ApplicationCache }
                'Uninstall' { Uninstall-Application }
                'Update' { Update-Application }
                'CheckForUpdates' { Check-ForUpdates }
                'RemoveAllData' { Remove-AllData }
                'KillApplicationProcesses' { Stop-ApplicationProcesses }
                'BuildDesktopRelease' { Build-DesktopRelease }
                'RemoveDesktopRelease' { Remove-DesktopRelease }
            }
        }
    }
    else {
        while ($true) {
            $entries = @(Show-MainMenu)
            $maxOption = $entries.Count
            $rawSelection = Read-Host "Select an option (1-$maxOption)"
            if ($null -eq $rawSelection) { break }
            $selection = $rawSelection.Trim()

            if ($selection -notmatch '^[1-9][0-9]*$' -or [int]$selection -lt 1 -or [int]$selection -gt $maxOption) {
                Write-Fatal "Select a number from 1 through $maxOption."
                Wait-ForMenu
                continue
            }
            $entry = $entries[[int]$selection - 1]
            if ($entry.Key -eq 'Exit') { break }

            try {
                Invoke-TrackedLauncherAction -Name $entry.Label -Operation {
                    switch ($entry.Key) {

                        'Install' { Install-OrUpdateApplication }
                        'Rebuild' { Rebuild-Frontend }
                        'Database' { Initialize-Database }
                        'Tests' { Invoke-TestSuite }
                        'Check' { Check-ForUpdates }
                        'Update' { Update-Application }
                        'CreateRelease' { Invoke-CreateDesktopReleaseMenu }
                        'RemoveRelease' { Invoke-RemoveDesktopReleaseMenu }
                        'Logs' { Remove-ApplicationLogs }
                        'Cache' { Clear-ApplicationCache }
                        'AllData' { Remove-AllData }
                        'Uninstall' { Uninstall-Application }
                        'KillApplicationProcesses' { Stop-ApplicationProcesses }
                    }
                }
            }
            catch {
                Write-Fatal $_.Exception.Message
                Clear-LauncherProgress
            }

            Wait-ForMenu
        }
    }
}
finally {
    try {
        Stop-OwnedApplication
    }
    catch {
        Write-Fatal "Application shutdown failed: $($_.Exception.Message)"
    }
}
Clear-LauncherProgress
