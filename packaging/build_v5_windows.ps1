$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$nodeCommand = Get-Command node -ErrorAction SilentlyContinue
$pnpmCommand = Get-Command pnpm -ErrorAction SilentlyContinue
if (-not $nodeCommand) {
    $bundledNode = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\node\bin"
    if (Test-Path (Join-Path $bundledNode "node.exe")) { $env:Path = "$bundledNode;$env:Path"; $nodeCommand = Get-Command node -ErrorAction SilentlyContinue }
}
if (-not $pnpmCommand) {
    $bundledPnpm = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\bin\fallback"
    if (Test-Path (Join-Path $bundledPnpm "pnpm.cmd")) { $env:Path = "$bundledPnpm;$env:Path"; $pnpmCommand = Get-Command pnpm -ErrorAction SilentlyContinue }
}
if (-not $nodeCommand -or -not $pnpmCommand) { throw "Node.js 20 and pnpm are required to build the Tauri frontend." }
$pnpm = $pnpmCommand.Source

python -m pip install -r requirements.txt -r requirements-build.txt
& $pnpm install
& $pnpm --dir frontend build
python -m PyInstaller --noconfirm --clean backend_sidecar.spec
$triple = "x86_64-pc-windows-msvc"
$binDir = Join-Path $root "frontend\src-tauri\binaries"
New-Item -ItemType Directory -Force -Path $binDir | Out-Null
Copy-Item "dist\ros-data-tools-backend.exe" (Join-Path $binDir "ros-data-tools-backend-$triple.exe") -Force
& $pnpm --dir frontend tauri build

$stage = Join-Path $root "release-stage\v5-windows"
New-Item -ItemType Directory -Force -Path $stage | Out-Null
Copy-Item "frontend\src-tauri\target\release\bundle\nsis\*.exe" $stage -Force
Copy-Item "frontend\src-tauri\target\release\ROSDataTools.exe" $stage -ErrorAction SilentlyContinue
$archive = Join-Path $root "ROSDataTools-v5.0-alpha-windows-x86_64.zip"
if (Test-Path $archive) { Remove-Item $archive -Force }
Compress-Archive -Path (Join-Path $stage "*") -DestinationPath $archive
Write-Host "Created $archive"
