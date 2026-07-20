$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

python -m pip install -r requirements.txt -r requirements-build.txt
python -m PyInstaller --noconfirm --clean ros_data_tools.spec

$version = (python -c "from version import __version__; print(__version__)").Trim()
$stage = Join-Path $root "release-stage\windows"
New-Item -ItemType Directory -Force -Path $stage | Out-Null
Copy-Item "dist\ROSDataTools.exe" (Join-Path $stage "ROSDataTools.exe") -Force
@"
ROS Data Tools $version - Windows x86_64

Run ROSDataTools.exe. The standalone bundle uses the pure-Python rosbags backend.
"@ | Set-Content (Join-Path $stage "README.txt") -Encoding UTF8
$archive = Join-Path $root "ROSDataTools-v$version-windows-x86_64.zip"
if (Test-Path $archive) { Remove-Item $archive -Force }
Compress-Archive -Path (Join-Path $stage "*") -DestinationPath $archive
Write-Host "Created $archive"
