#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python3 -m pip install -r requirements.txt -r requirements-build.txt
pnpm install
pnpm --dir frontend build
python3 -m PyInstaller --noconfirm --clean backend_sidecar.spec
triple="x86_64-unknown-linux-gnu"
mkdir -p frontend/src-tauri/binaries
cp "dist/ros-data-tools-backend" "frontend/src-tauri/binaries/ros-data-tools-backend-${triple}"
chmod +x "frontend/src-tauri/binaries/ros-data-tools-backend-${triple}"
pnpm --dir frontend tauri build
stage="$ROOT/release-stage/v5-ubuntu"
rm -rf "$stage"
mkdir -p "$stage"
cp frontend/src-tauri/target/release/bundle/appimage/*.AppImage "$stage/" || true
cp frontend/src-tauri/target/release/bundle/deb/*.deb "$stage/" || true
tar -czf "ROSDataTools-v5.0-alpha-ubuntu-x86_64.tar.gz" -C "$stage" .
echo "Created ROSDataTools-v5.0-alpha-ubuntu-x86_64.tar.gz"
