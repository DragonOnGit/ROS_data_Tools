#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python3 -m pip install -r requirements.txt -r requirements-build.txt
python3 -m PyInstaller --noconfirm --clean ros_data_tools.spec

VERSION="$(python3 -c 'from version import __version__; print(__version__)')"
STAGE="$ROOT/release-stage/ubuntu"
rm -rf "$STAGE"
mkdir -p "$STAGE"
cp dist/ROSDataTools "$STAGE/ROSDataTools"
chmod +x "$STAGE/ROSDataTools"
cat > "$STAGE/README.txt" <<EOF
ROS Data Tools $VERSION - Ubuntu x86_64

Run ./ROSDataTools from a desktop session. The standalone bundle uses the
pure-Python rosbags backend and does not require a ROS installation.
EOF
tar -czf "ROSDataTools-v${VERSION}-ubuntu-x86_64.tar.gz" -C "$STAGE" .
echo "Created ROSDataTools-v${VERSION}-ubuntu-x86_64.tar.gz"
