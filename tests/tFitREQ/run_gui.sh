#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
CPP_DIR="$REPO_DIR/cpp"
TEST_DIR="$SCRIPT_DIR"

DATA_DIR="/home/prokop/Desktop/CARBSIS/PEOPLE/Paolo/HbondFit_small_mols_2025_08_15/confs/wb97m-split/"

# Build: symlink cpp/Build -> Build-asan or Build-opt, then compile
BUILD_VARIANT=$([ "${ASAN:-}" = "1" ] && echo "asan" || echo "opt")
ln -sfn "Build-$BUILD_VARIANT" "$CPP_DIR/Build"
make -C "$CPP_DIR/Build" -j4 FitREQ_lib

# Run from tests/tFitREQ so all outputs stay there
cd "$TEST_DIR"
if [ "${ASAN:-}" = "1" ]; then
    LD_PRELOAD=$(g++ -print-file-name=libasan.so) setarch x86_64 -R env ASAN_OPTIONS=asan_shadow_offset=0x10007fff7000,detect_leaks=0 python3 gui_fitreq_pg.py --data-dir "$DATA_DIR"
else
    python3 gui_fitreq_pg.py --data-dir "$DATA_DIR"
fi