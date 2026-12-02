#!/usr/bin/env bash
# Build the camera env on the G1's Orin NX. Touches nothing outside ~/camenv,
# so `rm -rf ~/camenv` undoes it completely. No sudo, no apt, no system changes.
#
#   ssh unitree@192.168.123.164 'bash -s' < robot/setup_camenv.sh
#
# Why a venv with --system-site-packages: the Jetson already ships cv2 4.2.0,
# numpy 1.17.4, lz4 3.0.2 and PIL as apt packages built for this exact
# python3.8/aarch64, and rebuilding those from pip would be slow and pointless.
# Only the two genuinely missing pieces get installed.
#
# Why pyrealsense2 is pinned: PyPI publishes aarch64 wheels for cp37/38/39/310/312,
# but the cp38 ones stop at 2.55.1.6486. Anything newer has no cp38 aarch64 wheel
# and pip would fall back to a source build that needs the full librealsense
# toolchain. The robot is on python3.8 (Ubuntu 20.04), so 2.55.1.6486 it is.
set -euo pipefail

ENVDIR="${ENVDIR:-$HOME/camenv}"
PYRS_VERSION="${PYRS_VERSION:-2.55.1.6486}"

echo "=== python3: $(python3 -V), target env: $ENVDIR"

if [ ! -d "$ENVDIR" ]; then
  python3 -m venv --system-site-packages "$ENVDIR"
  echo "=== created venv"
else
  echo "=== reusing existing venv"
fi

# shellcheck disable=SC1091
source "$ENVDIR/bin/activate"

# pip 20.0.2 (what focal's ensurepip provides) predates PEP 600, so it rejects
# manylinux_2_17 wheels and silently falls back to slow source builds.
python -m pip install --quiet --upgrade "pip>=23" wheel

python -m pip install --quiet "pyrealsense2==${PYRS_VERSION}" pyzmq

echo "=== installed; verifying ==="
python - <<'EOF'
import importlib, sys
print("interpreter:", sys.version.split()[0], sys.executable)
for m in ("pyrealsense2", "zmq", "numpy", "cv2", "lz4.block", "PIL"):
    try:
        mod = importlib.import_module(m)
        print("  %-14s %-10s %s" % (m, getattr(mod, "__version__", "?"),
                                    getattr(mod, "__file__", "")))
    except Exception as exc:
        print("  %-14s MISSING (%s: %s)" % (m, type(exc).__name__, exc))
EOF

echo
echo "=== activate with:  source $ENVDIR/bin/activate"
