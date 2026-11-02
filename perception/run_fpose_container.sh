#!/usr/bin/env bash
# Start (or reuse) the FoundationPose container for this project, and build its
# C++ extension once.
set -euo pipefail
IMG=shingarey/foundationpose_custom_cuda121:latest
NAME=foundationpose_vs
ROOT=/home/dishant/Documents/Mujoco_VS
FP=$ROOT/third_party/FoundationPose

# 1. Automatically authorize local root (Docker) to use the host display
xhost +local:root > /dev/null 2>&1

if ! docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  # 2. Added DISPLAY and X11 socket mounts to the run command
  docker run -d --name "$NAME" --gpus all --network host --ipc host \
    --privileged -v /dev/bus/usb:/dev/bus/usb \
    -e DISPLAY=$DISPLAY \
    -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    --env NVIDIA_DISABLE_REQUIRE=1 -v "$ROOT:$ROOT" -w "$FP" "$IMG" sleep infinity
elif [ "$(docker inspect -f '{{.State.Running}}' "$NAME")" != "true" ]; then
  docker start "$NAME" >/dev/null
fi

# mycpp (pose clustering) is required for the model-based path.
if ! docker exec "$NAME" bash -lc "ls $FP/mycpp/build/mycpp*.so >/dev/null 2>&1"; then
  docker exec "$NAME" bash -lc "cd $FP/mycpp && mkdir -p build && cd build && cmake .. -DPYTHON_EXECUTABLE=\$(which python) && make -j11"
  docker exec "$NAME" chown -R "$(id -u):$(id -g)" "$FP/mycpp/build"   # container runs as root
fi
echo "container $NAME ready -> docker exec -it $NAME bash"