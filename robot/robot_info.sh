#!/usr/bin/env bash
# Read-only probe of the G1's Jetson. Changes nothing; writes one file to ~/robot_info.txt.
# Run from the laptop:   ssh unitree@192.168.123.164 'bash -s' < robot/robot_info.sh
{
echo "===== host ====="
uname -a
head -3 /etc/os-release
cat /etc/nv_tegra_release 2>/dev/null || echo "(no nv_tegra_release)"
echo "model: $(cat /proc/device-tree/model 2>/dev/null | tr -d '\0')"
nproc
free -m | head -2
df -h / /home 2>/dev/null | head -3

echo "===== python ====="
which -a python3 pip3 2>/dev/null
python3 -V
python3 -c 'import sys; print("exe:", sys.executable)'
echo "PYTHONPATH=$PYTHONPATH"
python3 -c 'import venv; print("venv module: ok")' 2>&1 | tail -1
python3 -m pip --version 2>&1 | tail -1
echo "--- modules on the default interpreter ---"
for m in numpy cv2 zmq lz4 pyrealsense2 simplejpeg PIL; do
  python3 - "$m" <<'EOF' 2>/dev/null || echo "  $m  MISSING"
import importlib, sys
m = sys.argv[1]
mod = importlib.import_module(m)
print("  %-14s %-10s %s" % (m, getattr(mod, "__version__", "?"), getattr(mod, "__file__", "")))
EOF
done

echo "===== librealsense ====="
pkg-config --modversion realsense2 2>/dev/null || echo "(no pkg-config realsense2)"
ls -1 /usr/lib/aarch64-linux-gnu/librealsense2.so* /usr/local/lib/librealsense2.so* 2>/dev/null | head
which rs-enumerate-devices realsense-viewer rs-depth 2>/dev/null || echo "(no rs- tools on PATH)"
ls -d /usr/lib/python3/dist-packages/pyrealsense2* \
      /usr/local/lib/python3.8/dist-packages/pyrealsense2* \
      /usr/local/lib/python3.8/site-packages/pyrealsense2* 2>/dev/null | head
echo "--- enumerate (short) ---"
timeout 20 rs-enumerate-devices -s 2>&1 | head -20 || echo "(rs-enumerate-devices failed/absent)"

echo "===== usb ====="
lsusb | grep -iE 'intel|realsense|8086' || echo "(no Intel USB device seen)"
echo "--- tree ---"
lsusb -t 2>/dev/null | head -25
echo "--- video nodes ---"
ls -l /dev/video* 2>/dev/null | head -20 || echo "(no /dev/video*)"
echo "--- who holds them (no sudo, so only our own procs show) ---"
fuser -v /dev/video* 2>&1 | head -20 || echo "(fuser unavailable)"

echo "===== possible camera hoggers ====="
ps -eo pid,user,etimes,comm,args --sort=-etimes 2>/dev/null \
  | grep -iE 'realsense|d435|camera|image_|video' | grep -v grep | head -15 \
  || echo "(none)"
echo "--- services ---"
systemctl list-units --type=service --state=running --no-pager --no-legend 2>/dev/null \
  | grep -iE 'realsense|camera|unitree|image' | head -15 || echo "(none matching)"
echo "--- udev ---"
ls -1 /etc/udev/rules.d/ 2>/dev/null | grep -iE 'realsense|video' || echo "(no realsense udev rule)"
echo "--- groups for $(whoami) ---"
id -nG

echo "===== net ====="
ip -br addr 2>/dev/null | head
for i in $(ls /sys/class/net 2>/dev/null | grep -v '^lo$'); do
  printf '%-12s speed=%s mtu=%s\n' "$i" "$(cat /sys/class/net/$i/speed 2>/dev/null || echo '?')" \
         "$(cat /sys/class/net/$i/mtu 2>/dev/null || echo '?')"
done
echo "--- internet (for pip) ---"
timeout 6 curl -sI https://pypi.org/simple/ 2>&1 | head -1 || echo "NO INTERNET / curl blocked"
timeout 6 getent hosts pypi.org >/dev/null 2>&1 && echo "dns pypi.org: ok" || echo "dns pypi.org: FAIL"

echo "===== done ====="
} 2>&1 | tee "$HOME/robot_info.txt"
