#!/usr/bin/env python3
"""Force the camera off the USB bus and back, in software.

This is the programmatic equivalent of unplugging and replugging it, which is
useful on the G1 because the D435i cable is routed inside the robot and cannot
be reached. head_cam_server.py already does this by itself when the camera
wedges; this script is the manual button, and it is also how the server's
reconnect path gets tested.

The camera disappears for a few seconds and comes back, usually on a different
/dev/video* index -- which is exactly why nothing in this stack addresses it by
device node.

    ssh unitree@192.168.123.164 '~/camenv/bin/python -' < robot/rs_reset.py
"""
import sys
import time

try:
    import cv2  # noqa: F401  (import order matters on Jetson; see head_cam_server)
except Exception:
    pass

import pyrealsense2 as rs

want = sys.argv[1] if len(sys.argv) > 1 else None


def visible():
    out = {}
    for dev in rs.context().query_devices():
        try:
            if dev.supports(rs.camera_info.serial_number):
                out[dev.get_info(rs.camera_info.serial_number)] = dev
        except RuntimeError:
            pass
    return out


before = visible()
if not before:
    sys.exit("no RealSense device visible")

serial = want or sorted(before)[0]
if serial not in before:
    sys.exit("serial %s not visible; visible: %s"
             % (serial, ", ".join(sorted(before))))

print("resetting %s ..." % serial)
before[serial].hardware_reset()

t0 = time.time()
gone = False
while time.time() - t0 < 30.0:
    now = visible()
    if serial not in now:
        if not gone:
            print("  %5.2fs  off the bus" % (time.time() - t0))
            gone = True
    elif gone:
        print("  %5.2fs  back on the bus" % (time.time() - t0))
        sys.exit(0)
    time.sleep(0.25)

print("WARNING device did not clearly cycle within 30 s (gone=%s)" % gone)
sys.exit(1)
