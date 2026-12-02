#!/usr/bin/env python3
"""Enumerate what the attached RealSense will actually give us on this USB link.

On a USB 2.0 link librealsense advertises a reduced profile list, so this is the
authoritative answer to "what resolution and fps can we ask for", rather than
reading a spec sheet for a camera that is connected differently.

    ssh unitree@192.168.123.164 '~/camenv/bin/python - ' < robot/rs_probe.py
"""
import sys

# cv2 must be imported before pyrealsense2 on Jetson/aarch64: whichever of them
# loads second can fail with "libgomp.so.1: cannot allocate memory in static TLS
# block" because the static TLS surplus is already spent. cv2 first works;
# the other order does not.
try:
    import cv2
    CV2 = cv2.__version__
except Exception as exc:
    CV2 = "FAILED: %s" % exc

import pyrealsense2 as rs

print("cv2:", CV2)
print("pyrealsense2:", getattr(rs, "__version__", "?"))

devs = list(rs.context().query_devices())
if not devs:
    sys.exit("no RealSense device visible")

for dev in devs:
    def info(field, default="?"):
        try:
            return dev.get_info(field) if dev.supports(field) else default
        except RuntimeError:
            return default

    print("\n=== %s" % info(rs.camera_info.name))
    print("    serial   %s" % info(rs.camera_info.serial_number))
    print("    firmware %s" % info(rs.camera_info.firmware_version))
    print("    USB type %s   <-- 3.2 means full bandwidth, 2.1 means reduced"
          % info(rs.camera_info.usb_type_descriptor))
    print("    port     %s" % info(rs.camera_info.physical_port))

    for sensor in dev.query_sensors():
        sname = "?"
        try:
            if sensor.supports(rs.camera_info.name):
                sname = sensor.get_info(rs.camera_info.name)
        except RuntimeError:
            pass

        modes = {}
        for prof in sensor.get_stream_profiles():
            if not prof.is_video_stream_profile():
                continue
            v = prof.as_video_stream_profile()
            key = (prof.stream_name(), str(prof.format()).split(".")[-1],
                   v.width(), v.height())
            modes.setdefault(key, set()).add(prof.fps())

        if not modes:
            continue
        print("\n    --- sensor: %s" % sname)
        for key in sorted(modes, key=lambda k: (k[0], -k[2] * k[3])):
            stream, fmt, w, h = key
            fps = ",".join(str(f) for f in sorted(modes[key], reverse=True))
            print("        %-12s %-6s %4dx%-4d  fps: %s" % (stream, fmt, w, h, fps))

    # Depth scale and the pairs we actually care about.
    try:
        ds = dev.first_depth_sensor().get_depth_scale()
        print("\n    depth_scale %.6f m/unit" % ds)
    except RuntimeError as exc:
        print("\n    depth_scale unavailable: %s" % exc)
