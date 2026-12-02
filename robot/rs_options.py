#!/usr/bin/env python3
"""Report the depth sensor's tunable options and its available visual presets.

Read-only: it enumerates, it does not set anything, so it is safe to run while
head_cam_server.py holds the camera.

    ssh unitree@192.168.123.164 '~/camenv/bin/python - ' < robot/rs_options.py
"""
try:
    import cv2  # must precede pyrealsense2 on aarch64, see rs_probe.py
except Exception:
    pass

import pyrealsense2 as rs

INTERESTING = (
    "laser_power", "emitter_enabled", "emitter_always_on", "visual_preset",
    "confidence_threshold", "enable_auto_exposure", "exposure", "gain",
    "depth_units", "error_polling_enabled", "inter_cam_sync_mode",
)

devs = list(rs.context().query_devices())
if not devs:
    raise SystemExit("no RealSense device visible")

for dev in devs:
    print("=== %s %s" % (dev.get_info(rs.camera_info.name),
                         dev.get_info(rs.camera_info.serial_number)))
    for sensor in dev.query_sensors():
        name = (sensor.get_info(rs.camera_info.name)
                if sensor.supports(rs.camera_info.name) else "?")
        print("\n--- sensor: %s" % name)
        opts = list(getattr(rs.option, "__members__", {}).values())
        if not opts:        # older pybind enums expose no __members__
            opts = [getattr(rs.option, k) for k in dir(rs.option)
                    if not k.startswith("_") and
                    isinstance(getattr(rs.option, k, None), rs.option)]
        for opt in opts:
            key = str(opt).split(".")[-1].replace(" ", "_")
            try:
                if not sensor.supports(opt):
                    continue
                rng = sensor.get_option_range(opt)
                cur = sensor.get_option(opt)
            except RuntimeError as exc:
                print("    %-24s <unreadable: %s>" % (key, exc))
                continue
            star = "*" if key in INTERESTING else " "
            print("  %s %-24s current %-10.3f min %-8.3f max %-8.3f step %-6.3f "
                  "default %.3f" % (star, key, cur, rng.min, rng.max, rng.step,
                                    rng.default))
            if key == "visual_preset":
                names = []
                for i in range(int(rng.min), int(rng.max) + 1):
                    try:
                        names.append("%d=%s" % (i, sensor.get_option_value_description(opt, i)))
                    except RuntimeError:
                        pass
                if names:
                    print("        presets: %s" % ", ".join(names))
