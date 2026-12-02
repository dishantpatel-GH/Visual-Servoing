#!/usr/bin/env python3
"""
head_cam_server.py -- single-owner RealSense D435i streamer for the G1's Jetson.

Publishes one ZMQ PUB message per frame carrying aligned colour + depth, the
intrinsics and the depth scale, so a client that joins late needs no state.

Design notes, each one aimed at a failure you have actually hit:

  * "camera is already occupied"
      Only this process ever opens the camera; everything else consumes the ZMQ
      stream.  A flock'd pidfile enforces one instance per port, so a second
      launch cannot race the first for the USB device.  --takeover asks the
      incumbent to stand down (SIGTERM, then SIGKILL) and waits for the device
      to come free instead of erroring out.

  * "the port changed, restart the script"
      The device is never addressed by /dev/video* or by index.  It is looked up
      every connect attempt through a fresh rs.context() by serial number, or by
      model name if no serial is given.  USB re-enumeration changes the node,
      not the serial.

  * "we have to plug and unplug it"
      After repeated failures to open, the script calls dev.hardware_reset(),
      which is the programmatic equivalent of the replug, then waits for the
      device to re-appear and carries on.  Any error inside the frame loop drops
      back to the same reconnect path rather than exiting.

  * dropped frames
      Capture, encode and publish run on one thread so there is no queue to fall
      behind in; the socket is PUB with a 4-message high-water mark, which drops
      for a slow subscriber instead of blocking the camera.  The sensors are set
      to a 2-frame internal queue, and the colour sensor's auto-exposure
      priority is turned off so it cannot silently fall below the asked fps.
      Camera-side drops are detected from gaps in the hardware frame counter and
      reported in the stats line, so "no drops" is measured, not assumed.

Wire format, one ZMQ frame (single-part, so the client may use ZMQ_CONFLATE):

    b"HCS1" | uint32 header_len | header JSON | colour bytes | depth bytes

A note on resolution, and on the USB link
-----------------------------------------
This D435i was found on a USB 2.1 link, where the colour sensor does not
advertise 848x480 at all and depth 848x480 caps at 10 fps. That turned out NOT
to be a property of the G1's internal cable: a `hardware_reset()` renegotiated
the link to USB 3.2, and the full profile set came back. So the cable is fine
and the 2.1 state was a bad enumeration, which rs_reset.py clears. Check
`usb=` in the stats line -- if it says 2.1, run rs_reset.py rather than
accepting the reduced modes.

On the 3.2 link, measured end to end (Jetson encode + network + this repo's
client, 60 consecutive frames, zero lost):

    colour+depth    fps    bandwidth    encode    HFOV
      640x480       30      35 Mbit/s    4 ms     55.8 deg
      848x480       30      62 Mbit/s    5.6 ms   70.5 deg
     1280x720       30     141 Mbit/s   12.6 ms   70.5 deg

848x480 is the default. 640x480 is 4:3 and the sensor crops the width to get
it, so it throws away a quarter of the horizontal field of view -- that is the
real cost of the old default, not the pixel count. 848x480 and 1280x720 are
both 16:9 full-width and see exactly the same scene; 1280x720 only adds pixel
density, which a 5 mm obstacle voxel grid cannot use (848x480 already resolves
1.7 mm/px at 1.2 m), in exchange for 2.3x the network. Ask for it with
`--size 1280x720` if something downstream genuinely wants the detail.

Every message carries its own intrinsics, so a consumer never has to assume
a size.

Usage on the robot:

    ~/camenv/bin/python head_cam_server.py            # 848x480 @30, aligned
    ~/camenv/bin/python head_cam_server.py --takeover # evict a previous instance
    ~/camenv/bin/python head_cam_server.py --list     # enumerate and exit
    ~/camenv/bin/python head_cam_server.py --print-service > unit file

This robot's head D435i is serial 348122072040, firmware 5.15.1.55.
"""

import argparse
import errno
import fcntl
import io
import json
import os
import signal
import struct
import sys
import time
import zlib

import numpy as np

# cv2 MUST be imported before pyrealsense2 on Jetson/aarch64. Whichever of the
# two loads second can die with
#     libgomp.so.1: cannot allocate memory in static TLS block
# because the static TLS surplus is already spent by the first one. cv2-then-rs
# works; rs-then-cv2 does not. Verified on this Orin NX (JetPack R35.3.1,
# cv2 4.2.0 from apt). If it ever fails anyway, run with
#     LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1
try:
    import cv2
except Exception as _exc:          # ImportError on aarch64, not just ImportError
    cv2 = None
    CV2_ERROR = str(_exc)
else:
    CV2_ERROR = None

try:
    import pyrealsense2 as rs
except ImportError as exc:  # pragma: no cover
    sys.exit("pyrealsense2 is not importable (%s).\n"
             "Activate the env first:  source ~/camenv/bin/activate" % exc)

try:
    import zmq
except ImportError as exc:  # pragma: no cover
    sys.exit("pyzmq is not importable (%s).\n"
             "Activate the env first:  source ~/camenv/bin/activate" % exc)


MAGIC = b"HCS1"
DEFAULT_PORT = 5556          # 5555 is taken by the pose publishers in this repo
STOP = False


# --------------------------------------------------------------------------- #
# logging
# --------------------------------------------------------------------------- #

_T0 = time.time()


def log(msg):
    sys.stdout.write("[%8.2f] %s\n" % (time.time() - _T0, msg))
    sys.stdout.flush()


# --------------------------------------------------------------------------- #
# codecs -- every one optional, with an always-available fallback
# --------------------------------------------------------------------------- #

def make_colour_encoder(quality):
    """Return (encode(bgr)->bytes, wire_name, backend_name)."""
    if cv2 is not None:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]

        def enc(bgr):
            ok, buf = cv2.imencode(".jpg", bgr, params)
            if not ok:
                raise RuntimeError("cv2.imencode failed")
            return buf.tobytes()

        return enc, "jpg", "cv2 %s" % cv2.__version__

    log("cv2 unavailable (%s) -- trying other JPEG backends" % CV2_ERROR)

    try:
        import simplejpeg

        def enc(bgr):
            return simplejpeg.encode_jpeg(np.ascontiguousarray(bgr),
                                          quality=int(quality),
                                          colorspace="BGR")

        return enc, "jpg", "simplejpeg"
    except ImportError:
        pass

    try:
        from PIL import Image

        def enc(bgr):
            buf = io.BytesIO()
            Image.fromarray(bgr[:, :, ::-1]).save(buf, format="JPEG",
                                                  quality=int(quality))
            return buf.getvalue()

        return enc, "jpg", "pillow"
    except ImportError:
        pass

    log("WARNING no JPEG encoder found -- sending raw BGR, ~1.2 MB/frame")
    return (lambda bgr: bgr.tobytes()), "bgr8", "raw"


def make_depth_codec(name):
    """Return (compress(ndarray)->bytes, wire_name)."""
    if name == "lz4":
        try:
            import lz4.block as lz4b
            return (lambda a: lz4b.compress(a.tobytes(), mode="fast",
                                            store_size=False)), "lz4"
        except ImportError:
            log("WARNING lz4 not installed -- falling back to zlib "
                "(costs ~5 ms/frame; pip install lz4 to avoid it)")
            name = "zlib"

    if name == "zlib":
        return (lambda a: zlib.compress(a.tobytes(), 1)), "zlib"

    return (lambda a: a.tobytes()), "none"


# --------------------------------------------------------------------------- #
# singleton -- this is what makes "already occupied" impossible
# --------------------------------------------------------------------------- #

def lock_path(port):
    base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
    if not os.path.isdir(base):
        base = "/tmp"
    return os.path.join(base, "head_cam_server.%d.lock" % port)


def _holder_pid(path):
    try:
        with open(path, "r") as fh:
            return int(fh.read().strip() or 0)
    except (IOError, OSError, ValueError):
        return 0


def acquire_singleton(port, takeover, wait_s=20.0):
    """Hold an exclusive flock for this port, or exit with a clear message.

    The fd is deliberately leaked for the process lifetime: the lock lives as
    long as we do, and the kernel releases it however we die -- including
    SIGKILL, so a hard-killed predecessor never leaves a stale lock behind.
    """
    path = lock_path(port)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    deadline = time.time() + (wait_s if takeover else 0.0)
    asked, forced = False, False

    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (IOError, OSError) as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                raise
            pid = _holder_pid(path)
            if not takeover:
                os.close(fd)
                sys.exit("another head_cam_server already owns port %d "
                         "(pid %s, lock %s).\n"
                         "Re-run with --takeover to replace it, or stop it with "
                         "  kill %s" % (port, pid or "?", path, pid or "<pid>"))
            now = time.time()
            if pid and not asked:
                log("takeover: asking pid %d to stand down (SIGTERM)" % pid)
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
                asked = True
            elif pid and not forced and now > deadline - wait_s * 0.4:
                log("takeover: pid %d still holding, SIGKILL" % pid)
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
                forced = True
            if now > deadline:
                os.close(fd)
                sys.exit("could not take over port %d from pid %s within %.0fs"
                         % (port, pid or "?", wait_s))
            time.sleep(0.25)
            continue

        os.ftruncate(fd, 0)
        os.write(fd, ("%d\n" % os.getpid()).encode())
        try:
            os.fsync(fd)
        except OSError:
            pass
        return fd


# --------------------------------------------------------------------------- #
# device discovery -- by serial, never by port
# --------------------------------------------------------------------------- #

def _info(dev, field, default="?"):
    try:
        if dev.supports(field):
            return dev.get_info(field)
    except RuntimeError:
        pass
    return default


def enumerate_devices():
    out = []
    for dev in rs.context().query_devices():
        out.append({
            "serial": _info(dev, rs.camera_info.serial_number),
            "name": _info(dev, rs.camera_info.name),
            "fw": _info(dev, rs.camera_info.firmware_version),
            "usb": _info(dev, rs.camera_info.usb_type_descriptor),
            "port": _info(dev, rs.camera_info.physical_port),
        })
    return out


def find_device(serial=None, model="D435", wait_s=0.0):
    """Block up to wait_s for a matching device; return its descriptor dict.

    A fresh rs.context() every pass is intentional -- a cached context can keep
    handing back a device handle that USB re-enumeration or a hardware_reset has
    already invalidated.
    """
    deadline = time.time() + max(0.0, wait_s)
    key = (model or "").lower().replace(" ", "")
    announced = False

    while True:
        found = enumerate_devices()
        for d in found:
            if serial:
                if d["serial"] == serial:
                    return d
            elif key and key in d["name"].lower().replace(" ", ""):
                return d
            elif not key:
                return d

        if not announced:
            want = "serial %s" % serial if serial else "a %s" % model
            if found:
                log("waiting for %s; visible now: %s" % (
                    want, ", ".join("%s (%s)" % (d["name"], d["serial"])
                                    for d in found)))
            else:
                log("waiting for %s; no RealSense device visible" % want)
            announced = True

        if time.time() >= deadline:
            raise RuntimeError("no matching RealSense device (%s)" %
                               ("serial %s" % serial if serial else
                                "model %s" % model))
        time.sleep(0.5)


def hardware_reset(serial):
    """The programmatic replug. Returns True if a reset was issued."""
    for dev in rs.context().query_devices():
        if _info(dev, rs.camera_info.serial_number) == serial:
            try:
                dev.hardware_reset()
                log("issued hardware_reset on %s -- waiting for it to return"
                    % serial)
                return True
            except RuntimeError as exc:
                log("hardware_reset failed: %s" % exc)
                return False
    log("cannot reset %s: not currently visible" % serial)
    return False


# --------------------------------------------------------------------------- #
# pipeline
# --------------------------------------------------------------------------- #

def intrinsics_dict(profile_stream):
    vsp = profile_stream.as_video_stream_profile()
    i = vsp.get_intrinsics()
    return {"fx": i.fx, "fy": i.fy, "cx": i.ppx, "cy": i.ppy,
            "w": i.width, "h": i.height,
            "model": str(i.model).split(".")[-1],
            "coeffs": list(i.coeffs)}


#: D400 visual_preset values, as the firmware orders them.
VISUAL_PRESETS = {0: "Custom", 1: "Default", 2: "Hand", 3: "High Accuracy",
                  4: "High Density", 5: "Medium Density"}


def tune_sensors(dev, queue_size=2, laser_power=None, preset=None):
    """Everything here is best-effort: options differ across firmware."""
    for sensor in dev.query_sensors():
        name = _info(sensor, rs.camera_info.name, "")
        try:
            if sensor.supports(rs.option.frames_queue_size):
                sensor.set_option(rs.option.frames_queue_size, float(queue_size))
        except RuntimeError:
            pass

        if "Stereo" in name or "Depth" in name:
            # Order matters: a visual preset rewrites the whole depth control
            # block including laser power, so the preset goes first and the
            # explicit laser power overrides it afterwards.
            if preset is not None:
                try:
                    if sensor.supports(rs.option.visual_preset):
                        sensor.set_option(rs.option.visual_preset, float(preset))
                        log("depth sensor: visual_preset %d (%s)"
                            % (preset, VISUAL_PRESETS.get(preset, "?")))
                except RuntimeError as exc:
                    log("depth sensor: visual_preset %s refused (%s)"
                        % (preset, exc))
            if laser_power is not None:
                try:
                    if sensor.supports(rs.option.laser_power):
                        rng = sensor.get_option_range(rs.option.laser_power)
                        lp = min(max(float(laser_power), rng.min), rng.max)
                        if sensor.supports(rs.option.emitter_enabled):
                            sensor.set_option(rs.option.emitter_enabled, 1.0)
                        sensor.set_option(rs.option.laser_power, lp)
                        log("depth sensor: laser_power %.0f mW (max %.0f)"
                            % (lp, rng.max))
                except RuntimeError as exc:
                    log("depth sensor: laser_power %s refused (%s)"
                        % (laser_power, exc))
        # Auto-exposure priority lets the RGB sensor lengthen exposure past the
        # frame interval, which shows up as a silent fps drop in dim light.
        if "RGB" in name or "Color" in name:
            try:
                if sensor.supports(rs.option.auto_exposure_priority):
                    sensor.set_option(rs.option.auto_exposure_priority, 0.0)
                    log("colour sensor: auto_exposure_priority off "
                        "(fixed frame rate)")
            except RuntimeError:
                pass


#: Fallback modes as ((colour w,h), (depth w,h), fps), tried in order after the
#: requested one. See robot/rs_probe.py for what this camera advertises.
# Tried in order after the asked-for mode, widest first. The 848x480 entries
# only resolve on a USB 3.2 link; on a degraded 2.1 link they fail and the
# 640x480 ones take over, which is the whole point of the chain -- the stream
# comes up either way and the stats line reports which.
FALLBACK_MODES = (
    ((848, 480), (848, 480), 30),
    ((848, 480), (848, 480), 15),
    ((640, 480), (640, 480), 30),
    ((640, 480), (640, 480), 15),
    ((424, 240), (480, 270), 30),
    ((640, 480), (640, 480), 6),
)


def open_pipeline(desc, colour_wh, depth_wh, fps, want_align,
                  laser_power=None, preset=None):
    """Start streaming. Falls back to smaller modes if the ask will not resolve.

    Returns (pipeline, align_or_None, meta).
    """
    asked = (tuple(colour_wh), tuple(depth_wh), fps)
    modes = [asked]
    for fb in FALLBACK_MODES:
        if fb not in modes:
            modes.append(fb)

    last = None
    for (cwh, dwh, f) in modes:
        cw, ch = cwh
        dw, dh = dwh
        ctx = rs.context()
        pipe = rs.pipeline(ctx)
        cfg = rs.config()
        cfg.enable_device(desc["serial"])
        cfg.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, f)
        cfg.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, f)
        try:
            profile = pipe.start(cfg)
        except RuntimeError as exc:
            last = exc
            try:
                pipe.stop()
            except RuntimeError:
                pass
            log("mode colour %dx%d / depth %dx%d @%d rejected: %s"
                % (cw, ch, dw, dh, f, exc))
            continue

        if (cwh, dwh, f) != asked:
            log("WARNING fell back to colour %dx%d / depth %dx%d @%d "
                "(asked colour %dx%d / depth %dx%d @%d)"
                % (cw, ch, dw, dh, f,
                   asked[0][0], asked[0][1], asked[1][0], asked[1][1], asked[2]))

        dev = profile.get_device()
        tune_sensors(dev, laser_power=laser_power, preset=preset)
        depth_scale = float(dev.first_depth_sensor().get_depth_scale())

        cs = profile.get_stream(rs.stream.color)
        ds = profile.get_stream(rs.stream.depth)
        meta = {
            "serial": desc["serial"],
            "model": desc["name"],
            "fw": desc["fw"],
            "usb": _info(dev, rs.camera_info.usb_type_descriptor),
            "colour_wh": [cw, ch], "depth_wh": [dw, dh], "fps": f,
            "depth_scale": depth_scale,
            "K_color": intrinsics_dict(cs),
            "K_depth": intrinsics_dict(ds),
        }

        align = None
        if want_align:
            align = rs.align(rs.stream.color)
        else:
            ext = ds.get_extrinsics_to(cs)
            T = np.eye(4)
            T[:3, :3] = np.asarray(ext.rotation, dtype=float).reshape(3, 3).T
            T[:3, 3] = np.asarray(ext.translation, dtype=float)
            meta["T_depth_to_color"] = T.tolist()

        log("streaming %s (%s)  colour %dx%d / depth %dx%d @%d  usb=%s  "
            "depth_scale=%.6f  aligned=%s"
            % (meta["model"], meta["serial"], cw, ch, dw, dh, f, meta["usb"],
               depth_scale, bool(want_align)))
        return pipe, align, meta

    raise RuntimeError("no usable stream config; last error: %s" % last)


# --------------------------------------------------------------------------- #
# main loop
# --------------------------------------------------------------------------- #

def serve(args):
    enc_colour, colour_wire, colour_backend = make_colour_encoder(args.quality)
    enc_depth, depth_wire = make_depth_codec(args.depth_codec)
    log("colour codec %s via %s (q=%d); depth codec %s"
        % (colour_wire, colour_backend, args.quality, depth_wire))

    zctx = zmq.Context(1)
    sock = zctx.socket(zmq.PUB)
    sock.setsockopt(zmq.SNDHWM, args.sndhwm)   # drop for slow subscribers
    sock.setsockopt(zmq.SNDBUF, args.sndbuf)   # bound kernel-side latency too
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind("tcp://0.0.0.0:%d" % args.port)
    log("PUB bound on tcp://0.0.0.0:%d" % args.port)

    seq = 0
    reconnects = 0
    open_failures = 0

    while not STOP:
        pipe = None
        try:
            desc = find_device(args.serial, args.model,
                               wait_s=args.device_wait)
            pipe, align, meta = open_pipeline(desc, args.colour_wh,
                                              args.depth_wh, args.fps,
                                              not args.no_align,
                                              laser_power=args.laser_power,
                                              preset=args.preset)
            open_failures = 0
        except RuntimeError as exc:
            if pipe is not None:
                try:
                    pipe.stop()
                except RuntimeError:
                    pass
            open_failures += 1
            log("open failed (%d in a row): %s" % (open_failures, exc))
            # Two clean failures in a row means the device is wedged rather than
            # absent -- that is exactly the state the replug used to clear.
            if open_failures >= 2 and not args.no_reset:
                sn = args.serial
                if sn is None:
                    devs = enumerate_devices()
                    sn = devs[0]["serial"] if devs else None
                if sn and hardware_reset(sn):
                    open_failures = 0
                    _sleep_interruptible(args.reset_settle)
                    continue
            _sleep_interruptible(args.retry_period)
            continue

        # ---- frame loop -------------------------------------------------- #
        stat_t = time.time()
        stat_frames = 0
        stat_bytes = 0
        stat_enc = 0.0
        stat_gaps = 0
        timeouts = 0
        last_fnum = None
        subs_seen = False

        while not STOP:
            try:
                frames = pipe.wait_for_frames(timeout_ms=args.frame_timeout)
                timeouts = 0
            except RuntimeError as exc:
                timeouts += 1
                log("wait_for_frames timeout %d/%d: %s"
                    % (timeouts, args.max_timeouts, exc))
                if timeouts >= args.max_timeouts:
                    log("giving up on this connection, reconnecting")
                    break
                continue

            if align is not None:
                frames = align.process(frames)

            cframe = frames.get_color_frame()
            dframe = frames.get_depth_frame()
            if not cframe or not dframe:
                continue

            fnum = cframe.get_frame_number()
            if last_fnum is not None and fnum > last_fnum + 1:
                stat_gaps += fnum - last_fnum - 1
            last_fnum = fnum

            t_enc = time.time()
            colour = np.asanyarray(cframe.get_data())
            depth = np.asanyarray(dframe.get_data())
            cbytes = enc_colour(colour)
            dbytes = enc_depth(depth)
            enc_ms = (time.time() - t_enc) * 1e3

            header = {
                "seq": seq,
                "t_host": time.time(),
                "t_dev_ms": cframe.get_timestamp(),
                "frame_number": fnum,
                "aligned": align is not None,
                "serial": meta["serial"],
                "model": meta["model"],
                "usb": meta["usb"],
                "fps": meta["fps"],
                "colour": {"enc": colour_wire,
                           "nbytes": len(cbytes),
                           "shape": list(colour.shape)},
                "depth": {"codec": depth_wire,
                          "nbytes": len(dbytes),
                          "raw_nbytes": int(depth.nbytes),
                          "shape": list(depth.shape),
                          "dtype": str(depth.dtype),
                          "scale": meta["depth_scale"]},
                "K": meta["K_color"] if align is not None else meta["K_depth"],
                "K_color": meta["K_color"],
                "K_depth": meta["K_depth"],
                "enc_ms": round(enc_ms, 3),
                "cam_drops": stat_gaps,
            }
            if "T_depth_to_color" in meta:
                header["T_depth_to_color"] = meta["T_depth_to_color"]

            hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
            payload = b"".join((MAGIC, struct.pack("<I", len(hdr)),
                                hdr, cbytes, dbytes))
            try:
                sock.send(payload, flags=zmq.NOBLOCK)
            except zmq.Again:
                pass          # subscriber behind: drop this frame, keep capturing

            seq += 1
            stat_frames += 1
            stat_bytes += len(payload)
            stat_enc += enc_ms

            now = time.time()
            dt = now - stat_t
            if dt >= args.stat_period:
                log("%6.2f fps  %5.1f Mbit/s  enc %4.1f ms  "
                    "cam-drops %d  reconnects %d  seq %d"
                    % (stat_frames / dt, stat_bytes * 8 / dt / 1e6,
                       stat_enc / max(1, stat_frames), stat_gaps,
                       reconnects, seq))
                stat_t, stat_frames, stat_bytes, stat_enc = now, 0, 0, 0.0
                if not subs_seen:
                    subs_seen = True

        try:
            pipe.stop()
            log("pipeline stopped cleanly")
        except RuntimeError as exc:
            log("pipeline stop raised (ignored): %s" % exc)

        if STOP:
            break
        reconnects += 1
        _sleep_interruptible(args.retry_period)

    sock.close(0)
    zctx.term()
    log("exit after %d frames, %d reconnects" % (seq, reconnects))


def _sleep_interruptible(total, step=0.1):
    end = time.time() + total
    while not STOP and time.time() < end:
        time.sleep(min(step, max(0.0, end - time.time())))


# --------------------------------------------------------------------------- #
# systemd unit
# --------------------------------------------------------------------------- #

SERVICE = """\
# Keeps the camera stream up across reboots, crashes and replugs.
#
#   mkdir -p ~/.config/systemd/user
#   python3 ~/head_cam_server.py --print-service > ~/.config/systemd/user/head-cam.service
#   loginctl enable-linger $USER          # so it runs without an ssh session
#   systemctl --user daemon-reload
#   systemctl --user enable --now head-cam
#   systemctl --user status head-cam
#   journalctl --user -u head-cam -f
#
[Unit]
Description=G1 head RealSense D435i ZMQ streamer
StartLimitIntervalSec=0

[Service]
Type=simple
ExecStart={python} {script} {args}
Restart=always
RestartSec=3
# Needed so the restart can take the camera back from the dying instance.
KillSignal=SIGTERM
TimeoutStopSec=10
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=default.target
"""


def print_service(args, argv):
    keep = [a for a in argv if a != "--print-service"]
    print(SERVICE.format(python=sys.executable,
                         script=os.path.abspath(__file__),
                         args=" ".join(keep + ["--takeover"])))


# --------------------------------------------------------------------------- #

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(
        description="Single-owner RealSense D435i -> ZMQ streamer.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--port", type=int, default=DEFAULT_PORT,
                   help="ZMQ PUB port (5555 is used by this repo's pose "
                        "publishers, so keep off it)")
    p.add_argument("--serial", default=None,
                   help="pin to one camera by serial number; recommended once "
                        "you know it, and immune to USB port changes")
    p.add_argument("--model", default="D435",
                   help="substring match on the device name when no serial is "
                        "given; matches D435 and D435I")
    p.add_argument("--size", default="848x480",
                   help="colour WxH. 848x480 is 16:9, which is the sensor's "
                        "full horizontal field of view (70.5 deg); 640x480 is "
                        "4:3 and crops it to 55.8 deg. 1280x720 is the same "
                        "view at 2.26x the pixels and 2.3x the bandwidth. "
                        "Needs a USB 3.2 link -- on 2.1 this falls back")
    p.add_argument("--depth-size", default=None,
                   help="depth WxH; defaults to --size. Align copes with a "
                        "different depth size, so they need not match")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--laser-power", type=float, default=None,
                   help="IR projector power in mW, 0-360 on this D435i "
                        "(firmware default 150). Dark and low-texture "
                        "surfaces return no usable stereo match at the "
                        "default; raising this is the first thing to try "
                        "when an object reads at the wrong depth")
    p.add_argument("--preset", type=int, default=None,
                   choices=sorted(VISUAL_PRESETS),
                   help="depth visual_preset: "
                        + ", ".join("%d=%s" % kv
                                    for kv in sorted(VISUAL_PRESETS.items()))
                        + ". 3 (High Accuracy) raises the confidence "
                          "threshold, so unreliable pixels come back empty "
                          "instead of coming back wrong -- for obstacle "
                          "mapping a hole is safer than a bad number")
    p.add_argument("--quality", type=int, default=85,
                   help="JPEG quality for colour")
    p.add_argument("--depth-codec", default="lz4",
                   choices=("lz4", "zlib", "none"),
                   help="lz4 is ~1.5 ms/frame, zlib ~5 ms, none is 0 ms but "
                        "~195 Mbit/s at 848x480@30")
    p.add_argument("--no-align", action="store_true",
                   help="skip aligning depth to colour (saves ~5 ms on the "
                        "Jetson); the depth->colour extrinsic is then sent in "
                        "the header so the client can do it")
    p.add_argument("--takeover", action="store_true",
                   help="replace a running instance instead of refusing to start")
    p.add_argument("--no-reset", action="store_true",
                   help="never call hardware_reset on a wedged camera")
    p.add_argument("--device-wait", type=float, default=30.0,
                   help="seconds to wait for the camera to appear")
    p.add_argument("--retry-period", type=float, default=2.0)
    p.add_argument("--reset-settle", type=float, default=6.0,
                   help="seconds to wait after a hardware_reset")
    p.add_argument("--frame-timeout", type=int, default=2000,
                   help="wait_for_frames timeout, ms")
    p.add_argument("--max-timeouts", type=int, default=3,
                   help="consecutive frame timeouts before reconnecting")
    p.add_argument("--sndhwm", type=int, default=4)
    p.add_argument("--sndbuf", type=int, default=1 << 21)
    p.add_argument("--stat-period", type=float, default=2.0)
    p.add_argument("--list", action="store_true",
                   help="enumerate RealSense devices and exit")
    p.add_argument("--print-service", action="store_true",
                   help="print a systemd user unit and exit")
    args = p.parse_args(argv)

    def parse_wh(text, what):
        try:
            w, h = text.lower().replace(" ", "").split("x")
            return (int(w), int(h))
        except (ValueError, AttributeError):
            p.error("%s must look like 640x480, got %r" % (what, text))

    args.colour_wh = parse_wh(args.size, "--size")
    args.depth_wh = (parse_wh(args.depth_size, "--depth-size")
                     if args.depth_size else args.colour_wh)

    if args.print_service:
        print_service(args, argv)
        return 0

    if args.list:
        devs = enumerate_devices()
        if not devs:
            print("no RealSense devices visible")
            return 1
        for d in devs:
            print("serial=%s  name=%s  fw=%s  usb=%s\n  port=%s"
                  % (d["serial"], d["name"], d["fw"], d["usb"], d["port"]))
        return 0

    def _stop(signum, _frame):
        global STOP
        STOP = True
        log("signal %d -- shutting down" % signum)

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    acquire_singleton(args.port, args.takeover)
    log("hold singleton lock %s (pid %d)" % (lock_path(args.port), os.getpid()))

    serve(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
