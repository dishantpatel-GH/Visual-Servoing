#!/usr/bin/env python3
"""
head_cam_client.py -- receive the G1 head D435i stream published by
robot/head_cam_server.py on the Jetson.

Run the viewer:

    ~/miniforge3/envs/tv/bin/python perception/head_cam_client.py
    ~/miniforge3/envs/tv/bin/python perception/head_cam_client.py --bench   # headless

Or import it, which is what a pose publisher should do:

    from perception.head_cam_client import HeadCamReceiver

    cam = HeadCamReceiver("tcp://192.168.123.164:5556")
    frame = cam.recv()                 # blocks up to timeout_ms, None on timeout
    colour = frame["colour"]           # HxWx3 uint8 BGR
    depth_m = frame["depth"] * frame["depth_scale"]   # HxW float, metres
    K = frame["K"]                     # 3x3, already matches the colour image

`conflate=True` (the default) means recv() always hands back the newest frame on
the wire rather than working through a backlog, which is what you want for
servoing. Set conflate=False if you need every frame, e.g. for recording.
"""

import argparse
import json
import os
import struct
import sys
import time
import zlib

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

import zmq

MAGIC = b"HCS1"
DEFAULT_ADDR = "tcp://192.168.123.164:5556"


class StreamError(RuntimeError):
    pass


def _decompress_depth(raw, codec, shape, dtype, raw_nbytes):
    if codec == "none":
        buf = raw
    elif codec == "zlib":
        buf = zlib.decompress(raw)
    elif codec == "lz4":
        try:
            import lz4.block as lz4b
        except ImportError:
            raise StreamError(
                "server is sending lz4-compressed depth but lz4 is not "
                "installed here.\n"
                "  pip install lz4      (or restart the server with "
                "--depth-codec zlib)")
        buf = lz4b.decompress(raw, uncompressed_size=raw_nbytes)
    else:
        raise StreamError("unknown depth codec %r" % codec)

    if len(buf) != raw_nbytes:
        raise StreamError("depth payload is %d bytes, header says %d"
                          % (len(buf), raw_nbytes))
    return np.frombuffer(buf, dtype=np.dtype(dtype)).reshape(shape)


def _decode_colour(raw, enc, shape):
    if enc == "jpg":
        if cv2 is None:
            raise StreamError("colour is JPEG but cv2 is not available here")
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise StreamError("cv2.imdecode failed on %d bytes" % len(raw))
        return img
    if enc == "bgr8":
        return np.frombuffer(raw, np.uint8).reshape(shape)
    raise StreamError("unknown colour encoding %r" % enc)


class HeadCamReceiver(object):
    """ZMQ SUB side of head_cam_server.py.

    Tracks sequence numbers, so `lost` is a real count of frames that the
    network or this process dropped, not an estimate.
    """

    def __init__(self, addr=DEFAULT_ADDR, timeout_ms=2000, conflate=True):
        self.addr = addr
        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.SUB)
        self.sock.setsockopt(zmq.SUBSCRIBE, b"")
        self.sock.setsockopt(zmq.RCVTIMEO, int(timeout_ms))
        if conflate:
            # Only legal because the server sends each frame as ONE zmq part;
            # ZMQ_CONFLATE silently misbehaves with multipart messages.
            self.sock.setsockopt(zmq.CONFLATE, 1)
        else:
            self.sock.setsockopt(zmq.RCVHWM, 4)
        self.sock.connect(addr)

        self.received = 0
        self.lost = 0
        self._last_seq = None

    def recv(self):
        """Newest frame as a dict, or None on timeout."""
        try:
            buf = self.sock.recv()
        except zmq.Again:
            return None

        if len(buf) < 8 or buf[:4] != MAGIC:
            raise StreamError("bad magic %r -- is something else on this port?"
                              % buf[:4])
        hlen = struct.unpack("<I", buf[4:8])[0]
        off = 8 + hlen
        hdr = json.loads(buf[8:off].decode("utf-8"))

        cn = hdr["colour"]["nbytes"]
        dn = hdr["depth"]["nbytes"]
        if off + cn + dn != len(buf):
            raise StreamError("length mismatch: header %d+%d+%d != %d bytes"
                              % (off, cn, dn, len(buf)))

        colour = _decode_colour(buf[off:off + cn], hdr["colour"]["enc"],
                                hdr["colour"]["shape"])
        depth = _decompress_depth(buf[off + cn:], hdr["depth"]["codec"],
                                  hdr["depth"]["shape"], hdr["depth"]["dtype"],
                                  hdr["depth"]["raw_nbytes"])

        seq = hdr["seq"]
        if self._last_seq is not None and seq > self._last_seq + 1:
            self.lost += seq - self._last_seq - 1
        self._last_seq = seq
        self.received += 1

        k = hdr["K"]
        K = np.array([[k["fx"], 0.0, k["cx"]],
                      [0.0, k["fy"], k["cy"]],
                      [0.0, 0.0, 1.0]], dtype=np.float64)

        return {
            "colour": colour,
            "depth": depth,
            "depth_scale": float(hdr["depth"]["scale"]),
            "K": K,
            "intrinsics": k,
            "aligned": bool(hdr["aligned"]),
            "seq": seq,
            "t_host": float(hdr["t_host"]),
            "t_dev_ms": float(hdr["t_dev_ms"]),
            "serial": hdr["serial"],
            "model": hdr.get("model", "?"),
            "usb": hdr.get("usb", "?"),
            "fps": hdr.get("fps"),
            "cam_drops": hdr.get("cam_drops", 0),
            "enc_ms": hdr.get("enc_ms"),
            "nbytes": len(buf),
            "header": hdr,
        }

    def recv_blocking(self, tries=5):
        """recv() but retry on timeout, so a late-starting server still works."""
        for _ in range(max(1, tries)):
            frame = self.recv()
            if frame is not None:
                return frame
        return None

    def close(self):
        self.sock.close(0)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def colourise_depth(depth, scale, near=0.2, far=4.0):
    """Metric-anchored colour map, so the picture means the same thing twice."""
    metres = depth.astype(np.float32) * scale
    valid = metres > 0
    norm = np.clip((metres - near) / max(1e-6, far - near), 0.0, 1.0)
    img8 = (norm * 255.0).astype(np.uint8)
    if cv2 is not None:
        out = cv2.applyColorMap(img8, cv2.COLORMAP_TURBO)
    else:
        out = np.dstack([img8] * 3)
    out[~valid] = 0
    return out


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Viewer for the G1 head D435i ZMQ stream.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--addr", default=DEFAULT_ADDR)
    p.add_argument("--timeout-ms", type=int, default=2000)
    p.add_argument("--every", action="store_true",
                   help="take every frame instead of only the newest "
                        "(turns ZMQ_CONFLATE off); use when recording")
    p.add_argument("--bench", action="store_true",
                   help="no windows, just throughput and loss numbers")
    p.add_argument("--near", type=float, default=0.2,
                   help="depth colour map near clip, metres")
    p.add_argument("--far", type=float, default=4.0,
                   help="depth colour map far clip, metres")
    p.add_argument("--save-dir", default="data/head_cam",
                   help="where 's' writes frames")
    p.add_argument("--seconds", type=float, default=0.0,
                   help="stop after this long (0 = until q / Ctrl-C)")
    args = p.parse_args(argv)

    if not args.bench and cv2 is None:
        sys.exit("cv2 is needed for the viewer; use --bench, or run with "
                 "~/miniforge3/envs/tv/bin/python")

    print("connecting to %s ..." % args.addr)
    cam = HeadCamReceiver(args.addr, args.timeout_ms, conflate=not args.every)

    first = cam.recv_blocking(tries=5)
    if first is None:
        sys.exit(
            "no frames within %d ms x5.\n"
            "On the robot, check:  ssh unitree@192.168.123.164 "
            "'~/camenv/bin/python ~/head_cam_server.py --list'\n"
            "and that the server is running and bound to this port."
            % args.timeout_ms)

    h, w = first["depth"].shape
    ch, cw = first["colour"].shape[:2]
    print("%s (%s) usb=%s  colour %dx%d  depth %dx%d  aligned=%s  "
          "depth_scale=%.6f" % (first["model"], first["serial"], first["usb"],
                                cw, ch, w, h, first["aligned"],
                                first["depth_scale"]))
    print("K = fx %.2f fy %.2f cx %.2f cy %.2f"
          % (first["intrinsics"]["fx"], first["intrinsics"]["fy"],
             first["intrinsics"]["cx"], first["intrinsics"]["cy"]))
    if not args.bench:
        print("keys: q quit   s save frame")

    t_start = time.time()
    t_stat = t_start
    n = 0
    nbytes = 0
    timeouts = 0
    saved = 0
    show_depth = True

    try:
        while True:
            frame = cam.recv()
            if frame is None:
                timeouts += 1
                print("... no frame for %d ms (server down?)" % args.timeout_ms)
                if args.seconds and time.time() - t_start > args.seconds:
                    break
                continue

            n += 1
            nbytes += frame["nbytes"]

            if not args.bench:
                depth_bgr = colourise_depth(frame["depth"],
                                            frame["depth_scale"],
                                            args.near, args.far)
                colour = frame["colour"]
                if depth_bgr.shape[:2] != colour.shape[:2]:
                    depth_bgr = cv2.resize(depth_bgr,
                                           (colour.shape[1], colour.shape[0]),
                                           interpolation=cv2.INTER_NEAREST)
                mid = frame["depth"][frame["depth"].shape[0] // 2,
                                     frame["depth"].shape[1] // 2]
                banner = "seq %d  %.1f mm at centre  cam-drops %d  lost %d" % (
                    frame["seq"], mid * frame["depth_scale"] * 1e3,
                    frame["cam_drops"], cam.lost)
                view = np.hstack([colour, depth_bgr])
                cv2.putText(view, banner, (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(view, banner, (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow("G1 head D435i  --  colour | depth", view)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    os.makedirs(args.save_dir, exist_ok=True)
                    stem = os.path.join(args.save_dir,
                                        "head_%06d" % frame["seq"])
                    cv2.imwrite(stem + "_colour.png", colour)
                    cv2.imwrite(stem + "_depth.png", frame["depth"])
                    np.save(stem + "_K.npy", frame["K"])
                    saved += 1
                    print("saved %s_{colour,depth}.png (+ K.npy)" % stem)

            now = time.time()
            if now - t_stat >= 2.0:
                dt = now - t_stat
                print("%6.2f fps  %5.1f Mbit/s  enc %s ms  cam-drops %d  "
                      "lost-in-transit %d  seq %d"
                      % (n / dt, nbytes * 8 / dt / 1e6, frame["enc_ms"],
                         frame["cam_drops"], cam.lost, frame["seq"]))
                t_stat, n, nbytes = now, 0, 0

            if args.seconds and time.time() - t_start > args.seconds:
                break
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        cam.close()
        if not args.bench and cv2 is not None:
            cv2.destroyAllWindows()

    total = time.time() - t_start
    print("\n%d frames in %.1f s (%.2f fps avg), %d lost in transit, "
          "%d receive timeouts, %d saved"
          % (cam.received, total, cam.received / max(1e-6, total),
             cam.lost, timeouts, saved))
    return 0


if __name__ == "__main__":
    sys.exit(main())
