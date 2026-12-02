#!/usr/bin/env python3
"""
capture_head_cam.py -- record real head-D435i frames to disk so depth code can
be developed and compared offline against the same data twice.

The point is repeatability. Depth filtering, TSDF truncation and voxel size all
have to be judged on the sensor's actual noise, and you cannot judge them on a
live stream because every run sees a different frame. So: capture once, then
replay the capture as often as you like.

    # robot/head_cam_server.py must already be running on the Jetson
    ~/miniforge3/envs/tv/bin/python scripts/capture_head_cam.py --frames 30 \
        --out data/head_cam_real/table

Writes <out>.npz (the depth stack, in raw uint16 as it came off the wire, plus
K and the stream metadata) and <out>_colour/NNN.jpg for eyeballing.

Needs zmq and lz4, which live in the `tv` env, not the curobo env -- that split
is why this is a separate capture step rather than part of the evaluation.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from perception.head_cam_client import DEFAULT_ADDR, HeadCamReceiver, colourise_depth  # noqa: E402

try:
    import cv2
except ImportError:
    cv2 = None


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--addr", default=DEFAULT_ADDR)
    p.add_argument("--frames", type=int, default=30,
                   help="how many consecutive frames to keep")
    p.add_argument("--out", default="data/head_cam_real/capture",
                   help="output path prefix (no extension)")
    p.add_argument("--warmup", type=float, default=1.5,
                   help="seconds to let auto-exposure settle before keeping "
                        "anything")
    p.add_argument("--no-colour", action="store_true",
                   help="skip the jpg dump")
    args = p.parse_args()

    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)

    # conflate=False: a capture wants consecutive frames, not the newest one.
    # Temporal noise only means something if the frames are actually adjacent.
    cam = HeadCamReceiver(args.addr, timeout_ms=4000, conflate=False)

    first = cam.recv_blocking(tries=5)
    if first is None:
        sys.exit("no frames from %s -- is head_cam_server.py running on the "
                 "Jetson?" % args.addr)

    print("connected: %s %s on %s, %s, depth scale %g m/unit, aligned=%s"
          % (first["model"], first["serial"], first["usb"],
             "x".join(str(v) for v in reversed(first["depth"].shape)),
             first["depth_scale"], first["aligned"]))

    t_end = time.time() + args.warmup
    while time.time() < t_end:
        cam.recv()

    depths, colours, seqs, stamps = [], [], [], []
    t0 = time.time()
    while len(depths) < args.frames:
        f = cam.recv()
        if f is None:
            print("timeout after %d frames" % len(depths))
            break
        depths.append(f["depth"])
        colours.append(f["colour"])
        seqs.append(f["seq"])
        stamps.append(f["t_host"])
    dt = time.time() - t0
    cam.close()

    if not depths:
        sys.exit("captured nothing")

    stack = np.stack(depths)
    meta = dict(
        addr=args.addr, serial=first["serial"], model=first["model"],
        usb=first["usb"], depth_scale=first["depth_scale"],
        aligned=first["aligned"], intrinsics=first["intrinsics"],
        fps_stream=first["fps"], captured_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                            time.gmtime()),
        frames=int(stack.shape[0]), seq_first=int(seqs[0]),
        seq_last=int(seqs[-1]), lost=int(cam.lost),
    )
    np.savez_compressed(out + ".npz", depth=stack, K=first["K"],
                        seq=np.array(seqs), t_host=np.array(stamps),
                        meta=json.dumps(meta))

    valid = (stack > 0).mean(axis=(1, 2))
    print("kept %d frames in %.1f s (%.1f fps), seq %d..%d, lost %d"
          % (stack.shape[0], dt, stack.shape[0] / max(dt, 1e-6),
             seqs[0], seqs[-1], cam.lost))
    print("valid depth pixels: %.1f%% mean (%.1f%% min)"
          % (100 * valid.mean(), 100 * valid.min()))
    print("wrote %s.npz  (%.1f MB)"
          % (out, os.path.getsize(out + ".npz") / 1e6))

    if not args.no_colour and cv2 is not None:
        cdir = out + "_colour"
        os.makedirs(cdir, exist_ok=True)
        for i, (c, d) in enumerate(zip(colours, depths)):
            cv2.imwrite(os.path.join(cdir, "%03d.jpg" % i), c)
            if i == 0:
                cv2.imwrite(os.path.join(cdir, "000_depth.jpg"),
                            colourise_depth(d, first["depth_scale"]))
        print("wrote %s/ (%d jpgs + a depth preview)" % (cdir, len(colours)))


if __name__ == "__main__":
    main()
