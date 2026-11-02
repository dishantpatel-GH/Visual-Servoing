#!/usr/bin/env python3
"""
Standalone RealSense D405 recorder. No detection, no FoundationPose, no Docker.

    mamba activate tv
    python record_d405.py                 # record colour, Ctrl+C to stop
    python record_d405.py --depth         # also keep 16-bit depth for replay
    python record_d405.py --depth --ir    # depth + the infrared pair, for training
    python record_d405.py --wait-for-key  # press 'r' in the preview to start
    python record_d405.py --show-depth --wait-for-key   # live depth window, record nothing until 'r'
    python record_d405.py --list          # show attached cameras and exit

--show-depth opens a second window with the live depth map (see DepthView):
raw depth, no filters, so the holes and spikes a shiny part produces stay
visible. Hover over the part for readings; 'h' paints the holes onto colour.

Writes to data/recordings/d405_<timestamp>/:
    colour.mp4      the colour stream
    meta.json       intrinsics, serial, fps, frame count
    timestamps.csv  per-frame capture time, so dropped frames are visible
    depth_u16.raw   only with --depth: raw 16-bit depth, frame-major (H*W per frame)
    ir1_u8.raw      only with --ir: left infrared, 8-bit, frame-major
    ir2_u8.raw      only with --ir: right infrared, 8-bit, frame-major

Colour only by default -- depth is not even streamed unless --depth or
--show-depth is given, and only --depth writes it to disk.

Read the depth back with:
    meta  = json.load(open("meta.json"))
    d     = np.fromfile("depth_u16.raw", np.uint16).reshape(-1, meta["height"], meta["width"])
    metres = d * meta["depth_scale"]

Read the infrared back the same way:
    ir = np.fromfile("ir1_u8.raw", np.uint8).reshape(-1, meta["height"], meta["width"])
"""

import argparse
import json
import os
import queue
import threading
import time

import cv2
import numpy as np
import pyrealsense2 as rs

ROOT = os.path.dirname(os.path.abspath(__file__))


class Writer:
    """
    Disk writes on their own thread.

    Inline, an mp4 write spikes to ~19 ms and a 814 kB depth frame to ~23 ms
    whenever the filesystem flushes, which is enough to drop frames at 30 Hz.
    The queue blocks rather than dropping, so the files never get gaps.
    """

    def __init__(self, out_dir, fps, size, depth=False, ir=False):
        self.dir = out_dir
        os.makedirs(self.dir, exist_ok=True)
        self.colour = cv2.VideoWriter(os.path.join(self.dir, "colour.mp4"),
                                      cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self.colour.isOpened():
            raise RuntimeError(f"could not open a video writer in {self.dir}")
        self.depth = open(os.path.join(self.dir, "depth_u16.raw"), "wb") if depth else None
        # Infrared goes to a raw file, not an mp4. It is the channel a classifier
        # would actually read, and mp4 would quantise and block-compress exactly
        # the faint shading and rim contours that distinguish one face from the
        # other. 8 bits x 848 x 480 is 407 kB/frame, half what depth costs.
        self.ir = [open(os.path.join(self.dir, f"ir{i}_u8.raw"), "wb")
                   for i in (1, 2)] if ir else None
        self.stamps = open(os.path.join(self.dir, "timestamps.csv"), "w")
        self.stamps.write("frame,t_capture_s,t_host_s\n")
        self.frames, self.max_queue, self.t0 = 0, 0, time.time()
        self._q = queue.Queue(maxsize=120)
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()

    def _drain(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            bgr, depth_bytes, ir_bytes, line = item
            self.colour.write(bgr)
            self.stamps.write(line)
            if depth_bytes is not None:
                self.depth.write(depth_bytes)
            if ir_bytes is not None:
                for f, b in zip(self.ir, ir_bytes):
                    if b is not None:
                        f.write(b)

    def add(self, bgr, depth_u16, t_capture, t_host, ir_frames=None):
        # Every array aliases a buffer librealsense recycles, so all are copied.
        self._q.put((bgr.copy(),
                     None if self.depth is None or depth_u16 is None
                     else np.ascontiguousarray(depth_u16).tobytes(),
                     None if self.ir is None or ir_frames is None
                     else [None if a is None else np.ascontiguousarray(a).tobytes()
                           for a in ir_frames],
                     f"{self.frames},{t_capture:.6f},{t_host:.6f}\n"))
        self.max_queue = max(self.max_queue, self._q.qsize())
        self.frames += 1

    @property
    def seconds(self):
        return time.time() - self.t0

    def close(self):
        self._q.put(None)
        self._thread.join(timeout=60.0)
        self.colour.release()
        if self.depth is not None:
            self.depth.close()
        for f in (self.ir or []):
            f.close()
        self.stamps.close()


def _label(img, text, org, colour=(255, 255, 255), scale=0.5):
    """Text with a black outline, readable on any background."""
    for col, th in (((0, 0, 0), 3), (colour, 1)):
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


class DepthView:
    """
    Live depth window, to see what the D405 makes of a surface before recording.

    Shiny metal is the case it is for. A specular highlight sits in a different
    place in each imager, so the stereo match fails there and the depth comes
    back as a hole (0) or as a spike. The window shows raw depth with no
    post-processing on purpose: the spatial, temporal and hole-filling filters
    would paint over exactly the holes and spikes you want to see.

        colour map   near (blue) -> far (red) across --depth-range
        black        no depth, the stereo match failed
        grey         valid depth, farther than the far limit
        white        valid depth, nearer than the near limit

    Hover the mouse over the part, in either window, to read the depth under the
    cursor and the median, spread and hole fraction in a box around it. 'h'
    swaps the colour map for the colour image with the holes painted magenta,
    which shows where on the part the depth is missing.
    """

    WIN = "D405 depth"
    HOLE_BGR = (255, 0, 255)
    FAR_BGR = (90, 90, 90)

    def __init__(self, depth_scale, near_m, far_m, box_px=41):
        self.mm_per_unit = depth_scale * 1000.0
        self.near, self.far = near_m * 1000.0, far_m * 1000.0
        self.half = box_px // 2
        self.mouse = None
        self.holes_on_colour = False
        self.bar = cv2.applyColorMap(np.tile(np.arange(256, dtype=np.uint8), (10, 1)),
                                     cv2.COLORMAP_TURBO)

    def attach(self, *windows):
        """Create the windows and listen for the mouse in all of them."""
        for w in windows:
            cv2.namedWindow(w)
            cv2.setMouseCallback(w, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            self.mouse = (x, y)

    def toggle(self):
        self.holes_on_colour = not self.holes_on_colour

    def _box(self, shape):
        """Cursor (x, y) and the box around it as (x0, y0, x1, y1), or None."""
        if self.mouse is None:
            return None
        h, w = shape[:2]
        x = min(max(self.mouse[0], 0), w - 1)
        y = min(max(self.mouse[1], 0), h - 1)
        return (x, y), (max(x - self.half, 0), max(y - self.half, 0),
                        min(x + self.half + 1, w), min(y + self.half + 1, h))

    def draw_box(self, img):
        b = self._box(img.shape)
        if b is not None:
            (x, y), (x0, y0, x1, y1) = b
            cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 255), 1)
            cv2.drawMarker(img, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 9, 1)

    def render(self, depth_u16, bgr):
        mm = depth_u16.astype(np.float32) * self.mm_per_unit
        hole = depth_u16 == 0
        if self.holes_on_colour and bgr.shape[:2] == hole.shape:
            img = bgr.copy()
            img[hole] = self.HOLE_BGR
            legend = "magenta = no depth"
        else:
            t = np.clip((mm - self.near) * (255.0 / (self.far - self.near)), 0, 255)
            img = cv2.applyColorMap(t.astype(np.uint8), cv2.COLORMAP_TURBO)
            img[mm > self.far] = self.FAR_BGR
            img[~hole & (mm < self.near)] = (255, 255, 255)
            img[hole] = 0
            legend = "black = no depth   grey = beyond far   white = too near"

        lines = [f"holes {100 * hole.mean():4.1f}% of frame   {legend}"]
        b = self._box(img.shape)
        if b is None:
            lines.append("hover over the part to read depth")
        else:
            (x, y), (x0, y0, x1, y1) = b
            self.draw_box(img)
            v = mm[y, x]
            lines.append(f"cursor ({x},{y})  " + (f"{v:.1f} mm" if v > 0 else "no depth"))
            win = mm[y0:y1, x0:x1]
            good = win[win > 0]
            if good.size:
                lines.append(f"box {x1 - x0}x{y1 - y0}px  median {np.median(good):.1f} mm  "
                             f"std {good.std():.1f} mm  holes {100 * (1 - good.size / win.size):.0f}%")
            else:
                lines.append(f"box {x1 - x0}x{y1 - y0}px  no depth at all")
        for i, s in enumerate(lines):
            _label(img, s, (10, 22 + 22 * i))

        h = img.shape[0]
        if not self.holes_on_colour:
            img[h - 28:h - 18, 10:10 + self.bar.shape[1]] = self.bar
            _label(img, f"{self.near:.0f} mm", (10, h - 32), scale=0.45)
            _label(img, f"{self.far:.0f} mm", (10 + self.bar.shape[1] - 50, h - 32), scale=0.45)
        _label(img, "'h' " + ("depth map" if self.holes_on_colour else "holes on colour"),
               (img.shape[1] - 170, h - 12), scale=0.45)
        return img

    def show(self, depth_u16, bgr):
        cv2.imshow(self.WIN, self.render(depth_u16, bgr))


def list_devices():
    devs = list(rs.context().query_devices())
    if not devs:
        print("no RealSense devices attached")
        return
    for d in devs:
        print(f"  {d.get_info(rs.camera_info.name)}"
              f"  serial {d.get_info(rs.camera_info.serial_number)}"
              f"  firmware {d.get_info(rs.camera_info.firmware_version)}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="list cameras and exit")
    p.add_argument("--serial", default=None, help="pick a camera by serial number")
    p.add_argument("--width", type=int, default=848)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--depth", action="store_true",
                   help="also stream and store 16-bit depth (~24 MB/s, ~1.4 GB per "
                        "minute). Without it nothing but colour is opened.")
    p.add_argument("--ir", action="store_true",
                   help="also store the infrared pair as raw Y8 (~0.4 MB per frame per "
                        "imager). On the D405 these are ambient-lit monochrome: it has "
                        "no IR projector and its imagers have an IR-cut filter.")
    p.add_argument("--ir-indices", type=int, nargs="+", default=[1, 2],
                   metavar="N", help="which infrared imagers to store (1=left, 2=right). "
                        "Use --ir-indices 1 for half the data and half the USB bandwidth.")
    p.add_argument("--show-depth", action="store_true",
                   help="open a live depth window next to the colour preview: raw depth, "
                        "no filters, hover for readings, 'h' paints holes onto colour. "
                        "Streams depth even without --depth, but only --depth saves it.")
    p.add_argument("--depth-range", type=float, nargs=2, default=[0.07, 0.50],
                   metavar=("NEAR", "FAR"),
                   help="metres spanned by the depth colour map (default 0.07 0.50, the "
                        "D405's working range). Tighten it around the part to see small "
                        "bumps and spikes, e.g. --depth-range 0.15 0.25")
    p.add_argument("--no-align", action="store_true",
                   help="do not align depth to colour (keeps each sensor's own frame)")
    p.add_argument("--out", default=os.path.join(ROOT, "data", "recordings"))
    p.add_argument("--wait-for-key", action="store_true",
                   help="wait for 'r' in the preview window instead of recording at once")
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--duration", type=float, default=0.0, help="seconds; 0 = until Ctrl+C")
    args = p.parse_args()

    if args.list:
        list_devices()
        return
    if args.show_depth and args.no_preview:
        print("[note] --show-depth needs the preview; ignoring it with --no-preview")
        args.show_depth = False
    if not 0 <= args.depth_range[0] < args.depth_range[1]:
        raise SystemExit("--depth-range needs 0 <= NEAR < FAR (metres)")
    # Depth is streamed to save it, to look at it, or both.
    want_depth = args.depth or args.show_depth

    # The FoundationPose container runs as root, so if it has written here the
    # directory is root-owned and this process cannot add to it. Say so plainly
    # rather than dying in os.makedirs sixty frames later.
    probe = args.out
    while probe and not os.path.exists(probe):
        probe = os.path.dirname(probe)
    if probe and not os.access(probe, os.W_OK):
        raise SystemExit(
            f"cannot write to {args.out}\n"
            f"  {probe} is owned by {__import__('pwd').getpwuid(os.stat(probe).st_uid).pw_name}\n"
            f"  fix it once with:  sudo chown -R $USER:$USER {probe}\n"
            f"  or choose another location with --out <dir>")

    devs = list(rs.context().query_devices())
    if not devs:
        raise SystemExit("no RealSense device found (check the USB cable)")

    pipeline = rs.pipeline()
    config = rs.config()
    if args.serial:
        config.enable_device(args.serial)
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    # Colour only unless depth was asked for: streaming depth we never save or
    # show costs USB bandwidth and an alignment pass for nothing.
    if want_depth:
        config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    # Infrared is the raw stereo pair, Y8. The D405 has no IR projector and its
    # imagers carry an IR-cut filter, so these are ambient-lit monochrome views,
    # not the actively-illuminated IR a D435i gives. They are still worth having:
    # a monochrome channel does not blow out the way the colour stream does on a
    # white part, and index 1 is the same imager the colour stream comes from.
    for i in (args.ir_indices if args.ir else []):
        config.enable_stream(rs.stream.infrared, i, args.width, args.height,
                             rs.format.y8, args.fps)

    profile = pipeline.start(config)
    dev = profile.get_device()
    depth_scale = dev.first_depth_sensor().get_depth_scale() if want_depth else None
    align = rs.align(rs.stream.color) if (want_depth and not args.no_align) else None
    name = dev.get_info(rs.camera_info.name)
    serial = dev.get_info(rs.camera_info.serial_number)
    streams = ["colour"] + (["depth"] if args.depth else
                            ["depth (view only, not saved)"] if want_depth else []) \
              + ([f"ir{i}" for i in args.ir_indices] if args.ir else [])
    print(f"[camera] {name}  serial {serial}  {args.width}x{args.height} @ {args.fps}  "
          + " + ".join(streams)
          + (f"  (depth scale {depth_scale:.6f})" if want_depth else ""))
    depth_view = None
    if args.show_depth:
        depth_view = DepthView(depth_scale, *args.depth_range)
        depth_view.attach("D405", DepthView.WIN)
        print(f"[depth] colour map {args.depth_range[0]:.3f}-{args.depth_range[1]:.3f} m; "
              "hover over the part for readings, 'h' toggles holes-on-colour")
    if args.ir and not want_depth:
        print("[note] --ir without --depth: the infrared pair is NOT aligned to colour, "
              "and alignment needs depth. Prefer --depth --ir together.")

    rec = None
    if args.wait_for_key and not args.no_preview:
        print("[keys] press 'r' IN THE PREVIEW WINDOW to start, 'q' or Ctrl+C to stop")
    else:
        print("[keys] recording from the first frame; 'q' or Ctrl+C to stop")

    n_seen, t_start, last_report = 0, time.time(), 0.0
    try:
        while True:
            frames = pipeline.wait_for_frames()
            t_host = time.time()
            if align is not None:
                frames = align.process(frames)
            c = frames.get_color_frame()
            if not c:
                continue
            depth_u16 = None
            if want_depth:
                d = frames.get_depth_frame()
                if not d:
                    continue
                depth_u16 = np.asanyarray(d.get_data())
            ir_frames = None
            if args.ir:
                ir_frames = []
                for i in args.ir_indices:
                    f = frames.get_infrared_frame(i)
                    ir_frames.append(np.asanyarray(f.get_data()) if f else None)
                if all(a is None for a in ir_frames):
                    continue
            n_seen += 1

            bgr = np.asanyarray(c.get_data())

            t_capture = t_host
            try:
                if c.get_frame_timestamp_domain() in (rs.timestamp_domain.global_time,
                                                      rs.timestamp_domain.system_time):
                    t_capture = c.get_timestamp() / 1000.0
            except Exception:
                pass

            if rec is None and not args.wait_for_key:
                intr = c.profile.as_video_stream_profile().get_intrinsics()
                rec = start(args, bgr, serial, name, depth_scale, intr)

            if rec is not None:
                rec.add(bgr, depth_u16, t_capture, t_host, ir_frames)
                if rec.seconds - last_report >= 2.0:
                    last_report = rec.seconds
                    print(f"\r[rec] {rec.frames:6d} frames  {rec.seconds:6.1f} s  "
                          f"{rec.frames/max(rec.seconds,1e-6):5.1f} fps  "
                          f"queue {rec.max_queue}", end="", flush=True)
                if args.duration and rec.seconds >= args.duration:
                    break

            if not args.no_preview:
                view = bgr.copy()
                label = (f"REC {rec.seconds:5.1f}s  {rec.frames:5d}f" if rec
                         else "press 'r' to record")
                if rec is not None:
                    cv2.circle(view, (18, 20), 8, (0, 0, 255), -1)
                for col, th in (((0, 0, 0), 3), ((0, 0, 255) if rec else (0, 200, 255), 1)):
                    cv2.putText(view, label, (34, 27), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, col, th, cv2.LINE_AA)
                if depth_view is not None:
                    depth_view.draw_box(view)
                cv2.imshow("D405", view)
                if depth_view is not None:
                    depth_view.show(depth_u16, bgr)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    break
                if key == ord('h') and depth_view is not None:
                    depth_view.toggle()
                if key == ord('r') and rec is None:
                    intr = c.profile.as_video_stream_profile().get_intrinsics()
                    rec = start(args, bgr, serial, name, depth_scale, intr)
    except KeyboardInterrupt:
        pass
    finally:
        if rec is not None:
            rec.close()
            meta_path = os.path.join(rec.dir, "meta.json")
            meta = json.load(open(meta_path))
            meta["frames"] = rec.frames
            meta["seconds"] = round(rec.seconds, 3)
            meta["measured_fps"] = round(rec.frames / max(rec.seconds, 1e-6), 2)
            json.dump(meta, open(meta_path, "w"), indent=2)
            print(f"\n[rec] {rec.frames} frames in {rec.seconds:.1f} s "
                  f"({meta['measured_fps']:.1f} fps), peak queue {rec.max_queue}")
            print(f"[rec] saved to {rec.dir}")
            for f in sorted(os.listdir(rec.dir)):
                mb = os.path.getsize(os.path.join(rec.dir, f)) / 2 ** 20
                print(f"        {f:16s} {mb:9.1f} MB")
        else:
            print(f"\n[rec] nothing recorded ({n_seen} frames seen)")
        pipeline.stop()
        cv2.destroyAllWindows()


def start(args, bgr, serial, name, depth_scale, intr):
    base = os.path.join(args.out, time.strftime("d405_%Y%m%d_%H%M%S"))
    out, k = base, 1
    while os.path.exists(out):                 # two runs in the same second
        out, k = f"{base}_{k}", k + 1
    rec = Writer(out, args.fps, (bgr.shape[1], bgr.shape[0]), args.depth, args.ir)
    json.dump(dict(camera=name, serial=serial,
                   width=bgr.shape[1], height=bgr.shape[0], fps=args.fps,
                   depth_scale=depth_scale, depth_saved=bool(args.depth),
                   depth_dtype="uint16", depth_layout="frame-major, H*W per frame",
                   ir_saved=bool(args.ir),
                   ir_indices=list(args.ir_indices) if args.ir else [],
                   ir_dtype="uint8", ir_layout="frame-major, H*W per frame",
                   ir_note=("D405: no IR projector and an IR-cut filter on the "
                            "imagers, so this is ambient-lit monochrome, not "
                            "projector-lit IR as on a D435i"),
                   aligned_depth_to_colour=not args.no_align,
                   K=[[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]],
                   distortion=list(intr.coeffs), model=str(intr.model),
                   created=time.strftime("%Y-%m-%d %H:%M:%S")),
              open(os.path.join(out, "meta.json"), "w"), indent=2)
    extra = [x for x, on in (("depth", args.depth), ("ir", args.ir)) if on]
    print(f"\n[rec] recording to {out}" + (f"  (with {' + '.join(extra)})" if extra else ""))
    return rec


if __name__ == "__main__":
    main()
