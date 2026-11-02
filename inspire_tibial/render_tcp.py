#!/usr/bin/env python3
"""
Render the right Inspire FTP hand at the pre-grasp and grasp poses, with the
pinch TCP and the tibial plate drawn where the pads would hold it.

A picture is the cheap check that the solved curls are a real grasp. The solver
only knows pad distance and pad facing; it cannot see that a finger has driven
through the part, that the plate would sit on the knuckles rather than the pads,
or that the pinch has landed on the part's rim instead of its body. All three
would pass every number in find_tcp.py.

    python inspire_tibial/render_tcp.py
    python inspire_tibial/render_tcp.py --span 50 --out /tmp/grasp50.png
"""

import argparse
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hand_kinematics import Hand, WRIST, THUMB_TIP, INDEX_TIP, rpy_to_R   # noqa: E402
from find_tcp import PLATE, solve, pad_frames                            # noqa: E402

HAND_LINKS = ("right_base_link", "right_thumb_", "right_index_", "right_middle_",
              "right_ring_", "right_little_")


def visual_meshes(urdf):
    """{link: [(mesh, T_link_mesh)]} for the links we draw."""
    root = ET.parse(urdf).getroot()
    base = os.path.dirname(urdf)
    out = {}
    for link in root.findall("link"):
        name = link.get("name")
        if not name.startswith(HAND_LINKS):
            continue
        for vis in link.findall("visual"):
            geo = vis.find("geometry/mesh")
            if geo is None:
                continue
            path = os.path.join(base, geo.get("filename"))
            if not os.path.exists(path):
                continue
            o = vis.find("origin")
            T = np.eye(4)
            if o is not None:
                T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
                T[:3, :3] = rpy_to_R(*[float(v) for v in o.get("rpy", "0 0 0").split()])
            m = trimesh.load(path, force="mesh")
            s = geo.get("scale")
            if s:
                m.apply_scale([float(v) for v in s.split()])
            out.setdefault(name, []).append((m, T))
    return out


def plate_mesh(p, R, span_axis, colour):
    """
    The plate as a box centred on the TCP, with the SPANNED dimension along the
    pinch axis.

    The TCP frame's +Z is the closing direction, so the dimension the pads grip
    goes in local z and the other two fill x and y. Written out directly rather
    than through a permutation matrix -- the first version built one and put the
    72 mm across the pinch instead of along it, which looked plausible in the
    render and was wrong.
    """
    L, W, H = PLATE["length"], PLATE["width"], PLATE["height"]
    ext = [W, H, L] if span_axis == "length" else [L, H, W]
    box = trimesh.creation.box(extents=ext)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    box.apply_transform(T)
    box.visual.face_colors = colour
    return box


def marker(p, r, colour):
    s = trimesh.creation.icosphere(subdivisions=2, radius=r)
    s.apply_translation(p)
    s.visual.face_colors = colour
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--span", type=float, default=PLATE["length"] * 1000)
    ap.add_argument("--clearance", type=float, default=10.0)
    ap.add_argument("--squeeze", type=float, default=2.0)
    ap.add_argument("--out", default=os.path.join(HERE, "tcp_render.png"))
    ap.add_argument("--curl-ratio", type=float, default=2.0,
                   help="index curl >= this x thumb curl; must match find_tcp.py "
                        "or the picture shows a pose the solver did not pick")
    ap.add_argument("--others", type=float, default=1.2,
                   help="radians to curl middle/ring/little clear of the pinch")
    ap.add_argument("--res", type=int, default=760)
    args = ap.parse_args()

    h = Hand()
    vis = visual_meshes(h.path)
    print(f"{sum(len(v) for v in vis.values())} visual meshes over "
          f"{len(vis)} hand links")
    span = args.span / 1000.0
    axis = "length" if abs(args.span - PLATE["length"] * 1000) < 1 else "width"

    panels = []
    for name, target, col in (("pre-grasp", span + args.clearance / 1000.0,
                               [80, 170, 255, 110]),
                              ("grasp", span - args.squeeze / 1000.0,
                               [80, 230, 120, 140])):
        tr, best = solve(h, target, curl_ratio=args.curl_ratio)
        if best is None:
            print(f"  {name}: unreachable"); continue
        tc, ic, opp, o = best
        # The other three fingers are curled clear. Left extended they sit right
        # where a 72 mm part has to go -- the first render showed the plate
        # passing straight through them -- and on a real pinch they would either
        # block the approach or be pushed aside by the part.
        q = h.resolve({"right_thumb_1_joint": tr, "right_thumb_2_joint": tc,
                       "right_index_1_joint": ic,
                       "right_middle_1_joint": args.others,
                       "right_ring_1_joint": args.others,
                       "right_little_1_joint": args.others})
        scene = trimesh.Scene()
        for link, items in vis.items():
            try:
                T = h.fk(link, q, WRIST)
            except ValueError:
                continue
            for m, Tm in items:
                g = m.copy()
                g.apply_transform(T @ Tm)
                g.visual.face_colors = [205, 205, 212, 255]
                scene.add_geometry(g)
        Tt, Ti, _ = pad_frames(h, tr, tc, ic)
        p, R = h.tcp(tr, tc, ic)
        scene.add_geometry(plate_mesh(p, R, axis, col))
        scene.add_geometry(marker(Tt[:3, 3], 0.005, [255, 90, 90, 255]))    # thumb pad
        scene.add_geometry(marker(Ti[:3, 3], 0.005, [90, 140, 255, 255]))   # index pad
        scene.add_geometry(marker(p, 0.006, [255, 215, 0, 255]))            # TCP
        for k, c in enumerate(([255, 0, 0], [0, 200, 0], [0, 80, 255])):
            ax = trimesh.creation.cylinder(radius=0.0018, segment=np.array(
                [p, p + R[:, k] * 0.045]))
            ax.visual.face_colors = c + [255]
            scene.add_geometry(ax)
        print(f"  {name}: thumb {np.degrees(tc):.1f} deg, index {np.degrees(ic):.1f} deg, "
              f"opening {o*1000:.1f} mm, opposition {opp:+.3f}")
        for elev, azim, tag in ((25, 135, "three-quarter"), (0, 90, "down the pinch")):
            sc = scene.copy()
            sc.set_camera(angles=(np.radians(elev), 0, np.radians(azim)),
                          distance=0.33, center=p)
            try:
                png = sc.save_image(resolution=(args.res, args.res), visible=False)
            except Exception as e:
                print(f"    offscreen render unavailable: {e}")
                return
            import io
            import PIL.Image
            im = np.array(PIL.Image.open(io.BytesIO(png)).convert("RGB"))
            panels.append((f"{name} - {tag}", im))

    if not panels:
        return
    import cv2
    tiles = []
    for title, im in panels:
        t = im.copy()
        for c, th in (((0, 0, 0), 4), ((255, 255, 255), 1)):
            cv2.putText(t, title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, th,
                        cv2.LINE_AA)
        tiles.append(t)
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles) - 1, 2)]
    cv2.imwrite(args.out, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    print(f"\nwrote {args.out}")
    print("  red sphere = thumb pad, blue = index pad, gold = TCP")
    print("  axes at the TCP: red X, green Y, blue Z (Z closes thumb -> index)")


if __name__ == "__main__":
    main()
