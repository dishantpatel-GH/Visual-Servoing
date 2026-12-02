#!/usr/bin/env python3
"""
Build the FoundationPose assets for the white cardboard box.

    ~/miniforge3/envs/tv/bin/python perception/make_box_assets.py
    ~/miniforge3/envs/tv/bin/python perception/make_box_assets.py --dims 0.39 0.245 0.21
    # the flat box (fp_realsense_flat_box.py):
    ~/miniforge3/envs/tv/bin/python perception/make_box_assets.py --dims 0.285 0.264 0.095 \
        --bulge 0.002 --rgb 136 130 127 --name flat_box_285x264x95

Writes:
    perception/assets/box_385x245x210.ply                metres, vertex colours
    perception/assets/box_385x245x210_symmetry_tfs.npy   the 4 rotations of a box (D2)

The tracker that uses them is third_party/FoundationPose/fp_realsense_box.py.

Dimensions -- measured, and NOT the 29 x 24.5 x 21 cm first given
-----------------------------------------------------------------
Measured on the head-camera recordings data/captures/box_20261027/ (depth in
millimetres, aligned to colour, focal length 617 px -- see the tracker):
the top face's edges, fitted in the table plane, span

    long side   37.3-39.0 cm  (median 37.9 from the face's flat part, 38.0-38.8
                              edge to edge)                          -> 38.5
    short side  23-25.7 cm                                           -> 24.5
    height      21.3-21.8 cm to the top face's edges when lying flat;
                25.4 cm standing on a long side (the 24.5 side)      -> 21

24.5 and 21 match what was given; the long side is ~10 cm longer than 29,
in every one of 36 frames, and not explicable by the focal length (that would
stretch both sides of the top face alike). Most likely 39 was meant.

Object frame
------------
  origin    the box's centre
  +X        along the long side (38.5 cm)
  +Y        along the short side (24.5 cm)
  +Z        along the height (21 cm) -- out of the taped flap faces

The flap faces bulge: with the box lying flat, its top face rises 4-6 mm
(median 4.8) from the edges to the centre; standing on a long side, the top
face (a side) is flat to ~1 mm. So the +-Z faces get a pillow of --bulge,
B (1 - x^2)(1 - y^2) over the face, zero at the edges, so the mesh stays a
closed box with exact edges. Both Z faces bulge alike, so the 4 rotations of
a box are still symmetries.

Colour: RGB (132, 132, 135), the median of the box's pixels over 72 frames
(segmented by depth, eroded off the edges). The table measured (136, 137, 135)
-- the same -- which is why the tracker finds the box by depth, not colour.
"""

import argparse
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "perception" / "assets"
RGB = (132, 132, 135)


def pillow_box(dims, bulge, cell=0.01):
    """Closed box mesh, faces gridded at `cell`, the +-Z faces bulged by `bulge`."""
    L = np.asarray(dims, float)
    n = np.maximum(np.ceil(L / cell).astype(int), 2)
    faces_v, faces_f, off = [], [], 0
    for ax in range(3):
        a, b = [i for i in range(3) if i != ax]
        s = np.linspace(-1.0, 1.0, n[a] + 1)
        t = np.linspace(-1.0, 1.0, n[b] + 1)
        S, Tt = np.meshgrid(s, t, indexing="ij")
        for sign in (1.0, -1.0):
            V = np.zeros(S.shape + (3,))
            V[..., a] = S * L[a] / 2
            V[..., b] = Tt * L[b] / 2
            V[..., ax] = sign * (L[ax] / 2 + (bulge * (1 - S ** 2) * (1 - Tt ** 2) if ax == 2 else 0.0))
            idx = np.arange(S.size).reshape(S.shape) + off
            q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
            tri = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
            faces_v.append(V.reshape(-1, 3))
            faces_f.append(tri)
            off += S.size
    m = trimesh.Trimesh(np.vstack(faces_v), np.vstack(faces_f), process=True)
    m.merge_vertices()
    trimesh.repair.fix_normals(m)
    return m


def d2_symmetries():
    """Identity and the half turns about each axis: the box's rotations."""
    out = []
    for d in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        T = np.eye(4)
        T[:3, :3] = np.diag(d)
        out.append(T)
    return np.stack(out)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dims", type=float, nargs=3, default=[0.385, 0.245, 0.21],
                   metavar=("X", "Y", "Z"), help="metres, long side first")
    p.add_argument("--bulge", type=float, default=0.005,
                   help="metres the +-Z (flap) faces rise at their centre")
    p.add_argument("--name", default=None, help="asset name (default box_<mm>x<mm>x<mm>)")
    p.add_argument("--rgb", type=int, nargs=3, default=list(RGB),
                   help="the box's colour (default: the 38.5 cm box's, measured)")
    a = p.parse_args()
    rgb = tuple(a.rgb)

    dims = np.asarray(a.dims, float)
    assert dims[0] >= dims[1] >= dims[2], "give the dimensions long side first"
    name = a.name or "box_{}x{}x{}".format(*np.round(dims * 1000).astype(int))
    m = pillow_box(dims, a.bulge)
    assert m.is_watertight and m.is_winding_consistent and m.volume > 0
    ext = m.extents
    # the pillow's peak falls between grid points when a side has an odd cell count
    assert np.allclose(ext, dims + [0, 0, 2 * a.bulge], atol=2e-4), ext

    from scipy.spatial import cKDTree
    syms = d2_symmetries()
    tree = cKDTree(m.vertices)
    for S in syms:                                   # each really maps the box onto itself
        d = tree.query(m.vertices @ S[:3, :3].T)[0].max()
        assert d < 1e-9, f"symmetry {np.diag(S[:3, :3])} moves the mesh by {d}"

    m.visual = trimesh.visual.ColorVisuals(
        m, vertex_colors=np.tile(np.array([*rgb, 255], np.uint8), (len(m.vertices), 1)))
    OUT.mkdir(parents=True, exist_ok=True)
    ply = OUT / f"{name}.ply"
    m.export(ply)
    np.save(OUT / f"{name}_symmetry_tfs.npy", syms)
    print(f"{ply.relative_to(ROOT)}: {np.round(dims * 100, 2)} cm, flap faces bulge "
          f"{a.bulge * 1000:.1f} mm, {len(m.vertices)} verts, watertight, "
          f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}")
    print(f"{(OUT / f'{name}_symmetry_tfs.npy').relative_to(ROOT)}: {len(syms)} rotations (D2)")


if __name__ == "__main__":
    main()
