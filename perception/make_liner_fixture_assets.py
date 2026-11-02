#!/usr/bin/env python3
"""
Build the FoundationPose assets for the modular liner and its fixture.

    ~/miniforge3/envs/tv/bin/python perception/make_liner_fixture_assets.py

Both parts come from one CAD export whose two STLs differ only by a "(1)", so
they are told apart by geometry rather than by filename:

    liner     47.8 x 47.8 x 29.0 mm   2 shells   an acetabular liner: a 48 mm cup
                                                 whose second shell is a NEGATIVE
                                                 volume, the 32 mm bore ("48_32")
    fixture   63.4 x 63.2 x 31.6 mm   1 shell    genus 1 -- the hole is the
                                                 central thread in the socket

Measured, not assumed: both have C6 rotational symmetry about +z (identical at
60/120/180/240/300 deg, 0.8-1.3% of the surface mismatched at 30 and 20 deg, so
it is 6-fold and not 12-, 18- or continuous). Declaring that collapses
FoundationPose's registration grid the way the cube's 24 did.

Colours are the medians of the photographs in assets/liner-fixture/image/,
segmented from the dark mat: the liner is desaturated (S~11, V~188) and the
fixture strongly saturated orange (H~7, S~170).
"""

import numpy as np
import trimesh
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "assets" / "liner-fixture"
OUT = ROOT / "perception" / "assets"

PARTS = {
    "liner":   dict(stl="Modular Liner Size_48_32_MF - RB (0.8) first side "
                        "ROBOTIC TRIAL - SOLID (1).STL",
                    rgb=(0xbc, 0xba, 0xb4), od_mm=47.8, bodies=2, up="dome"),
    "fixture": dict(stl="Modular Liner Size_48_32_MF - RB (0.8) first side "
                        "ROBOTIC TRIAL - SOLID.STL",
                    rgb=(0xd3, 0x67, 0x46), od_mm=63.4, bodies=1, up="cavity"),
}
SYM_ORDER = 6      # C6 about +z, measured below and asserted


def axis_is_up(mesh, want):
    """
    True when the mesh's +z already points the way we publish it.

    'dome'    the liner's rounded outer end. It is the end whose cross-section
              tapers, so compare the solid area just inside each face.
    'cavity'  the fixture's open socket, the face the liner drops into. Probe
              down a line a quarter of the way out from the axis: the solid
              material sits on the CLOSED side, so the cavity faces the other.
    """
    h = mesh.extents[2] / 2
    if want == "dome":
        def area(z):
            sec = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
            return sum(p.area for p in sec.to_2D()[0].polygons_full) if sec else 0.0
        return area(h - 0.6) < area(-h + 0.6)          # tapered end is already +z
    r = 0.25 * float(max(mesh.extents[:2]))
    zs = np.linspace(-h + 0.2, h - 0.2, 41)
    solid = zs[mesh.contains(np.column_stack(
        [np.full_like(zs, r), np.zeros_like(zs), zs]))]
    return solid.mean() < 0 if len(solid) else True    # material low -> cavity up


def symmetry_order(mesh, tol_mm=0.5, bad_frac=0.002, n=150000):
    """Largest k such that every 360/k rotation about +z maps the surface onto itself."""
    P = trimesh.sample.sample_surface(mesh, n)[0]
    tree = cKDTree(P)

    def mismatch(deg):
        Q = P @ R.from_rotvec([0, 0, np.deg2rad(deg)]).as_matrix().T
        return float((tree.query(Q)[0] > tol_mm).mean())

    best = 1
    for k in (2, 3, 4, 6, 8, 12, 18, 24):
        if all(mismatch(360.0 * j / k) <= bad_frac for j in range(1, k)):
            best = k
    return best, {d: mismatch(d) for d in (60, 30, 20)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, spec in PARTS.items():
        m = trimesh.load(SRC / spec["stl"], force="mesh")
        m.apply_translation(-m.bounds.mean(axis=0))      # origin at the bbox centre
        bodies = len(m.split(only_watertight=False))
        od = float(max(m.extents[:2]))
        assert abs(od - spec["od_mm"]) < 1.0 and bodies == spec["bodies"], (
            f"{name}: this mesh is {od:.1f} mm across in {bodies} shell(s), expected "
            f"{spec['od_mm']:.1f} mm in {spec['bodies']} -- the two STLs differ only "
            f"by a '(1)', so check they have not been swapped")

        # Publish +z out of the dome (liner) / out of the socket (fixture), so the
        # sign of the axis says which way up the part is lying. The roll about it
        # is taken from the camera at runtime, not from the mesh.
        flipped = not axis_is_up(m, spec["up"])
        if flipped:
            m.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
        assert axis_is_up(m, spec["up"]), f"{name}: could not orient +z out of the {spec['up']}"

        k, mm = symmetry_order(m)
        assert k == SYM_ORDER, f"{name}: measured C{k}, expected C{SYM_ORDER} ({mm})"

        extents_mm = m.extents.copy()
        m.apply_scale(0.001)                             # STL is mm, assets are metres
        m.visual = trimesh.visual.ColorVisuals(
            m, vertex_colors=np.tile(np.array([*spec["rgb"], 255], np.uint8),
                                     (len(m.vertices), 1)))
        ply = OUT / f"{name}.ply"
        m.export(ply)

        tfs = np.stack([np.eye(4) for _ in range(SYM_ORDER)])
        for i in range(SYM_ORDER):
            tfs[i, :3, :3] = R.from_rotvec([0, 0, 2 * np.pi * i / SYM_ORDER]).as_matrix()
        np.save(OUT / f"{name}_symmetry_tfs.npy", tfs)

        print(f"{name:8s} {ply.name:24s} {len(m.vertices):5d} verts  "
              f"{np.round(extents_mm, 1)} mm  {bodies} shell(s)  C{k}  "
              f"+z={spec['up']}{' (flipped)' if flipped else ''}  "
              f"#{spec['rgb'][0]:02x}{spec['rgb'][1]:02x}{spec['rgb'][2]:02x}")
        print(f"         mismatch at 60/30/20 deg: "
              f"{mm[60]*100:.2f}% / {mm[30]*100:.2f}% / {mm[20]*100:.2f}%"
              f"   -> {SYM_ORDER} symmetry transforms written")


if __name__ == "__main__":
    main()
