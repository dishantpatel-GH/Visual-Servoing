#!/usr/bin/env python3
"""
Build the FoundationPose asset for the tibial base plate's fixture: the black
3D-printed block the plate's stem drops into.

    ~/miniforge3/envs/tv/bin/python perception/make_tibial_fixture_assets.py
    ~/miniforge3/envs/tv/bin/python perception/make_tibial_fixture_assets.py --from-step

Writes:
    perception/assets/tibial_fixture.ply          metres, vertex colours (FoundationPose mesh)
    perception/assets/tibial_fixture_pocket.npz   the pocket as a stack of sections, for
                                                  the tracker's which-way-round check

The tracker that uses them is third_party/FoundationPose/fp_realsense_tibial_fixture.py.

Source
------
assets/Tibial_base_plate/fixture/"AP203 MTUUX600-TIBIAL BASE PLATE 6 (1).STEP",
one clean solid. g1_tibial_scene/make_assets.py already tessellates it (gmsh)
into g1_tibial_scene/meshes/fixture.stl, metres, checked there; this starts from
that STL. --from-step re-reads the STEP instead, which needs gmsh (not in the tv
env: python -m venv --system-site-packages <dir>; <dir>/bin/pip install gmsh).

Object frame -- the CAD's own, which is the PLATE's
---------------------------------------------------
The fixture was modelled around the plate and exported in the plate's CAD
frame, so the pose published for the fixture is also where the plate sits when
seated in it (stem clear of the pocket by 0.42 mm, g1_tibial_scene/make_assets.py):
    origin   the seated plate's tray top, 22 mm above the fixture's top face
    +Z       up, out of the pocket
    +Y       from the fins towards the round end of the pocket (away from the
             plate's notch)
    +X       completes the frame; the fixture is mirror-symmetric about x = 0
The block is 88.75 x 68.29 x 20 mm, x by y by z, from z = -42 to -22 mm,
centred on x = y = 0. Its top is flat (the diagonal lines seen on the real one
are the print's surface pattern, not geometry).

The pocket, and why it matters
------------------------------
The pocket (the stem's round body plus two fins) is 25.8 x 16 mm at the top and
17.7 mm deep at its deepest (17.3 mm to the last section the stack keeps), and
it is NOT centred: it runs from y = -2.2 to +13.8 mm. Turned
180 deg about Z the block fits its own outline exactly; only the pocket tells
the two apart -- and it must, because the plate's fins only go in one way. The
turned pocket would lie over y = -13.8 to +2.2 mm, almost all of it flat top in
the right pose. The tracker compares the measured depth against both
(pocket_verdict), using the sections stored here.

Colour: RGB (49, 49, 46), the median over the SAM2-labelled fixture in
data/recordings/d405_20261118_145636 (wrist D405, the green mat; quartiles
(14, 20, 14) in the robot's shadow to (88, 84, 81) lit).
"""

import argparse
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent.parent
STL = ROOT / "g1_tibial_scene" / "meshes" / "fixture.stl"          # metres, plate CAD frame
OUT = ROOT / "perception" / "assets"
NAME = "tibial_fixture"

RGB = (49, 49, 46)                       # measured, see the docstring
EXTENTS_MM = (88.75, 68.29, 20.0)        # x, y, z (g1_tibial_scene/make_assets.py)
Z_RANGE_MM = (-42.0, -22.0)

# Pocket sections: every POCKET_STEP below the top, on a POCKET_PX grid over
# +-POCKET_HALF in x and y. 0.5 mm and 0.25 mm are well under the D405's depth
# noise at working range; the stack is ~1 MB before compression.
POCKET_STEP_MM, POCKET_PX_MM, POCKET_HALF_MM = 0.5, 0.25, 20.0


def load_mesh(from_step):
    if from_step:
        import sys
        sys.path.insert(0, str(ROOT / "g1_tibial_scene"))
        from make_assets import FIXTURE_STEP, fixture_from_step    # needs gmsh
        m = fixture_from_step(FIXTURE_STEP)
        m.apply_scale(0.001)
        return m
    m = trimesh.load(STL, force="mesh")
    m.merge_vertices()
    return m


def check(m):
    """A closed solid with the CAD's extents, in metres, in the plate frame."""
    assert m.is_watertight and m.volume > 0, "fixture mesh is not a closed solid"
    ext = m.extents * 1000
    assert np.allclose(ext, EXTENTS_MM, atol=0.1), f"extents {ext} mm"
    assert np.allclose(m.bounds[:, 2] * 1000, Z_RANGE_MM, atol=0.05), m.bounds[:, 2]
    assert np.allclose(m.bounds[:, :2].mean(0), 0, atol=1e-4), "block not centred on x = y = 0"


def plate_runner():
    """The plate tracker's module: its stem frame and cylinder fit are reused here."""
    import sys
    sys.path.insert(0, str(ROOT / "third_party" / "FoundationPose"))
    import fp_realsense_tibial_plate
    return fp_realsense_tibial_plate


def hole_frame(m):
    """
    The hole's frame in the CAD frame, 4x4: origin where the hole's axis meets
    the top face, +Z along that axis out of the hole, +X the CAD's (across the
    fins), +Y = Z x X (towards the round end). The axis is a cylinder fitted to
    the vertices on the round back of the pocket, 1-14 mm below the top (clear
    of the rim's chamfer and the narrowing floor) -- the same fit as the plate
    runner's stem (fit_cylinder). Returns (T, radius, worst residual).
    """
    z_top = float(m.bounds[1, 2])
    V = np.asarray(m.vertices, float)
    P = V[(V[:, 2] < z_top - 0.001) & (V[:, 2] > z_top - 0.014)
          & (V[:, 1] > 0.0065) & (V[:, 1] < 0.016) & (np.abs(V[:, 0]) < 0.010)]
    p0, axis, r, worst = plate_runner().fit_cylinder(P, 0.008)
    origin = p0 + axis * (z_top - p0[2]) / axis[2]
    x = np.array([1.0, 0.0, 0.0]) - axis[0] * axis
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(axis, x), axis])
    T[:3, 3] = origin
    return T, r, worst


def pocket_stack(m):
    """
    The pocket's cross-section every POCKET_STEP_MM from just under the top face
    to its floor, rasterised: inside[k, iy, ix] is True where (x, y) at height
    z[k] is in the hole. Only loops away from the block's outer walls count.
    """
    import cv2
    z_top = float(m.bounds[1, 2])
    n = int(round(2 * POCKET_HALF_MM / POCKET_PX_MM))
    origin = -POCKET_HALF_MM / 1000
    step = POCKET_PX_MM / 1000
    zs, grids = [], []
    z = z_top - 0.0003
    while True:
        sec = m.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
        loops = [] if sec is None else [np.asarray(L)[:, :2] for L in sec.discrete]
        loops = [L for L in loops if np.abs(L).max() < POCKET_HALF_MM / 1000 - 1e-4]
        if not loops:
            break
        g = np.zeros((n, n), np.uint8)
        for L in loops:
            px = np.round((L - origin) / step).astype(np.int32)
            cv2.fillPoly(g, [px], 1)
        zs.append(z)
        grids.append(g.astype(bool))
        z -= POCKET_STEP_MM / 1000
    return np.array(zs), np.stack(grids), origin, step


def check_pocket(m, zs, inside, origin, step, n_rays=4000, seed=0):
    """
    The stack predicts depth like the mesh does: rays from above at up to 45 deg
    into the pocket region, marched down the stack (the tracker's
    fixture_depth), against trimesh's ray cast on the mesh itself. Returns the
    fraction within 1 mm of all rays and of those that enter the hole.
    """
    rng = np.random.default_rng(seed)
    z_top = float(m.bounds[1, 2])
    tgt = np.column_stack([rng.uniform(-0.016, 0.016, n_rays), rng.uniform(-0.008, 0.018, n_rays),
                           np.full(n_rays, z_top)])
    tilt, az = np.deg2rad(rng.uniform(0, 45, n_rays)), rng.uniform(0, 2 * np.pi, n_rays)
    d = np.column_stack([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), -np.cos(tilt)])
    o = tgt - 0.3 * d
    loc, idx, _ = m.ray.intersects_location(o, d, multiple_hits=False)
    ref = np.full(n_rays, np.nan)
    ref[idx] = np.einsum("ij,ij->i", loc - o[idx], d[idx])
    # the stack, marched by the tracker's own code
    import sys
    sys.path.insert(0, str(ROOT / "third_party" / "FoundationPose"))
    from fp_realsense_tibial_fixture import march_pocket
    s_top = (z_top - o[:, 2]) / d[:, 2]
    s = march_pocket(o, d, z_top, zs, inside, origin, step)
    ok = np.isfinite(ref)
    err = np.abs(s[ok] - ref[ok]) * 1000
    in_hole = ok & (ref - s_top > 0.001)
    # Rays grazing the rim (it has a 0.34 mm chamfer) are a depth step either way:
    # a fraction of a millimetre sideways is 20 mm of depth. Those are the misses.
    return float((err <= 1.0).mean()), float((np.abs(s - ref)[in_hole] * 1000 <= 1.0).mean()), \
        int(in_hole.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-step", action="store_true",
                    help="tessellate the STEP (needs gmsh) instead of reading " + str(STL.relative_to(ROOT)))
    ap.add_argument("--rgb", type=int, nargs=3, default=list(RGB), help="vertex colour")
    a = ap.parse_args()

    m = load_mesh(a.from_step)
    check(m)
    zs, inside, origin, step = pocket_stack(m)
    top = inside[0]
    ys, xs = np.nonzero(top)
    x_mm = (origin + xs * step) * 1000
    y_mm = (origin + ys * step) * 1000
    depth_mm = (m.bounds[1, 2] - zs[-1]) * 1000
    assert 15.0 < depth_mm < 19.0, f"pocket {depth_mm:.1f} mm deep"
    assert abs(x_mm.mean()) < 0.3, "pocket not on x = 0"
    f_all, f_hole, n_hole = check_pocket(m, zs, inside, origin, step)
    assert f_all > 0.97 and f_hole > 0.95, (f_all, f_hole)
    T_hole, r_hole, fit = hole_frame(m)
    tilt = np.degrees(np.arccos(T_hole[2, 2]))
    assert fit < 0.01e-3 and 7.5e-3 < r_hole < 8.5e-3, (fit, r_hole)
    # The plate's stem must share the axis: that is what makes this the insertion
    # axis. The plate runner's stem tip frame, seated (both CAD frames are the
    # plate's), must lie on it with the same axes.
    stem = None
    plate_ply = OUT / "tibial_plate_6.ply"
    if plate_ply.exists():
        T_stem, info = plate_runner().stem_tip_frame(trimesh.load(plate_ply, force="mesh"))
        D = np.linalg.inv(T_hole) @ T_stem
        d_ang = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
        d_pos = np.hypot(D[0, 3], D[1, 3])
        assert d_ang < 0.05 and d_pos < 0.05e-3, (d_ang, d_pos)
        stem = (info["radius"], d_ang, d_pos, -D[2, 3])

    m.visual = trimesh.visual.ColorVisuals(
        m, vertex_colors=np.tile(np.array([*a.rgb, 255], np.uint8), (len(m.vertices), 1)))
    OUT.mkdir(parents=True, exist_ok=True)
    ply = OUT / f"{NAME}.ply"
    m.export(ply)
    npz = OUT / f"{NAME}_pocket.npz"
    np.savez_compressed(npz, z=zs, inside=inside, origin=origin, step=step,
                        z_top=float(m.bounds[1, 2]), T_hole=T_hole, hole_radius=r_hole)
    print(f"{ply.relative_to(ROOT)}: {np.round(m.extents * 1000, 2)} mm, {len(m.faces)} faces, "
          f"watertight, z {np.round(m.bounds[:, 2] * 1000, 1)} mm, #{a.rgb[0]:02x}{a.rgb[1]:02x}{a.rgb[2]:02x}")
    print(f"{npz.relative_to(ROOT)}: {len(zs)} sections, {depth_mm:.1f} mm deep; at the top "
          f"x {x_mm.min():.1f}..{x_mm.max():.1f}, y {y_mm.min():.1f}..{y_mm.max():.1f} mm, "
          f"{top.sum() * (step * 1000) ** 2:.0f} mm^2")
    print(f"  depth from the stack vs ray-cast mesh, rays at up to 45 deg: within 1 mm for "
          f"{f_all:.1%} of all, {f_hole:.1%} of the {n_hole} that go into the hole "
          f"(the rest graze the rim)")
    o = T_hole[:3, 3] * 1000
    print(f"  hole frame: origin ({o[0]:.3f}, {o[1]:.3f}, {o[2]:.3f}) mm on the top face, axis "
          f"leaning {tilt:.3f} deg from the block's Z, its top towards "
          f"{'+' if T_hole[1, 2] > 0 else '-'}Y; r {r_hole * 1000:.3f} mm (cylinder fit to "
          f"{fit * 1e6:.1f} um)")
    if stem:
        print(f"  the plate's stem (r {stem[0] * 1000:.3f} mm) shares the axis: {stem[1]:.3f} deg, "
              f"{stem[2] * 1000:.3f} mm apart; seated, its tip is {stem[3] * 1000:.2f} mm down the "
              f"hole's axis")
    else:
        print(f"  ({plate_ply.relative_to(ROOT)} not found: the stem's axis was not checked)")


if __name__ == "__main__":
    main()
