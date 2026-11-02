#!/usr/bin/env python3
"""
Build the FoundationPose asset for the tibial base plate (MTUUX600, size 6).

    ~/miniforge3/envs/tv/bin/python perception/make_tibial_plate_assets.py
    ~/miniforge3/envs/tv/bin/python perception/make_tibial_plate_assets.py --from-step

Writes:
    perception/assets/tibial_plate_6.ply   metres, vertex colours (FoundationPose mesh)
    3d_model/tibial_plate_6.STL            millimetres, the tessellated STEP (cache)

The tracker that uses the PLY is third_party/FoundationPose/fp_realsense_tibial_plate.py
(it is its default --mesh).

Reading the STEP needs gmsh (`pip install gmsh`), and only the first time: the
tessellation is cached as the STL, and later runs start from that unless
--from-step is given. Nothing else here needs anything beyond trimesh.

What the STEP actually contains
-------------------------------
  - a surface model, not a solid: 334 separate open shells, one face each
  - every face TWICE (167 distinct faces, the copies tagged +167 apart), so
    meshed as-is it is a double-sided soup with 4 triangles on every edge.
    The copies are dropped by (area, centroid), the rest sewn into one closed
    shell, which comes out watertight: 17.3 cm^3, Euler number 2
  - millimetres, 72.0 x 50.0 x 39.2 mm

Object frame -- the CAD's own, kept on purpose
----------------------------------------------
  origin      the centre of the tray's top face (the rim top is z = 0)
  +Z (blue)   out of the tray, away from the stem
  +Y (green)  away from the notch (the cut-out is on the -Y edge; the stem is
              offset 7 mm towards +Y)
  +X (red)    across the plate, completing the frame. The part is mirror-
              symmetric about x = 0
Keeping the CAD frame instead of re-centring on the bounding box (what the
cube, liner and screw assets do) means a grasp point read off the CAD is a
grasp point in the published pose, with no offset to carry around. The
bounding-box centre would be 19.6 mm below the tray, inside the stem.

Measured off the CAD, and asserted below:
  rim top     z =  0.0 mm   the polished rim, 586 mm^2
  tray floor  z = -3.7 mm   the machined recess the insert sits in, 2443 mm^2
  underside   z = -6.5 mm   what rests on the fixture bars
  stem        down to z = -39.2 mm, x +-20 mm with its fins, y -4..+14 mm

Symmetry: none. No rotation maps the plate onto itself (the notch and the
stem see to that), and the mirror symmetry about x = 0 is a reflection, which
a pose cannot express. So no symmetry file is written and FoundationPose
gets symmetry_tfs=None.

Colour
------
One colour, RGB (137, 129, 125) #89817d: the median of the tray floor over
281 frames of data/recordings/d405_20261023_121306/colour.mp4, measured
inside the floor masks the tracker's own detector found, eroded 4 px off the
rim. The polished rim has no colour of its own to measure -- it mirrors the
white table and the black fixture, so it spans almost black to near white
(p10 20, p90 153) -- and the floor is what most of the visible plate is.
"""

import argparse
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent.parent
STEP = ROOT / "assets" / "Tibial_base_plate" / "MTUUX600-TIBIAL BASE PLATE 6.stp"
OUT = ROOT / "perception" / "assets"
NAME = "tibial_plate_6"
STL = ROOT / "3d_model" / f"{NAME}.STL"

RGB = (137, 129, 125)                  # tray floor, measured (see the docstring)
EXTENTS_MM = (72.0, 50.0, 39.2)        # x, y, z
Z_RIM, Z_FLOOR, Z_UNDER = 0.0, -3.7, -6.5


def step_to_mesh(path, size_max=2.0, per_2pi=16):
    """
    Tessellate the STEP with gmsh (OpenCASCADE). Returns a trimesh in mm.

    size_max   longest edge on flat areas, mm
    per_2pi    edges per full turn on curved areas; 16 keeps the rim's small
               fillets round without a six-figure triangle count
    """
    try:
        import gmsh
    except ImportError:
        raise SystemExit("reading the STEP needs gmsh:  ~/miniforge3/envs/tv/bin/python "
                         "-m pip install gmsh\n(or keep using the cached "
                         f"{STL.relative_to(ROOT)}, which does not)")
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.importShapes(str(path))
        gmsh.model.occ.synchronize()

        # Every face is in the file twice. Keep the first of each (area, centroid).
        seen, dup = set(), []
        for dim, tag in gmsh.model.getEntities(2):
            key = (round(gmsh.model.occ.getMass(dim, tag), 3),
                   *np.round(gmsh.model.occ.getCenterOfMass(dim, tag), 3))
            (dup.append((dim, tag)) if key in seen else seen.add(key))
        n_faces = len(gmsh.model.getEntities(2))
        gmsh.model.occ.remove(dup, recursive=True)
        gmsh.model.occ.synchronize()

        gmsh.model.occ.healShapes(tolerance=1e-3, sewFaces=True, makeSolids=True)
        gmsh.model.occ.synchronize()
        vols = gmsh.model.getEntities(3)
        assert len(vols) == 1, f"sewing gave {len(vols)} solids, expected 1"
        print(f"[step] {n_faces} faces, {len(dup)} duplicates dropped, sewn into one "
              f"solid of {gmsh.model.occ.getMass(*vols[0]) / 1000:.2f} cm^3")

        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", per_2pi)
        gmsh.option.setNumber("Mesh.MeshSizeMax", size_max)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.model.mesh.generate(2)

        tags, xyz, _ = gmsh.model.mesh.getNodes()
        lut = np.zeros(int(tags.max()) + 1, np.int64)
        lut[tags.astype(np.int64)] = np.arange(len(tags))
        tris = []
        for _, tag in gmsh.model.getEntities(2):
            for etype, _, nodes in zip(*gmsh.model.mesh.getElements(2, tag)):
                if etype == 2:                                  # 3-node triangle
                    tris.append(lut[np.asarray(nodes, np.int64)].reshape(-1, 3))
    finally:
        gmsh.finalize()

    m = trimesh.Trimesh(xyz.reshape(-1, 3), np.vstack(tris), process=True)
    m.merge_vertices()
    trimesh.repair.fix_normals(m)                               # outward
    return m


def check(m):
    """The facts the tracker relies on. Millimetres."""
    ext = m.extents
    assert np.allclose(ext, EXTENTS_MM, atol=0.3), f"extents {np.round(ext, 2)} mm"
    assert m.is_watertight and m.is_winding_consistent and m.volume > 0, \
        "mesh is not a closed, outward-facing solid"
    assert abs(m.bounds[1, 2] - Z_RIM) < 0.05, f"rim top at z={m.bounds[1, 2]:.2f}, want 0"
    assert np.allclose(m.bounds[:, :2].mean(0), 0, atol=0.05), "x/y not centred"

    n, c, a = m.face_normals, m.triangles_center, m.area_faces
    up = n[:, 2] > 0.99
    rim = float(a[up & (np.abs(c[:, 2] - Z_RIM) < 0.05)].sum())
    floor = float(a[up & (np.abs(c[:, 2] - Z_FLOOR) < 0.05)].sum())
    under = float(a[(n[:, 2] < -0.99) & (np.abs(c[:, 2] - Z_UNDER) < 0.05)].sum())
    assert rim > 400 and floor > 2000 and under > 2000, (
        f"rim {rim:.0f} / floor {floor:.0f} / underside {under:.0f} mm^2 -- the tray "
        f"faces are not where the tracker expects them")

    below = m.vertices[m.vertices[:, 2] < Z_UNDER - 1.0]
    assert len(below) and below[:, 2].min() < -30, "no stem below the tray"
    # The notch is on -Y: probe a line across the plate at x = 0. Near y = -25
    # it must be empty (the cut-out), near y = +25 solid.
    probe = lambda y: bool(m.contains([[0.0, y, Z_UNDER / 2]])[0])
    assert not probe(-23.0) and probe(23.0), "the notch is not on the -Y edge"
    # Mirror symmetry about x = 0, as a check that the import kept the shape.
    # Judged against a second, independent sample of the SAME surface: an
    # absolute nearest-neighbour threshold would only measure sampling density
    # (at 0.25 mm, 6% of a resample of the identical surface is already "off").
    from scipy.spatial import cKDTree
    P = trimesh.sample.sample_surface(m, 150000, seed=0)[0]
    Q = trimesh.sample.sample_surface(m, 150000, seed=1)[0]
    tree = cKDTree(P)
    off = lambda X: float((tree.query(X)[0] > 0.5).mean())
    resample, mirror_x, mirror_y = off(Q), off(Q * [-1, 1, 1]), off(Q * [1, -1, 1])
    assert mirror_x <= resample + 0.002 and mirror_y > 0.2, (
        f"expected mirror symmetry about x=0 only: x {mirror_x:.1%}, y {mirror_y:.1%}, "
        f"resample {resample:.1%}")
    return dict(rim=rim, floor=floor, under=under, stem_z=float(below[:, 2].min()),
                mirror_x=mirror_x, mirror_y=mirror_y)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from-step", action="store_true",
                   help=f"re-tessellate the STEP even if {STL.relative_to(ROOT)} exists")
    p.add_argument("--size-max", type=float, default=2.0, help="mm, longest flat edge")
    a = p.parse_args()

    if a.from_step or not STL.exists():
        m = step_to_mesh(STEP, a.size_max)
        STL.parent.mkdir(parents=True, exist_ok=True)
        m.export(STL)
        print(f"[step] tessellation cached in {STL.relative_to(ROOT)}")
    else:
        m = trimesh.load(STL, force="mesh")
        m.merge_vertices()
        print(f"[stl ] {STL.relative_to(ROOT)} (pass --from-step to re-read the STEP)")

    info = check(m)
    print(f"[mesh] {len(m.vertices)} verts, {len(m.faces)} faces, "
          f"{np.round(m.extents, 1)} mm, {m.volume / 1000:.2f} cm^3, watertight")
    print(f"[mesh] rim top {info['rim']:.0f} mm^2 at z 0, floor {info['floor']:.0f} mm^2 at "
          f"z {Z_FLOOR}, underside {info['under']:.0f} mm^2 at z {Z_UNDER}, stem to "
          f"z {info['stem_z']:.1f}; notch on -Y; mirror-symmetric about x=0 "
          f"({info['mirror_x'] * 100:.2f}% off at 0.5 mm, vs {info['mirror_y'] * 100:.0f}% "
          f"about y=0)")

    m.apply_scale(0.001)                                    # mm -> m
    m.visual = trimesh.visual.ColorVisuals(
        m, vertex_colors=np.tile(np.array([*RGB, 255], np.uint8), (len(m.vertices), 1)))
    OUT.mkdir(parents=True, exist_ok=True)
    ply = OUT / f"{NAME}.ply"
    m.export(ply)
    print(f"[out ] {ply.relative_to(ROOT)}  metres, #{RGB[0]:02x}{RGB[1]:02x}{RGB[2]:02x}, "
          f"no symmetry file (the plate has no rotational symmetry)")


if __name__ == "__main__":
    main()
