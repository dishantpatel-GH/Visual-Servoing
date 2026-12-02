#!/usr/bin/env python3
"""
Turn the tibial base plate and its fixture into MuJoCo meshes: one visual mesh
and a set of convex collision hulls per part, in metres, in the plate's CAD frame.

    python g1_tibial_scene/make_assets.py          (the overlay venv below)

Writes g1_tibial_scene/meshes/:
    tibial_plate_6.stl         visual, the watertight tessellation
    tibial_plate_6_hull*.stl   CoACD convex parts, for collision
    fixture.stl                visual
    fixture_hull*.stl          CoACD convex parts, for collision

Run it once. build_scene.py reads only these files, so it needs nothing beyond
the tv env. This script also needs gmsh, to read the fixture STEP, and coacd.
Neither is in tv. Install them in an overlay venv so tv stays as it is:
    ~/miniforge3/envs/tv/bin/python -m venv --system-site-packages ~/venvs/tv_cad
    ~/venvs/tv_cad/bin/pip install gmsh coacd
    ~/venvs/tv_cad/bin/python g1_tibial_scene/make_assets.py

Sources
-------
  plate    3d_model/tibial_plate_6.STL. This is the tessellation that
           perception/make_tibial_plate_assets.py already sews out of
           "MTUUX600-TIBIAL BASE PLATE 6.stp", which is a surface model with
           every face in it twice. It is reused here, and checked with that
           script's own check(), so the scene and the FoundationPose mesh are
           the same surface.
  fixture  "fixture/AP203 MTUUX600-TIBIAL BASE PLATE 6 (1).STEP". This is one
           clean solid (41 faces), so gmsh meshes it directly.

The two files share a frame, so no alignment is needed
------------------------------------------------------
The fixture was modelled around the plate and exported in the PLATE'S CAD frame.
That frame has its origin at the tray's rim top, +Z out of the tray and +Y away
from the notch. In that frame the fixture is an 88.7 x 68.3 x 20 mm block from
z = -42 to -22 mm. A pocket shaped like the stem and its fins is cut into its
top, down to z = -39.7 mm. Placing both parts at the same pose seats the plate
in the fixture. At that pose the stem clears the pocket by 0.42 mm or more
everywhere (asserted below), and the tray's underside (z = -6.5) is 15.5 mm
above the fixture top. Nothing touches until gravity drops the plate onto the
pocket walls.

Why convex hulls
----------------
MuJoCo collides each mesh as its convex hull. As one hull, the fixture would be
a solid block with the pocket filled in, and the plate would be a box that
cannot enter it. CoACD splits each part into convex pieces whose union follows
the real surface. With THRESHOLD, the fixture's pieces reach at most 0.3 mm
past the pocket's 0.42 mm design clearance, so in sim the plate settles into
the pocket only a fraction of a millimetre higher than the CAD seat.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "perception"))
from make_tibial_plate_assets import STL as PLATE_STL, check as check_plate  # noqa: E402

FIXTURE_STEP = ROOT / "assets" / "Tibial_base_plate" / "fixture" / \
    "AP203 MTUUX600-TIBIAL BASE PLATE 6 (1).STEP"
OUT = HERE / "meshes"
PLATE_NAME, FIXTURE_NAME = "tibial_plate_6", "fixture"

# CoACD concavity, as a fraction of the part's size. The fixture is the part
# that decides whether the plate seats: at 0.02 its hulls reached 0.34-0.57 mm
# into the seated plate (it varies run to run), at 0.015 0.28 mm with 69 hulls,
# at 0.01 nothing but with 458 hulls.
THRESHOLD = {"tibial_plate_6": 0.02, "fixture": 0.015}
MAX_OVERFILL_MM = 0.5     # how far the fixture hulls may reach into the seated plate
FIXTURE_EXTENTS_MM = (88.75, 68.29, 20.0)
FIXTURE_Z_MM = (-42.0, -22.0)
MIN_STEM_CLEARANCE_MM = 0.4


def fixture_from_step(path, size_max=3.0, per_2pi=24):
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.importShapes(str(path))
        gmsh.model.occ.synchronize()
        vols = gmsh.model.getEntities(3)
        assert len(vols) == 1, f"expected one solid in the fixture STEP, got {len(vols)}"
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
    trimesh.repair.fix_normals(m)
    return m


def check_fixture(fix, plate):
    """The fixture is a closed solid in the plate frame, and the seated stem clears its pocket. mm."""
    assert fix.is_watertight and fix.volume > 0, "fixture mesh is not a closed solid"
    assert np.allclose(fix.extents, FIXTURE_EXTENTS_MM, atol=0.1), f"extents {fix.extents}"
    assert np.allclose(fix.bounds[:, 2], FIXTURE_Z_MM, atol=0.05), f"z range {fix.bounds[:, 2]}"
    P = trimesh.sample.sample_surface(plate, 60000, seed=0)[0]
    P = P[P[:, 2] < FIXTURE_Z_MM[1] + 1.0]                      # the stem, down in the pocket
    inside = trimesh.proximity.signed_distance(fix, P)          # > 0 inside the fixture
    gap = float(-inside.max())
    assert gap > MIN_STEM_CLEARANCE_MM, f"stem clears the pocket by only {gap:.3f} mm"
    return gap


def decompose(m, threshold):
    import coacd
    coacd.set_log_level("error")
    # preprocess_mode="off": both meshes are already closed manifolds, and the
    # default voxel remesh would round off the pocket and the fins.
    parts = coacd.run_coacd(coacd.Mesh(m.vertices, m.faces), threshold=threshold,
                            preprocess_mode="off", seed=0)
    return [trimesh.Trimesh(v, f).convex_hull for v, f in parts]


def hull_depth(points, hulls):
    """How deep each point lies inside the union of the hulls (0 if outside all of them)."""
    depth = np.zeros(len(points))
    for h in hulls:
        s = points @ h.face_normals.T - np.einsum("ij,ij->i", h.face_normals, h.triangles_center)
        depth = np.maximum(depth, -s.max(1))
    return depth


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()

    plate = trimesh.load(PLATE_STL, force="mesh")
    plate.merge_vertices()
    check_plate(plate)
    fixture = fixture_from_step(FIXTURE_STEP)
    gap = check_fixture(fixture, plate)
    print(f"[plate  ] {PLATE_STL.relative_to(ROOT)}: {len(plate.faces)} faces, "
          f"{np.round(plate.extents, 1)} mm, {plate.volume / 1000:.2f} cm^3")
    print(f"[fixture] {len(fixture.faces)} faces, {np.round(fixture.extents, 2)} mm, "
          f"{fixture.volume / 1000:.2f} cm^3; seated stem clears the pocket by >= {gap:.2f} mm")

    hulls = {name: decompose(m, THRESHOLD[name])
             for name, m in ((PLATE_NAME, plate), (FIXTURE_NAME, fixture))}
    for name, m in ((PLATE_NAME, plate), (FIXTURE_NAME, fixture)):
        vol = sum(h.volume for h in hulls[name])
        print(f"[coacd  ] {name}: {len(hulls[name])} hulls, union of hull volumes "
              f"+{100 * (vol / m.volume - 1):.1f}% over the part")
    P = trimesh.sample.sample_surface(plate, 60000, seed=0)[0]
    over = hull_depth(P, hulls[FIXTURE_NAME])
    print(f"[coacd  ] fixture hulls reach into the plate at its CAD seat by up to "
          f"{over.max():.2f} mm, so in sim it settles about that much high")
    assert over.max() < MAX_OVERFILL_MM, "the fixture hulls overfill the pocket; lower THRESHOLD"

    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.stl"):
        old.unlink()
    for name, m in ((PLATE_NAME, plate), (FIXTURE_NAME, fixture)):
        m.copy().apply_scale(0.001).export(OUT / f"{name}.stl")
        for k, h in enumerate(hulls[name]):
            h.copy().apply_scale(0.001).export(OUT / f"{name}_hull{k:03d}.stl")
    print(f"[out    ] {OUT.relative_to(ROOT)}/: 2 visual meshes, "
          f"{sum(len(h) for h in hulls.values())} hulls, metres, plate CAD frame")


if __name__ == "__main__":
    main()
