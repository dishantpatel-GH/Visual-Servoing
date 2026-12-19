#!/usr/bin/env python3
"""
The HV1V2 as cuRobo needs to see it: the combined URDF (Dex1 hands, the camera
mount, the D405 and its optical frame as the tool frame) plus the collision
spheres cuRobo plans against.

    ~/miniforge3/envs/curobo/bin/python hv1v2/curobo_robot.py --build
    ~/miniforge3/envs/curobo/bin/python hv1v2/curobo_robot.py --show   # look at it
    ~/miniforge3/envs/curobo/bin/python hv1v2/curobo_robot.py          # the numbers

RUN IN THE curobo ENV. Writes hv1v2/sim/curobo/ (generated, absolute paths).

This is teleop/curobo_robot.py's job done for the other robot, and it is
shorter because hv1v2/urdf/HV1V2_with_dex1_1.urdf already carries the mount,
the camera body and right_hand_cam_optical -- nothing has to be added, only
prepared for the sphere fitter:

  forearm, wrist  collision := the CONVEX HULL of the link's mesh, sphere-fitted
                by cuRobo. The SolidWorks meshes are whole assemblies with
                their insides in, not closed solids, and the fitter fills
                material: on the G1 a hollow wrist housing came back 1.8%
                covered. The hull is the honest envelope of a compact link,
                and it is also what MuJoCo collides these links by.
  torso, right shoulder  the hull again, fitted by cuRobo in a SECOND pass at a
                quarter of the density (REFINE_DENSITY). These are the links
                the right arm works beside, so they have to be tight: at 0.5
                the fitter gives the torso 23 spheres, 97% covered, 4 mm proud
                on average, where the cover below stood 61 mm proud and put
                the upper arm inside the torso at rest.
  the rest of the body  COVERED, not fitted: the hull's volume and surface are
                sampled, clustered into a set number of groups, and each group
                gets the one sphere that contains all of it. Every sampled
                point of the hull is inside a sphere by construction. These
                links only have to be missed, so a model that is a little fat
                and cannot have a hole is the right trade -- and cuRobo's own
                reduction to a budget (refit_link_spheres) cannot be used
                here: on these hulls it returned 2 mm specks for seven links,
                the head among them, which is no collision model at all.
  the hand      collision := the visual mesh, as on the G1 (the Dex1's own
                collision meshes are thin shells the fitter cannot fill).
  the mount     collision := the whole mount mesh, not the URDF's twelve
                slabs. Those exist because MuJoCo hulls a mesh; the sphere
                fitter does not, and handles the thin arm directly.
  the camera    a 42 x 42 x 23 mm box, as a mesh.
  not fitted    ankles, feet, the IMUs, the lidar and the head camera's
                housing: the arm cannot reach the first two, and the rest are
                slivers inside links that are fitted.

Only the right arm moves; hv1v2/curobo_approach.py locks every other joint.
"""

from __future__ import annotations

import argparse
import itertools
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(HERE)):
    while p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

from teleop import hand_cam_mount as mount
from teleop.curobo_robot import SPHERE_BUFFER_M, SPHERE_DENSITY, load_spheres as _load_spheres
from teleop.curobo_robot import set_sphere_buffer            # the G1 file's rule, unchanged

URDF_SRC = HERE / "urdf" / "HV1V2_with_dex1_1.urdf"
OUT_DIR = HERE / "sim" / "curobo"
URDF_OUT = OUT_DIR / "hv1v2_dex1.urdf"
CONFIG_OUT = OUT_DIR / "hv1v2_dex1.yml"

ARM = "right"
JOINT_ORDER = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
               "wrist_roll", "wrist_pitch", "wrist_yaw")
ARM_JOINTS = [f"{ARM}_{j}_joint" for j in JOINT_ORDER]
CAM_LINK = f"{ARM}_hand_cam_optical"
MOUNT_LINK = f"{ARM}_camera_mount"
D405_LINK = f"{ARM}_d405_body"

HAND_LINKS = [f"{ARM}_{n}" for n in ("dex1_base_link", "dex1_finger_link_1", "dex1_finger_link_2")]
MOVING_LINKS = tuple([f"{ARM}_{n}" for n in ("shoulder_pitch_link", "shoulder_roll_link", "shoulder_yaw_link",
                                             "elbow_link", "wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link")]
                     + HAND_LINKS + [MOUNT_LINK, D405_LINK])
BODY_LINKS = (["pelvis", "waist_yaw_link", "waist_roll_link", "torso_link", "head_yaw_link", "head_pitch_link"]
              + [f"left_{n}" for n in ("shoulder_pitch_link", "shoulder_roll_link", "shoulder_yaw_link",
                                       "elbow_link", "wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link",
                                       "dex1_base_link")]
              + [f"{s}_{b}" for s in ("left", "right")
                 for b in ("hip_pitch_link", "hip_roll_link", "hip_yaw_link", "knee_link")])
SPHERE_LINKS = set(MOVING_LINKS) | set(BODY_LINKS)

# How many spheres cover each of the links that only have to be missed (see the
# module docstring). Sphere count is what spends the 8 GB card (batch x seeds x
# horizon x spheres), so this is a budget. The right forearm, wrist, hand, mount
# and camera are not here: they keep whatever cuRobo's fitter gives them.
COVER = {"torso_link": 28, "pelvis": 12, "head_pitch_link": 10, "head_yaw_link": 4,
         "waist_yaw_link": 4, "waist_roll_link": 3,
         **{f"{s}_{b}": n for s in ("left", "right")
            for b, n in (("hip_pitch_link", 5), ("hip_roll_link", 4), ("hip_yaw_link", 10), ("knee_link", 8))},
         **{f"left_{b}": n for b, n in (("shoulder_pitch_link", 4), ("shoulder_roll_link", 5),
                                        ("shoulder_yaw_link", 6), ("elbow_link", 5), ("wrist_roll_link", 5),
                                        ("wrist_pitch_link", 3), ("wrist_yaw_link", 3), ("dex1_base_link", 4))},
         }
COVER.pop("torso_link")
# The links the right arm works beside: their own pass of cuRobo's fitter, at a density low enough
# to stay inside the sphere budget (see the module docstring).
REFINE = ("torso_link", "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link")
REFINE_DENSITY = 0.5

# Pairs that CANNOT touch, whatever the arm does, and are therefore not checked.
#   right_shoulder_roll_link / torso_link   the roll link hangs from the shoulder beside the torso, and
#       the true hulls are 18 mm apart at rest, 14 at the zero pose and still 3 at the roll joint's
#       inward limit -- the gap is set by the joint, not by where the arm goes. The sphere fits of the
#       two (each a few mm proud) read it as +2 mm at rest and -3 at zero, which would stop every plan
#       that starts with the arm down. Nothing is lost: what CAN reach the torso is the upper arm below
#       the elbow joint and everything past it, and those pairs stay checked.
NEVER_TOUCH = [("right_shoulder_roll_link", "torso_link")]
# right_elbow_link is NOT covered: it is the forearm, the part that crosses the table's edge, and a
# cover stands 33 mm outside it where cuRobo's own fit stands 3.
MIN_COVERAGE = 0.55


def build_urdf(out=URDF_OUT, only=None):
    """
    The combined URDF with absolute mesh paths and the collision geometry the fitter should see.

    A link whose spheres come from somewhere else -- the cover, or the other fitting pass -- is
    handed a 10 mm speck instead of its shape, so no pass spends minutes on an answer that is
    thrown away. `only` names the links THIS pass is for (the refine pass); by default it is every
    sphere link that is neither covered nor refined.
    """
    import trimesh
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(URDF_SRC)
    root = tree.getroot()
    mesh_dir = URDF_SRC.parent

    def absolute(f):
        return str((mesh_dir / f).resolve())

    box, speck = OUT_DIR / "d405_body.stl", OUT_DIR / "_speck.stl"
    trimesh.creation.box(extents=mount.D405_SIZE).export(str(box))
    trimesh.creation.box(extents=(0.01, 0.01, 0.01)).export(str(speck))
    for link in root.findall("link"):
        name = link.get("name")
        for m in link.iter("mesh"):
            m.set("filename", absolute(m.get("filename")))
        cols = link.findall("collision")
        if name not in SPHERE_LINKS:
            for c in cols:
                link.remove(c)
            continue
        vis = link.find("visual/geometry/mesh")
        if name == D405_LINK:
            src = str(box)
        elif name == MOUNT_LINK or name in HAND_LINKS:
            src = vis.get("filename")
        else:
            hull = trimesh.load(vis.get("filename"), force="mesh").convex_hull
            src = str(OUT_DIR / f"{name}_hull.stl")
            hull.export(src)
        if (name in COVER or name in REFINE) if only is None else (name not in only):
            src = str(speck)
        for c in cols[1:]:                       # one collision shape per link
            link.remove(c)
        geom = cols[0].find("geometry")
        for child in list(geom):
            geom.remove(child)
        ET.SubElement(geom, "mesh", {"filename": src})
        if name == D405_LINK:                    # ...and a mesh to draw, for viewers that skip boxes
            vg = link.find("visual/geometry")
            for child in list(vg):
                vg.remove(child)
            ET.SubElement(vg, "mesh", {"filename": src})
    mj = root.find("mujoco")
    if mj is not None:
        root.remove(mj)
    tree.write(out, encoding="unicode")
    return out


def cover_spheres(hull_stl, n, seed=0):
    """
    n spheres that together contain a convex hull: its volume and surface are sampled, the samples
    clustered (k-means), and each cluster gets the sphere centred on it that reaches its furthest
    point. Returns ([{center, radius}], how far the fattest sphere stands outside the hull in mm).
    """
    import trimesh
    from scipy.cluster.vq import kmeans2
    hull = trimesh.load(str(hull_stl), force="mesh")
    rng = np.random.default_rng(seed)
    lo, hi = hull.bounds
    inside = np.empty((0, 3))
    while len(inside) < 6000:                              # rejection-sample the volume
        P = rng.uniform(lo, hi, size=(20000, 3))
        N, d = np.asarray(hull.face_normals), np.einsum("ij,ij->i", hull.face_normals, hull.triangles[:, 0])
        inside = np.vstack([inside, P[(P @ N.T - d).max(axis=1) <= 0.0]])
    surface, _ = trimesh.sample.sample_surface(hull, 6000, seed=seed)
    pts = np.vstack([inside[:6000], np.asarray(surface), np.asarray(hull.vertices)])
    centres, label = kmeans2(inside[:6000], int(n), minit="++", seed=seed)
    label = np.argmin(np.linalg.norm(pts[:, None, :] - centres[None, :, :], axis=2), axis=1)
    N, d = np.asarray(hull.face_normals), np.einsum("ij,ij->i", hull.face_normals, hull.triangles[:, 0])
    out, proud = [], 0.0
    for k in range(int(n)):
        mine = pts[label == k]
        if not len(mine):
            continue
        r = float(np.linalg.norm(mine - centres[k], axis=1).max())
        out.append({"center": [float(v) for v in centres[k]], "radius": r})
        proud = max(proud, r + float((centres[k] @ N.T - d).max()))     # centre-to-nearest-face is negative inside
    return out, proud * 1000.0


def prune_unavoidable(builder, samples=400, seed=0):
    """
    Ignore self-collision pairs no motion can do anything about: two links that
    are both locked, and pairs in collision at EVERY sampled arm configuration
    (neighbours, whose sphere fits always share space around the joint).
    teleop/curobo_robot.prune_unavoidable's rule; without it nothing solves.
    """
    import yourdfpy
    spheres = {k: np.asarray([[c["center"][0], c["center"][1], c["center"][2], c["radius"]] for c in v], float)
               for k, v in builder.collision_spheres.items() if v}
    u = yourdfpy.URDF.load(str(URDF_OUT), build_scene_graph=True, load_meshes=False)
    arm = [j for j in ARM_JOINTS if j in u.actuated_joint_names]
    lo = np.array([u.joint_map[j].limit.lower for j in arm])
    hi = np.array([u.joint_map[j].limit.upper for j in arm])
    rng = np.random.default_rng(seed)
    links = sorted(spheres)
    pairs = [(a, b) for a, b in itertools.combinations(links, 2)
             if b not in set(builder.collision_matrix.get(a, ()))
             and a not in set(builder.collision_matrix.get(b, ()))]
    locked = [(a, b) for a, b in pairs if a not in MOVING_LINKS and b not in MOVING_LINKS]
    always = {p: True for p in pairs if p not in set(locked)}
    for q in rng.uniform(lo, hi, size=(int(samples), len(arm))):
        u.update_cfg({j: float(v) for j, v in zip(arm, q)})
        W = {}
        for ln in links:
            T, S = u.get_transform(ln), spheres[ln]
            W[ln] = np.c_[(T[:3, :3] @ S[:, :3].T).T + T[:3, 3], S[:, 3]]
        for pr in [p for p, v in always.items() if v]:
            A, B = W[pr[0]], W[pr[1]]
            gap = (np.linalg.norm(A[:, None, :3] - B[None, :, :3], axis=2) - A[:, None, 3] - B[None, :, 3]).min()
            if gap >= 0.0:
                always[pr] = False
    grouped = defaultdict(list)
    for a, b in locked + [p for p, v in always.items() if v]:
        grouped[a].append(b)
    for a, bs in grouped.items():
        builder.add_collision_ignore(a, bs)
    return len(locked), sum(always.values())


def build_config(out=CONFIG_OUT, density=SPHERE_DENSITY, samples=2000):
    """Fit collision spheres and write the cuRobo robot config."""
    from curobo.robot_builder import RobotBuilder
    urdf = build_urdf()
    builder = RobotBuilder(urdf_path=str(urdf), asset_path=str(OUT_DIR), tool_frames=[CAM_LINK])
    print(f"[curobo] fitting collision spheres (density {density}) ...")
    builder.fit_collision_spheres(sphere_density=density, compute_metrics=True, use_collision_mesh=True)
    bad = []
    if builder.link_metrics:
        print(f"\n  fitted by cuRobo:\n  {'link':<28s} {'n':>4s} {'cover':>7s} {'protrude':>9s} {'prot mm':>8s} {'gap mm':>7s}")
        for n, m in sorted(builder.link_metrics.items(), key=lambda kv: kv[1].coverage):
            if n in COVER or n in REFINE:
                continue
            flag = "   <-- POOR" if m.coverage < MIN_COVERAGE else ""
            if flag:
                bad.append((n, m.coverage))
            print(f"  {n:<28s} {m.num_spheres:4d} {m.coverage*100:6.1f}% {m.protrusion*100:8.1f}% "
                  f"{m.protrusion_dist_mean*1000:7.2f} {m.surface_gap_mean*1000:6.2f}{flag}")
    if bad:
        print(f"\n[curobo] {len(bad)} link(s) below {MIN_COVERAGE:.0%} coverage: "
              + ", ".join(f"{n} ({c:.1%})" for n, c in bad))
    print(f"\n[curobo] second pass, density {REFINE_DENSITY}: the links the right arm works beside")
    refine = RobotBuilder(urdf_path=str(build_urdf(OUT_DIR / "_refine.urdf", only=set(REFINE))),
                          asset_path=str(OUT_DIR), tool_frames=[CAM_LINK])
    refine.fit_collision_spheres(sphere_density=REFINE_DENSITY, compute_metrics=True, use_collision_mesh=True)
    for link in REFINE:
        builder.collision_spheres[link] = refine.collision_spheres[link]
        m = refine.link_metrics[link]
        print(f"  {link:<28s} {m.num_spheres:4d} {m.coverage*100:6.1f}% {m.protrusion*100:8.1f}% "
              f"{m.protrusion_dist_mean*1000:7.2f} {m.surface_gap_mean*1000:6.2f}")
        if m.coverage < MIN_COVERAGE:
            bad.append((link, m.coverage))
    print(f"\n[curobo] covering {len(COVER)} links that only have to be missed:")
    worst = 0.0
    for link, n in COVER.items():
        spheres, proud = cover_spheres(OUT_DIR / f"{link}_hull.stl", n)
        builder.collision_spheres[link] = spheres
        worst = max(worst, proud)
        print(f"  {link:<28s} {len(spheres):3d} spheres, r {min(c['radius'] for c in spheres)*1000:5.1f}-"
              f"{max(c['radius'] for c in spheres)*1000:5.1f} mm, at most {proud:5.1f} mm outside the hull")
    print(f"[curobo] {sum(len(v) for v in builder.collision_spheres.values())} spheres in all; the covered links "
          f"stand at most {worst:.0f} mm outside their hulls")
    print("\n[curobo] computing the self-collision ignore matrix ...")
    builder.compute_collision_matrix(prune_collisions=True, num_samples=samples)
    n_locked, n_always = prune_unavoidable(builder)
    print(f"[curobo] also ignored: {n_locked} pair(s) of links that are both locked, {n_always} pair(s) in "
          f"contact at every arm pose")
    cfg = builder.build()
    builder.save(cfg, str(out))
    set_sphere_buffer(out, SPHERE_BUFFER_M)
    apply_never_touch(out)
    print(f"[curobo] wrote {out}  (sphere buffer {SPHERE_BUFFER_M*1000:.0f} mm towards the world, cancelled "
          f"against the robot itself)")
    return out, bad


def apply_never_touch(path=CONFIG_OUT):
    """Write NEVER_TOUCH into a saved config's self-collision ignore list (both ways round)."""
    import yaml
    p = Path(path)
    d = yaml.safe_load(p.read_text())
    node = d["robot_cfg"]["kinematics"] if "robot_cfg" in d else d["kinematics"]
    ign = node.setdefault("self_collision_ignore", {})
    added = 0
    for a, b in NEVER_TOUCH:
        for x, y in ((a, b), (b, a)):
            lst = ign.setdefault(x, [])
            if y not in lst:
                lst.append(y)
                added += 1
    p.write_text(yaml.safe_dump(d, sort_keys=False))
    return added


def load_spheres(cfg_path=CONFIG_OUT):
    return _load_spheres(cfg_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true", help="fit spheres and save the config")
    ap.add_argument("--density", type=float, default=SPHERE_DENSITY)
    ap.add_argument("--show", action="store_true", help="serve the robot and its spheres in viser, to look at")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    if not URDF_SRC.exists():
        sys.exit(f"{URDF_SRC} is missing; run hv1v2/make_hv1v2_dex1_urdf.py first")
    bad = []
    if args.build or not CONFIG_OUT.exists():
        _, bad = build_config(density=args.density)
    elif apply_never_touch():                      # a config from before NEVER_TOUCH changed
        print(f"[curobo] {CONFIG_OUT.name}: the pairs that cannot touch were added to its ignore list")
    sph = load_spheres()
    n = sum(len(v) for v in sph.values())
    moving = sum(len(v) for k, v in sph.items() if k in MOVING_LINKS)
    print(f"\n{n} spheres over {len(sph)} links ({moving} on the right arm and hand, {n - moving} on the body)")
    for link in sorted(sph, key=lambda k: -len(sph[k])):
        r = [s[3] for s in sph[link]]
        print(f"  {link:<28s} {len(sph[link]):4d} spheres, r {min(r)*1000:5.1f}-{max(r)*1000:5.1f} mm")
    if args.show:
        import time
        from curobo.robot_builder import RobotBuilder
        builder = RobotBuilder.from_config(str(CONFIG_OUT))
        cfg = builder.build()
        print(f"\n[viser] open http://localhost:{args.port}   Ctrl+C to stop")
        _v = builder.visualize(cfg, port=args.port)
        try:
            while True:
                time.sleep(0.2)
        except KeyboardInterrupt:
            print("\n[viser] stopped")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
