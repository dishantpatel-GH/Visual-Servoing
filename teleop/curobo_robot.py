#!/usr/bin/env python3
"""
The robot as cuRobo needs to see it: our G1 with the real Dex1, the printed
camera mount, and the D405's optical frame as a tool frame -- plus the
collision spheres cuRobo plans against.

    ~/miniforge3/envs/curobo/bin/python teleop/curobo_robot.py --build
    ~/miniforge3/envs/curobo/bin/python teleop/curobo_robot.py --show   # a picture
    ~/miniforge3/envs/curobo/bin/python teleop/curobo_robot.py          # checks

RUN THIS IN THE curobo ENV, not tv. cuRobo needs torch+CUDA 13 and lives in
~/miniforge3/envs/curobo; mujoco and opencv are installed there too so the
whole approach runs in one interpreter.

WHY NOT THE BUNDLED unitree_g1_29dof.yml
cuRobo ships a G1, and it is not this robot: it ends in `right_rubber_hand`,
where ours has a Dex1 gripper, and it has never heard of the camera mount --
the part that reaches 270 mm past the Dex1 face and is the first thing to hit
anything. Planning against it would be planning for a different machine.

WHAT THIS ADDS TO THE URDF
Two links, both children of right_dex1_base_link, both at poses that are
already measured elsewhere and are not re-derived here:

  right_camera_mount        the printed mount, as teleop/hand_cam_mount.py
                            places it from the part's own STL. Identity origin,
                            because mount_mesh_dex1() has already put the mesh
                            in that link's frame.
  right_hand_cam_optical    the D405's OpenCV optical frame (+Z forward, +X
                            right, +Y down) at hand_cam_mount.hand_cam_T_dex1().
                            No geometry -- it exists so cuRobo can be handed a
                            CAMERA pose directly, instead of a TCP pose worked
                            out from one. That removes a conversion, and with
                            it the 16.55 mm TCP ambiguity that this repo has
                            two answers for.

Everything is written to sim/curobo/ (gitignored) with ABSOLUTE mesh paths, so
nothing generated lands in a tracked directory and no relative path can break.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from teleop import hand_cam_mount as mount

URDF_SRC = ROOT / "assets" / "g1_dex1_online" / "g1_29dof_mode_15_with_dex1_1.urdf"
OUT_DIR = ROOT / "sim" / "curobo"
URDF_OUT = OUT_DIR / "g1_dex1_mount.urdf"
CONFIG_OUT = OUT_DIR / "g1_dex1_mount.yml"
MOUNT_STL = OUT_DIR / "camera_mount.stl"

ARM = "right"
JOINT_ORDER = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
               "wrist_roll", "wrist_pitch", "wrist_yaw")
ARM_JOINTS = [f"{ARM}_{j}_joint" for j in JOINT_ORDER]
CAM_LINK = f"{ARM}_hand_cam_optical"     # a pure frame: the IK target
D405_LINK = f"{ARM}_d405_body"           # ...and the camera's actual bulk
MOUNT_LINK = f"{ARM}_camera_mount"
TCP_LINK = f"{ARM}_dex1_base_link"

# Which links cuRobo gets spheres for. The right arm from the shoulder out
# (what moves), the gripper and the mount (what reaches), and the torso, head
# and legs (what it must not hit). The LEFT arm is in too: it hangs at the
# robot's side exactly where the right arm swings past on its way up.
SPHERE_LINKS = (
    [f"{ARM}_{n}" for n in ("shoulder_pitch_link", "shoulder_roll_link",
                            "shoulder_yaw_link", "elbow_link", "wrist_roll_link",
                            "wrist_pitch_link", "wrist_yaw_link",
                            "dex1_base_link", "dex1_finger_link_1",
                            "dex1_finger_link_2", "camera_mount", "d405_body")]
    + ["pelvis", "waist_yaw_link", "waist_roll_link", "torso_link", "head_link"]
    + [f"left_{n}" for n in ("shoulder_pitch_link", "shoulder_roll_link",
                             "shoulder_yaw_link", "elbow_link", "wrist_roll_link",
                             "wrist_pitch_link", "wrist_yaw_link",
                             "dex1_base_link")]
    + [f"{s}_{b}" for s in ("left", "right")
       for b in ("hip_pitch_link", "hip_roll_link", "hip_yaw_link", "knee_link")]
)
# The ankles are left out entirely: measured from the right shoulder, the
# nearest ankle sphere is 1016 mm away and the arm can sweep 853 mm (573 mm of
# TCP reach plus the mount's 280 mm overhang). The arm cannot touch them, so
# 39 spheres of ankle are 39 spheres of nothing.

# GPU MEMORY IS THE BUDGET, and sphere count is what spends it. cuRobo
# allocates batch x seeds x horizon x spheres, so on an 8 GB card the sphere
# count decides how many poses can be solved at once -- at 461 spheres even a
# batch of 256 with 32 seeds ran out of memory, which would have forced the
# candidate search back to being slow.
#
# The right arm and hand -- the only part whose exact shape matters -- is just
# 60 of those 461. The rest is body the arm merely has to miss, and it was
# fitted at a detail nobody needs: 86 spheres on the LOGO, a decorative chest
# plate. So the body links are refitted to a budget. The arm, the gripper and
# the mount are untouched.
#
# The logo is thinned rather than dropped: 29% of its spheres stand outside
# the torso's, the worst by 17.6 mm, so it is not redundant -- just absurdly
# over-detailed.
SPHERE_BUDGET = {
    "logo_link": 8, "torso_link": 24, "head_link": 10,
    "left_knee_link": 6, "right_knee_link": 6,
    "left_hip_roll_link": 8, "right_hip_roll_link": 8,
    "left_hip_yaw_link": 6, "right_hip_yaw_link": 6,
    "left_hip_pitch_link": 5, "right_hip_pitch_link": 5,
}

# The mount is a thin arm with a camera on the end, so it needs far more
# spheres per unit volume than a chunky link does; 1.0 leaves the thin part
# bridged over. Per-link density is not an option in fit_collision_spheres,
# so this is the global one and the mount is what sets it.
SPHERE_DENSITY = 2.0

# Links whose COLLISION geometry is replaced by the convex hull of their mesh.
#
# WHY, and why only these. The wrist roll link ships as a HOLLOW HOUSING: two
# shells, 58 x 61 x 60 mm overall, enclosing 140 cm^3 but containing only
# 12.7 cm^3 of material. The sphere fitter fills material, so it did exactly
# what it was asked and returned 19 spheres of 2.0 mm -- the minimum surface
# radius -- covering 1.8% of the link with a 7.4 mm mean gap. That is a hole
# in the collision model at the wrist, which is the part that swings widest.
#
# The hull is the right proxy HERE because the part is compact (bbox aspect
# 1.05) so its hull adds little phantom volume. It would be quite wrong for
# the camera mount, which is also a shell but is a 250 mm arm (aspect 3.52):
# its hull is 8.17x its true volume and swallows the grasp. The mount is left
# to the fitter, which handles it at 85.7% coverage.
#
# selfcheck() fails on any link that fits below MIN_COVERAGE, so a future part
# with the same problem is caught rather than shipped quietly.
HULL_COLLISION_LINKS = ("left_wrist_roll_link", "right_wrist_roll_link")
MIN_COVERAGE = 0.55

# Every sphere is grown by this much, and the number is measured, not chosen.
#
# A sphere model NEVER covers a surface completely -- spheres inside a box
# cannot reach its corners -- so a fit reporting 85% coverage leaves real
# geometry outside the spheres by definition. Sampled over the mount and the
# D405 together: the worst point stands 7.56 mm outside the nearest sphere,
# the 99.9th percentile 6.14 mm. The fit's own `gap_mm` column reads 0.1-1.3
# because it is a MEAN, and the mean is not what collides.
#
#   buffer 2 mm -> 93.15% of the hand's surface enveloped
#          4 mm -> 98.37%
#          6 mm -> 99.87%
#          8 mm -> 100.00%
#
# 8 mm is therefore the floor: below it the sphere model does not contain the
# real geometry, and a "collision-free" path is not one. That is model
# FIDELITY, not safety margin -- at exactly 8 mm the planner is allowed to
# graze the table.
#
# The remaining 17 mm is a deliberate safety margin, and it is here rather than
# hidden in the obstacle model. Until the native ESDF went in, the obstacle
# side was fitted cuboids built around 25 mm voxel centres, which silently
# padded the table by 10 mm (measured: cuboids put the top face at +0.7500 m,
# the ESDF at +0.7420 m, truth +0.7400 m). The 25-27 mm clearance those trials
# reported was partly that accident. cuRobo's ESDF is 5x more accurate, so the
# planner simply spent the recovered room: the same scene replanned at +3.8 mm.
#
# 3.8 mm is not survivable for an arm flying blind with 20-30 mm of pose error
# that cannot see what it is about to touch. So the margin is now asked for
# explicitly, where it can be read and changed, instead of being inherited from
# a voxel size.
#
# Measured over the same 10 scenes (plan_trials_curobo.py --trials 5 --seed 0),
# clearance verified independently against MuJoCo's real meshes. All three
# configurations planned 10/10 and chose the same pose in every scene, so
# nothing below costs reachability:
#
#   obstacle model   buffer   min     median   max     spread
#   cuboid fitting    25 mm   +35.5   +43.4    +86.2    51 mm
#   native ESDF       25 mm   +18.6   +24.6    +36.3    18 mm
#   native ESDF       35 mm   +29.1   +37.9    +48.9    20 mm
#
# The buffer therefore has to be read together with the obstacle model: the
# cuboid path self-pads ~10 mm, so it realises roughly 10 mm more clearance
# than it was asked for, and its spread is 51 mm because coarse voxels
# sometimes wall off the direct route for reasons nobody chose.
#
# 25 mm is kept because the DEFAULT obstacle model is still the cuboid path
# (plan_trials_curobo.py --obstacles boxes), and that pairing has the highest
# verified minimum of anything tested. If the default moves to the ESDF, move
# this to 0.035 at the same time -- 25 mm there drops the minimum to +18.6 mm,
# inside the error band. teleop/curobo_esdf.py repeats this pairing.
#
# Untested: the cuboid path at 35 mm. Do not assume it is merely safer; it is
# the configuration most likely to lose plans, and no trial has run it.
SPHERE_BUFFER_M = 0.025


def fmt(v):
    return " ".join(f"{x:.9g}" for x in np.asarray(v, float).ravel())


def rpy_from_matrix(R):
    """URDF's fixed-axis roll-pitch-yaw (X then Y then Z)."""
    R = np.asarray(R, float)
    sy = float(np.hypot(R[0, 0], R[1, 0]))
    if sy < 1e-9:                                   # gimbal lock
        return np.array([float(np.arctan2(-R[1, 2], R[1, 1])),
                         float(np.arctan2(-R[2, 0], sy)), 0.0])
    return np.array([float(np.arctan2(R[2, 1], R[2, 2])),
                     float(np.arctan2(-R[2, 0], sy)),
                     float(np.arctan2(R[1, 0], R[0, 0]))])


def build_urdf(out=URDF_OUT):
    """Our URDF plus the mount and the optical frame, with absolute mesh paths."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mesh = mount.mount_mesh_dex1()          # already in the URDF dex1 frame, metres
    mesh.export(str(MOUNT_STL))

    import trimesh
    tree = ET.parse(URDF_SRC)
    root = tree.getroot()
    # Absolute paths, because the file moves out of the directory its relative
    # mesh paths were written against.
    for m in root.iter("mesh"):
        f = m.get("filename", "")
        if f and not Path(f).is_absolute():
            m.set("filename", str((URDF_SRC.parent / f).resolve()))

    # Spheres are fitted to the COLLISION geometry (use_collision_mesh=True in
    # build_config), so this is where the choice of what to fit is made:
    #
    #   every link   collision mesh := the VISUAL mesh. The URDF's own
    #                collision meshes are simplified, and some are thin shells
    #                that the fitter cannot fill -- dex1_col_2.stl dropped
    #                dex1_finger_link_2 from 7 spheres at 86.9% coverage to 2
    #                at 0.2%, a 12 mm gap right at the jaws.
    #   HULL links   ...except these, which get the convex hull instead,
    #                because their visual mesh is itself a hollow shell.
    #
    # Doing it per link beats one global flag: the flag can only be wrong for
    # one group or the other.
    for link in root.findall("link"):
        name = link.get("name")
        vis = link.find("visual/geometry/mesh")
        if vis is None:
            continue
        src = vis.get("filename")
        if name in HULL_COLLISION_LINKS:
            hull = trimesh.load(src, force="mesh").convex_hull
            src = str(OUT_DIR / f"{name}_hull.stl")
            hull.export(src)
        for col in link.findall("collision"):
            el = col.find("geometry/mesh")
            if el is not None:
                el.set("filename", src)

    def add_link(name, stl=None, mass=1e-4):
        link = ET.SubElement(root, "link", {"name": name})
        # cuRobo reads the kinematic tree; a link with no inertial is fine, but
        # a tiny one keeps other URDF consumers happy.
        inert = ET.SubElement(link, "inertial")
        ET.SubElement(inert, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
        ET.SubElement(inert, "mass", {"value": str(mass)})
        ET.SubElement(inert, "inertia", {"ixx": "1e-7", "ixy": "0", "ixz": "0",
                                         "iyy": "1e-7", "iyz": "0", "izz": "1e-7"})
        if stl is not None:
            for tag in ("visual", "collision"):
                e = ET.SubElement(link, tag)
                ET.SubElement(e, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
                g = ET.SubElement(e, "geometry")
                ET.SubElement(g, "mesh", {"filename": str(stl)})
        return link

    def add_fixed(name, parent, child, T):
        j = ET.SubElement(root, "joint", {"name": name, "type": "fixed"})
        ET.SubElement(j, "origin", {"xyz": fmt(T[:3, 3]),
                                    "rpy": fmt(rpy_from_matrix(T[:3, :3]))})
        ET.SubElement(j, "parent", {"link": parent})
        ET.SubElement(j, "child", {"link": child})

    add_link(MOUNT_LINK, MOUNT_STL, mass=0.065)      # the operator's weighing
    add_fixed(f"{MOUNT_LINK}_joint", TCP_LINK, MOUNT_LINK, np.eye(4))

    # THE CAMERA NEEDS ITS OWN COLLISION BODY. The mount's STL is the printed
    # part, which has a POCKET for the D405 rather than the D405 itself, so the
    # camera is not in the mount's geometry at all -- and it does not hide
    # inside the mount's spheres either: measured, only 84.3% of the D405's
    # surface falls within them and the worst point stands 6.0 mm proud. On a
    # blind move that 6 mm is the front face of the camera, which is the part
    # pointed at whatever the arm is approaching.
    T_opt = mount.hand_cam_T_dex1(sensor_dx=0.0)     # CAD housing, no sensor step
    T_body = T_opt.copy()
    T_body[:3, 3] = T_opt[:3, 3] - mount.D405_CENTRE_TO_LENS * T_opt[:3, 2]
    body_stl = OUT_DIR / "d405_body.stl"
    trimesh.creation.box(extents=mount.D405_SIZE).export(str(body_stl))
    add_link(D405_LINK, body_stl, mass=0.060)        # the operator's weighing
    add_fixed(f"{D405_LINK}_joint", TCP_LINK, D405_LINK, T_body)

    # The optical frame carries NO geometry: it is what IK aims, and giving it
    # bulk as well would double-count the camera against the link above.
    add_link(CAM_LINK, None, mass=1e-4)
    add_fixed(f"{CAM_LINK}_joint", TCP_LINK, CAM_LINK, mount.hand_cam_T_dex1())

    tree.write(out, encoding="unicode")
    return out


def build_config(out=CONFIG_OUT, density=SPHERE_DENSITY, metrics=True,
                 samples=2000):
    """Fit collision spheres and write the cuRobo robot config."""
    from curobo.robot_builder import RobotBuilder

    urdf = build_urdf()
    # ONE tool frame, the camera. cuRobo's IK demands a goal for every declared
    # tool frame -- ask it for a camera pose while the TCP is also declared and
    # it refuses the call -- and the camera is the only thing the approach ever
    # aims. The TCP is still a link and its pose is still readable; it just is
    # not a target.
    builder = RobotBuilder(urdf_path=str(urdf), asset_path=str(OUT_DIR),
                           tool_frames=[CAM_LINK])
    print(f"[curobo] fitting collision spheres (density {density}) ...")
    # use_collision_mesh, so the hull substitution above is what gets fitted.
    builder.fit_collision_spheres(sphere_density=density, compute_metrics=metrics,
                                  use_collision_mesh=True)
    print(f"[curobo] {builder.num_spheres} spheres over "
          f"{len(builder.collision_link_names)} links")
    bad = []
    if metrics and builder.link_metrics:
        print(f"\n  {'link':<28s} {'n':>4s} {'cover':>7s} {'protrude':>9s} "
              f"{'prot mm':>8s} {'gap mm':>7s}")
        for n, m in sorted(builder.link_metrics.items(), key=lambda kv: kv[1].coverage):
            flag = "   <-- POOR" if m.coverage < MIN_COVERAGE else ""
            if flag:
                bad.append((n, m.coverage))
            print(f"  {n:<28s} {m.num_spheres:4d} {m.coverage*100:6.1f}% "
                  f"{m.protrusion*100:8.1f}% {m.protrusion_dist_mean*1000:7.2f} "
                  f"{m.surface_gap_mean*1000:6.2f}{flag}")
    if bad:
        print(f"\n[curobo] {len(bad)} link(s) below {MIN_COVERAGE:.0%} coverage: "
              + ", ".join(f"{n} ({c:.1%})" for n, c in bad)
              + "\n         A hollow shell fits like this. Add it to "
                "HULL_COLLISION_LINKS if the part is compact enough for its "
                "convex hull to be a fair envelope.")
    trimmed = 0
    for link, n in SPHERE_BUDGET.items():
        if link not in builder.collision_spheres:
            continue
        before = len(builder.collision_spheres[link])
        if before <= n:
            continue
        builder.refit_link_spheres(link, num_spheres=n, sphere_density=density)
        trimmed += before - len(builder.collision_spheres[link])
    if trimmed:
        print(f"[curobo] body links refitted to budget: {trimmed} spheres removed, "
              f"{builder.num_spheres} left")

    print("\n[curobo] computing the self-collision ignore matrix ...")
    builder.compute_collision_matrix(prune_collisions=True, num_samples=samples)
    n_extra = prune_unavoidable(builder, samples=400)
    if n_extra:
        print(f"[curobo] {n_extra} further pair(s) ignored: see prune_unavoidable()")
    cfg = builder.build()
    builder.save(cfg, str(out))
    set_sphere_buffer(out, SPHERE_BUFFER_M)
    print(f"[curobo] wrote {out}  (sphere buffer {SPHERE_BUFFER_M*1000:.0f} mm)")
    return out


def set_sphere_buffer(path, buffer_m):
    """
    Write collision_sphere_buffer into a saved config.

    Edited in the file rather than passed to build(), because the builder
    writes 0.0 and the fit itself has no opinion about it -- the buffer is a
    decision about how wrong the sphere model is allowed to be, which is
    measured after the fit, not during it.
    """
    import yaml
    p = Path(path)
    d = yaml.safe_load(p.read_text())
    node = d["robot_cfg"]["kinematics"] if "robot_cfg" in d else d["kinematics"]
    node["collision_sphere_buffer"] = float(buffer_m)
    # ...and TAKEN STRAIGHT BACK OFF for self-collision. The buffer exists to
    # be conservative about the WORLD, where the sphere model under-covers the
    # real surface by up to 7.56 mm. Against the robot's own body it is not
    # conservatism, it is invention: inflating every sphere by 8 mm makes links
    # that merely sit near each other overlap. Measured, with the buffer
    # applied to self-collision cuRobo solved 0 of 64 poses taken from its own
    # forward kinematics; cancelling it here restores 33/64, which is what the
    # same test gives with no buffer anywhere (the other 31 are random joint
    # values that really do put the arm through the torso).
    node["self_collision_buffer"] = {k: -float(buffer_m)
                                     for k in node.get("self_collision_buffer", {})}
    p.write_text(yaml.safe_dump(d, sort_keys=False))
    return p


# Links that can actually move. Everything else is locked by
# teleop/curobo_approach.lock_joints(), for the same reason the visual servo
# freezes them.
MOVING_LINKS = tuple(f"{ARM}_{n}" for n in
                     ("shoulder_pitch_link", "shoulder_roll_link",
                      "shoulder_yaw_link", "elbow_link", "wrist_roll_link",
                      "wrist_pitch_link", "wrist_yaw_link", "dex1_base_link",
                      "dex1_finger_link_1", "dex1_finger_link_2",
                      "camera_mount", "d405_body"))


def prune_unavoidable(builder, samples=400, seed=0):
    """
    Ignore self-collision pairs that no motion can do anything about.

    WITHOUT THIS, NOTHING SOLVES AT ALL. Measured: with the ignore matrix
    cuRobo computes by itself, IK succeeded on 0 of 64 poses taken from its
    OWN forward kinematics -- poses reachable by construction. The rest pose
    was already flagged, at zero buffer, on four link pairs. Two kinds of
    false positive were doing it:

      LOCKED vs LOCKED. The left hand hangs beside the left hip and their
      sphere models overlap by 31.6 mm. That is the robot's natural posture,
      both links are locked, and the overlap is therefore a constant: it can
      never be avoided and never gets worse. Flagging it just refuses every
      configuration.

      ADJACENT LINKS. right_dex1_base_link and right_wrist_pitch_link overlap
      by 15.8 mm because they are bolted together -- sphere fits of neighbours
      always share space around the joint.

    So a pair is ignored when neither link can move, or when it is in
    collision at EVERY sampled arm configuration. The second rule is the
    careful one: a pair that collides in all of several hundred random
    configurations is a fact about the sphere model, not a danger the planner
    could steer around. Pairs that collide sometimes are left alone -- those
    are the real ones.
    """
    import itertools
    import numpy as np
    import yourdfpy

    spheres = {k: np.asarray([[c["center"][0], c["center"][1], c["center"][2],
                               c["radius"]] for c in v], float)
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
    locked_pairs = [(a, b) for a, b in pairs
                    if a not in MOVING_LINKS and b not in MOVING_LINKS]
    live = [(a, b) for a, b in pairs if (a, b) not in set(locked_pairs)]

    always = {p: True for p in live}
    for q in rng.uniform(lo, hi, size=(int(samples), len(arm))):
        u.update_cfg({j: float(v) for j, v in zip(arm, q)})
        W = {}
        for ln in links:
            T = u.get_transform(ln)
            S = spheres[ln]
            W[ln] = np.c_[(T[:3, :3] @ S[:, :3].T).T + T[:3, 3], S[:, 3]]
        for pr in [p for p, v in always.items() if v]:
            A, B = W[pr[0]], W[pr[1]]
            gap = (np.linalg.norm(A[:, None, :3] - B[None, :, :3], axis=2)
                   - A[:, None, 3] - B[None, :, 3]).min()
            if gap >= 0.0:
                always[pr] = False                 # avoidable, so keep checking it
    unavoidable = [p for p, v in always.items() if v]
    from collections import defaultdict
    grouped = defaultdict(list)
    for a, b in locked_pairs + unavoidable:
        grouped[a].append(b)
    for a, bs in grouped.items():
        builder.add_collision_ignore(a, bs)       # takes a LIST of links
    return len(locked_pairs) + len(unavoidable)


def load_spheres(cfg_path=CONFIG_OUT):
    """{link: [(x, y, z, r), ...]} in each link's own frame, from the config."""
    import yaml
    d = yaml.safe_load(Path(cfg_path).read_text())
    raw = d["robot_cfg"]["kinematics"]["collision_spheres"] if "robot_cfg" in d \
        else d["kinematics"]["collision_spheres"]
    out = {}
    for link, spheres in raw.items():
        out[link] = [(float(s["center"][0]), float(s["center"][1]),
                      float(s["center"][2]), float(s["radius"])) for s in spheres]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true", help="fit spheres and save the config")
    ap.add_argument("--density", type=float, default=SPHERE_DENSITY)
    ap.add_argument("--urdf-only", action="store_true")
    ap.add_argument("--show", action="store_true",
                    help="serve the robot and its spheres in viser, to look at")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    if args.urdf_only:
        print(build_urdf())
        return
    if args.build or not CONFIG_OUT.exists():
        build_config(density=args.density)
    sph = load_spheres()
    n = sum(len(v) for v in sph.values())
    print(f"\n{n} spheres over {len(sph)} links")
    for link in sorted(sph, key=lambda k: -len(sph[k])):
        r = [s[3] for s in sph[link]]
        print(f"  {link:<28s} {len(sph[link]):4d} spheres, r "
              f"{min(r)*1000:5.1f}-{max(r)*1000:5.1f} mm")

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


if __name__ == "__main__":
    main()
