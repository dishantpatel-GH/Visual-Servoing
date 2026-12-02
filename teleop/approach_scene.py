#!/usr/bin/env python3
"""
The collision model and the MuJoCo scene the AUTOMATIC APPROACH is solved in.

The approach is the step that used to be teleop: the head camera says where the
tibial plate is, and the arm drives itself blind to a pose from which the WRIST
camera can see the plate. Only then does the existing visual servo take over.
Driving blind is the whole reason this file exists -- a servo corrects its own
mistakes, a blind move does not, so the geometry it is planned against has to be
the geometry the robot actually has.

    ~/miniforge3/envs/tv/bin/python teleop/approach_scene.py            # checks
    ~/miniforge3/envs/tv/bin/python teleop/approach_scene.py --build    # write it

WHAT THIS FIXES ABOUT sim/g1_dex1_teleop.xml
That model is what the visual servo already solves IK against, and two things in
it are wrong for planning a blind move:

  THE GRIPPER IS THE WRONG PART. Its mesh is literally named
  dex1_1_base_link_no_camera.STL -- a different, lighter Dex1 than the one on
  this robot. teleop/payload_model.py already carries the real INERTIALS across
  from assets/g1_dex1_online/g1_29dof_mode_15_with_dex1_1.urdf; nothing carried
  the SHAPE across, so collision avoidance was avoiding the wrong jaws.
  patch_gripper() replaces their collision geoms with the URDF's own collision
  meshes. Cross-check that the URDF is the right source: dex1_col_1.stl reaches
  143.3 mm from the Dex1 face, which is 39.8 mm past the TCP -- exactly the
  39.8 mm view_camera_tibial_plate.py measured independently.

  THE CAMERA MOUNT IS NOT IN IT AT ALL. The mount reaches 269 mm out from the
  Dex1 face and 114 mm above the gripper axis, carrying the D405 on the end. It
  is the furthest-reaching part of the arm by a wide margin and the likeliest
  thing to hit the table, and the model had no idea it existed.

WHY THE MOUNT IS TWELVE PIECES AND NOT ONE MESH
MuJoCo collides meshes by their CONVEX HULL, and the mount is a thin arm with a
camera head on the end: its hull is 8.17x its true volume, and it SWALLOWS THE
GRASP. Measured: 214 of the plate's 27032 vertices sit inside the hull when the
plate is at the taught pre-grasp, so a single mesh geom would report the gripper
in collision at the very grasp the rig performs successfully every time.

So the mount is sliced along its own arm axis and each slab hulled separately.
Twelve slabs hold it at 1.98x the true volume with 0.00 mm of over-reach past
the real surface, and leave the plate 61.6 mm clear at the taught grasp. Because
each piece is already convex, MuJoCo's own convexification changes nothing: the
model collides exactly these shapes. A dependency-free decomposition -- coacd is
not in the tv env and is not needed.

Slab BOXES were tried first and are much worse than they look: 3.22x the volume
and 28.0 mm of over-reach, which slicing finer does not improve at all, because
the error is in the cross-section (the clamp is a C around the gripper neck, and
no axis-aligned box fits a C). On a move with a 20-30 mm error budget, 28 mm of
phantom geometry decides whether the planner can work near the table.

And measure the SURFACE, not the vertices. Boxing each slab's vertices reported
99.94% coverage and really covered 71.4% of the surface: a triangle running up
the arm spans a slab boundary and bulges outside both of the boxes holding its
corners. The flattering number was the bug.

FRAMES, AND THE 16.55 mm TRAP
There are two incompatible definitions of "the TCP" in this repo:

    hand_cam_mount.TCP_OFFSET_X   103.50 mm from the Dex1 face
    the MuJoCo site right_tcp     120.05 mm along the same axis

teleop/payload_model.py flags the disagreement and sidesteps it by never using a
TCP offset. This file cannot sidestep it -- converting "put the camera here"
into an IK target means crossing from the camera to the site -- so it crosses at
the DEX1 BASE LINK instead, which the two models agree on exactly: same origin,
Rz(+90 deg), verified by comparing both models at matched configurations.
T_site_cam() therefore composes

    (MuJoCo dex1 -> site), read from the model
    (URDF dex1 -> MuJoCo dex1) = Rz(+90 deg), payload_model.R_MJ_URDF
    (URDF dex1 -> camera optical), hand_cam_mount.hand_cam_T_dex1()

and no TCP offset appears anywhere. Using hand_cam_mount.T_tcp_cam() against the
MuJoCo site instead puts the camera 16.55 mm out, with zero rotation error --
which is over half the blind move's whole error budget, and invisible, because
it is a pure translation along the gripper axis.

(view_place_sim.py does compose them that way, so its camera sits 16.55 mm out.
It is a viewer of the PLACE and is left alone deliberately: the servo it
illustrates converges on what the camera sees, not on where the model thinks
the camera is.)

THE PICK IS FROM THE FIXTURE, NOT FROM THE TABLE
data/teach/pregrasp_goal_tibial_plate.json describes itself as "tibial base
plate in fixture", and the fixture tracker publishes T_cam_plate_seated as the
fixture's own pose -- seated, the plate's frame and the fixture's frame are the
SAME frame. Verified here: put the plate at the fixture's pose and its stem tip
lands 17.000 mm down the hole axis at 0.000 deg of tilt, which is exactly the
SEATED_DEPTH_M the place phase uses. So the scene is table + fixture + plate
seated in it, and the plate's pose is not a free parameter.
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mujoco

from teleop import hand_cam_mount as mount
from teleop.payload_model import R_MJ_URDF

BASE_XML = ROOT / "sim" / "g1_dex1_teleop.xml"
URDF_PATH = ROOT / "assets" / "g1_dex1_online" / "g1_29dof_mode_15_with_dex1_1.urdf"
URDF_MESHES = URDF_PATH.parent / "meshes"
SCENE_DIR = ROOT / "sim" / "approach_scene"

PLATE_PLY = ROOT / "perception" / "assets" / "tibial_plate_6.ply"
FIXTURE_PLY = ROOT / "perception" / "assets" / "tibial_fixture.ply"
POCKET_NPZ = ROOT / "perception" / "assets" / "tibial_fixture_pocket.npz"

# The D405 on the mount, and the head D435 the model already carries. Both are
# run at 848 x 480; the operator's rig never uses anything else.
CAM_W, CAM_H = 848, 480
D405_FOVY_DEG = 58.0
HEAD_CAM = "head_cam"

# MuJoCo render groups, used here to separate the robot from everything else.
# That separation is what lets the robot be masked out of its own depth image:
# rendering groups 0 and 1 alone gives the robot's depth, and any measured pixel
# at that range is the robot looking at itself, not an obstacle. The real
# pipeline has to do the same thing from the URDF and the joint angles, so sim
# and real share the code rather than sim cheating with segmentation.
GROUP_ROBOT = (0, 1)      # the robot's own visual and collision geoms
GROUP_WORLD = 2           # table, fixture, plate, props -- things the depth sees
GROUP_COLLISION = 4       # stand-in shapes (the mount's hulls, depth voxels)

# The D405's usable depth range. The far limit is the operator's: beyond 50 cm
# the plate's pose is not trustworthy, so no approach pose may stand further
# off than this. The near limit is the sensor's own minimum.
D405_RANGE_M = (0.070, 0.500)

# Which URDF collision mesh replaces which MuJoCo body's collision geom. The
# URDF has ONE link per finger and MuJoCo splits each into three rigid bodies
# (link / body / pad) with no joints between them, so the URDF's single finger
# mesh covers all three -- see DEX1_SILENCE.
DEX1_COLLISION = {"dex1_base_link": "Dex1_base_link.STL",
                  "dex1_finger_link_1": "dex1_col_1.stl",
                  "dex1_finger_link_2": "dex1_col_2.stl"}
# ...and every MuJoCo body in the gripper whose own collision geoms must stop
# colliding, or the wrong shape would be avoided alongside the right one.
DEX1_SILENCE = ["dex1_base_link",
                "dex1_finger_link_1", "dex1_finger_1_body", "dex1_finger_1_pad",
                "dex1_finger_link_2", "dex1_finger_2_body", "dex1_finger_2_pad"]

# 12 slabs with 2 mm of overlap is the sweep's best point: 1.98x the true
# volume, 0.00 mm of over-reach, and the taught grasp still 61.6 mm clear.
MOUNT_SLICES = 12
MOUNT_OVERLAP_M = 0.002   # adjacent slabs share this much, so they have no seam
MOUNT_SAMPLES = 400_000   # surface points the slab hulls are built from

JOINT_ORDER = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
               "wrist_roll", "wrist_pitch", "wrist_yaw")
ARM_JOINTS = [f"right_{j}_joint" for j in JOINT_ORDER]

# Left arm q -> the same pose on the right arm. Same array the VS runner uses.
MIRROR = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0])

# Which bodies the hand must not hit. Copied from
# teleop/tibial_base_plate_pick_place_VS.py rather than imported, because that
# module imports unitree_sdk2py and zmq at the top and so cannot be loaded off
# the robot. If the runner's lists ever change, selfcheck() says so.
TORSO_BODIES = ["pelvis", "waist_yaw_link", "waist_roll_link", "torso_link",
                "head_link"]
LEG_BODIES = [f"{s}_{b}" for s in ("left", "right")
              for b in ("hip_pitch_link", "hip_roll_link", "hip_yaw_link",
                        "knee_link")]


# --- small helpers ------------------------------------------------------------

def pose(pos, mat):
    T = np.eye(4)
    T[:3, :3] = np.asarray(mat, float).reshape(3, 3)
    T[:3, 3] = np.asarray(pos, float)
    return T


def quat_wxyz(Rm):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(Rm, float).flatten())
    return q


def fmt(v):
    return " ".join(f"{x:.9g}" for x in np.asarray(v, float).ravel())


def lift(R, t=(0.0, 0.0, 0.0)):
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, float)
    T[:3, 3] = np.asarray(t, float)
    return T


def axis_angle_matrix(rotvec):
    """Rodrigues: a rotation vector (axis * angle, radians) as a matrix."""
    v = np.asarray(rotvec, float)
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    k = v / a
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(a) * K + (1.0 - np.cos(a)) * (K @ K)


def look_at(eye, target, roll_deg=0.0, up=(0.0, 0.0, 1.0)):
    """
    A camera at `eye` looking at `target`, in the OPENCV optical convention
    (+Z forward, +X right, +Y down), optionally rolled about its own axis.

    `up` only resolves the roll: it is projected out of the view direction, so
    it may be any vector not parallel to it. Straight down the world vertical
    is the one case this cannot resolve, and it falls back to +X there.
    """
    eye = np.asarray(eye, float)
    z = np.asarray(target, float) - eye
    n = float(np.linalg.norm(z))
    if n < 1e-9:
        raise ValueError("look_at: the camera is at the target")
    z = z / n
    u = np.asarray(up, float)
    x = np.cross(z, u)
    if float(np.linalg.norm(x)) < 1e-6:          # looking along `up`
        x = np.cross(z, np.array([1.0, 0.0, 0.0]))
    x = x / float(np.linalg.norm(x))
    y = np.cross(z, x)
    if roll_deg:
        a = np.radians(roll_deg)
        x, y = np.cos(a) * x + np.sin(a) * y, -np.sin(a) * x + np.cos(a) * y
    T = np.eye(4)
    T[:3, :3] = np.c_[x, y, z]
    T[:3, 3] = eye
    return T


def project(P_cam, w=CAM_W, h=CAM_H, fovy_deg=D405_FOVY_DEG):
    """Pinhole projection, MuJoCo's convention: the vertical FOV sets both f."""
    f = (h / 2.0) / np.tan(np.radians(fovy_deg) / 2.0)
    z = np.asarray(P_cam, float)[:, 2]
    return np.c_[f * P_cam[:, 0] / z + w / 2.0, f * P_cam[:, 1] / z + h / 2.0], z


_HULL_CACHE = {}


def hull_vertices(ply=None):
    """
    The plate's CONVEX HULL vertices -- 500 of them against the mesh's 27032.

    Exact for framing, not an approximation: projection is linear, so the hull's
    projected outline IS the mesh's, and the two share their extreme points
    (checked: the hull's bounding box equals the mesh's). The search projects
    these tens of thousands of times, so 54x matters.
    """
    import trimesh
    key = str(ply or PLATE_PLY)
    if key not in _HULL_CACHE:
        mesh = trimesh.load(key, force="mesh")
        _HULL_CACHE[key] = np.asarray(mesh.convex_hull.vertices, float)
    return _HULL_CACHE[key]


def framing(T_cam_obj, verts=None, w=CAM_W, h=CAM_H, fovy_deg=D405_FOVY_DEG):
    """
    How an object sits in a camera frame: range, pixel box, edge margin.

    margin_px is the distance from the object's outline to the NEAREST frame
    edge, negative when it is clipped -- so one number says both whether it is
    in shot and how much room there is to spare.
    """
    verts = hull_vertices() if verts is None else verts
    T = np.asarray(T_cam_obj, float)
    P = (T[:3, :3] @ np.asarray(verts, float).T).T + T[:3, 3]
    if P[:, 2].min() <= 1e-6:
        return {"visible": False, "reason": "behind the camera", "margin_px": -1e9,
                "z_min": float(P[:, 2].min()), "z_max": float(P[:, 2].max())}
    uv, z = project(P, w, h, fovy_deg)
    u0, v0 = uv.min(axis=0)
    u1, v1 = uv.max(axis=0)
    margin = float(min(u0, w - u1, v0, h - v1))
    return {"visible": margin > 0.0, "u": (float(u0), float(u1)),
            "v": (float(v0), float(v1)), "margin_px": margin,
            "z_min": float(z.min()), "z_max": float(z.max()),
            "span_px": (float(u1 - u0), float(v1 - v0)),
            "reason": "" if margin > 0 else "clipped by the frame edge"}


def collidable(model, geoms):
    return [g for g in geoms if model.geom_contype[g] or model.geom_conaffinity[g]]


def subtree_geoms(model, root_name):
    """Every colliding geom at or below a body. Same walk as the VS runner's."""
    root = model.body(root_name).id
    out = []
    for g in range(model.ngeom):
        b = model.geom_bodyid[g]
        while b not in (0, root):
            b = model.body_parentid[b]
        if b == root:
            out.append(g)
    return collidable(model, out)


def body_geoms(model, body_names):
    ids = {model.body(n).id for n in body_names}
    return collidable(model, [g for g in range(model.ngeom)
                              if model.geom_bodyid[g] in ids])


T_MJ_URDF = lift(R_MJ_URDF)      # URDF dex1 frame -> MuJoCo dex1 frame


# --- the two frames the approach needs ---------------------------------------

def T_dex1_cam(sensor_dx=None):
    """
    The camera's optical frame (OpenCV: +Z forward, +X right, +Y down) in the
    MuJoCo right_dex1_base_link frame. No TCP offset -- see the docstring.
    """
    return T_MJ_URDF @ mount.hand_cam_T_dex1(sensor_dx=sensor_dx)


def T_site_dex1(model, arm="right"):
    """The MuJoCo dex1 base link's frame in the arm's TCP SITE frame."""
    s = model.site(f"{arm}_tcp")
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, np.asarray(s.quat, float))
    return np.linalg.inv(pose(s.pos, mat))


def T_site_cam(model, arm="right", sensor_dx=None):
    """
    The camera's optical frame in the TCP SITE frame -- the hand-eye to use when
    the thing being commanded is the mink FrameTask on that site.

    This is NOT hand_cam_mount.T_tcp_cam(): that is referenced to a TCP 16.55 mm
    closer in. The difference is a pure translation along the gripper axis, so it
    never shows up as a rotation and is easy to miss.
    """
    return T_site_dex1(model, arm) @ T_dex1_cam(sensor_dx=sensor_dx)


def tcp_site_for_camera(model, T_world_cam, arm="right", sensor_dx=None):
    """The TCP-site pose that puts the camera's optical frame at T_world_cam."""
    return np.asarray(T_world_cam, float) @ np.linalg.inv(
        T_site_cam(model, arm, sensor_dx))


# --- the real gripper's shape, carried over from the URDF ---------------------

def dex1_link_transforms(base_xml=BASE_XML, arm="right", check=True):
    """
    Each URDF Dex1 link's frame, expressed in the MuJoCo body of the same name.

    Measured, not assumed: both models are put at the same configuration and
    their link poses compared RELATIVE TO THE PELVIS (their world frames differ
    -- MuJoCo welds the pelvis at z = 0.793, the URDF has it at 0 -- so comparing
    world poses would fold 793 mm into the answer). Same method as
    payload_model.urdf_dex1_inertials().

    THE FINGER SIGN. MuJoCo's finger 1 slides along -X of the dex1 frame and the
    URDF's along -Y of its own; Rz(+90 deg) maps the URDF's axis onto +X, so the
    two parameterisations run OPPOSITE ways and the correspondence is
    q_urdf = -q_mj. Get that wrong and the transform is no longer constant: it
    drifts 1 mm per mm of jaw travel. With it right the transform is exactly
    constant, which is what `check` verifies across the whole jaw range -- and
    that is what lets one fixed geom pose per link serve every jaw opening.

    (payload_model.urdf_dex1_inertials() leaves the URDF fingers at 0 while
    MuJoCo's sit at -0.0195, so it carries each finger's COM across 19.5 mm out
    of place -- about 0.017 Nm on an 87 g finger. Left alone: that gravity model
    is validated on the robot as it stands.)
    """
    import yourdfpy

    m = mujoco.MjModel.from_xml_path(str(base_xml))
    d = mujoco.MjData(m)
    u = yourdfpy.URDF.load(str(URDF_PATH), build_scene_graph=True, load_meshes=False)
    names = [f"{arm}_{k}" for k in DEX1_COLLISION]
    fingers = [f"{arm}_dex1_finger_joint_{k}" for k in (1, 2)]

    def at(q_finger):
        mujoco.mj_resetDataKeyframe(m, d, 0)
        for j in fingers:
            d.qpos[m.jnt_qposadr[m.joint(j).id]] = q_finger
        mujoco.mj_forward(m, d)
        # The joints the two models share, read straight off MuJoCo. Taken
        # from the models rather than from teleop.g1_real's BODY_JOINTS,
        # which cannot be imported without the robot SDK -- and this file has
        # to run in the cuRobo env, where that SDK is neither present nor
        # wanted.
        cfg = {}
        for j in u.actuated_joint_names:
            try:
                jid = m.joint(j).id
            except KeyError:
                continue
            cfg[j] = float(d.qpos[m.jnt_qposadr[jid]])
        for j in fingers:                      # q_urdf = -q_mj
            cfg[j] = -float(q_finger)
        u.update_cfg(cfg)
        T_pel_mj = pose(d.body("pelvis").xpos, d.body("pelvis").xmat)
        T_pel_ur = u.get_transform("pelvis")
        out = {}
        for n in names:
            A = np.linalg.inv(T_pel_mj) @ pose(d.body(n).xpos, d.body(n).xmat)
            B = np.linalg.inv(T_pel_ur) @ u.get_transform(n)
            out[n] = np.linalg.inv(A) @ B      # URDF link frame -> MuJoCo body
        return out

    lo, hi = (float(x) for x in m.jnt_range[m.joint(fingers[0]).id])
    T = at(0.5 * (lo + hi))
    # 1 um, not 0: both models' forward kinematics run in float and the jaw
    # travels 44.5 mm, so a genuinely wrong sign shows up as tens of MILLIMETRES
    # (1 mm per mm of travel) and cannot hide under this.
    if check:
        worst, where = 0.0, ""
        for q in np.linspace(lo, hi, 7):
            for n, A in at(q).items():
                e = float(np.abs(A - T[n]).max())
                if e > worst:
                    worst, where = e, f"{n} at q={q:+.4f}"
        if worst > 1e-6:
            raise SystemExit(
                f"the URDF->MuJoCo Dex1 transform is not constant across the jaw "
                f"range: {worst*1000:.4f} mm worst ({where}). The finger sign "
                f"convention has changed; re-derive it before trusting this.")
    return T


def mount_surface_points(n_samples=MOUNT_SAMPLES):
    """
    The mount's surface as points, in the URDF dex1 frame. Deterministic.

    The vertices are included as well as the sample, so a sharp corner carrying
    few triangles is never missed by chance.
    """
    import trimesh
    mesh = mount.mount_mesh_dex1()
    S, _ = trimesh.sample.sample_surface(mesh, int(n_samples), seed=0)
    return np.vstack([np.asarray(S, float), np.asarray(mesh.vertices, float)])


def mount_hulls(n_slices=MOUNT_SLICES, overlap=MOUNT_OVERLAP_M,
                n_samples=MOUNT_SAMPLES):
    """
    The camera mount as a few CONVEX HULLS, in the MuJoCo dex1 frame.

    Sliced along the mount's own arm axis (+X of the URDF dex1 frame, which is
    where the arm runs), each slab's surface points hulled. MuJoCo collides
    meshes by their convex hull anyway, so a piece that is ALREADY convex is
    represented exactly -- nothing is lost in the model, and the twelve pieces
    together are only 1.98x the mount's true volume against the single hull's
    8.17x.

    WHY NOT BOXES. The obvious decomposition is a bounding box per slab, and it
    is much worse than it looks. Measured against the real surface, slab boxes
    stick out 28.0 mm past the mount at their worst -- and slicing finer does
    not help at all, because the error is in the CROSS-SECTION, not along the
    slice axis: the clamp is a C around the gripper's neck, and no axis-aligned
    box fits a C. Slab hulls over-reach by 0.00 mm. On a blind move with a
    20-30 mm error budget, 28 mm of phantom geometry is the difference between
    a planner that works and one that refuses every pose near the table.

    THE OVERLAP IS NOT PADDING. Abutting slabs leave a hairline seam -- the two
    hulls meet exactly on the boundary plane, so a surface point sitting on it
    is a hair outside both. 2 mm of shared material removes the seam instead of
    inflating the geometry to hide it: worst point 16 um outside, over-reach
    still 0.00 mm. Padding would have cost real clearance everywhere to fix a
    problem that exists in one plane.

    Returns a list of trimesh meshes, already rotated into MuJoCo's dex1 frame.
    """
    import trimesh
    PTS = mount_surface_points(n_samples)
    n = int(n_slices)
    edges = np.linspace(PTS[:, 0].min(), PTS[:, 0].max(), n + 1)
    out = []
    for i in range(n):
        P = PTS[(PTS[:, 0] >= edges[i] - overlap) & (PTS[:, 0] <= edges[i + 1] + overlap)]
        if len(P) < 4:          # a genuinely empty slab has nothing to hull
            continue
        h = trimesh.Trimesh(vertices=(R_MJ_URDF @ P.T).T).convex_hull
        out.append(h)
    return out


def outside_by(hull, P, chunk=20000):
    """
    How far each point lies OUTSIDE a convex hull, 0 meaning inside.

    Exact and fast, by the hull's own half-space inequalities. trimesh's
    signed_distance would do it too and takes minutes on a few hundred thousand
    points, which is enough to make the check get skipped.
    """
    N = np.asarray(hull.face_normals, float)
    d = np.einsum("ij,ij->i", N, np.asarray(hull.triangles, float)[:, 0, :])
    P = np.asarray(P, float)
    out = np.empty(len(P))
    for s in range(0, len(P), chunk):
        out[s:s + chunk] = np.maximum((P[s:s + chunk] @ N.T - d).max(axis=1), 0.0)
    return out


# --- XML surgery --------------------------------------------------------------

def _asset(root):
    a = root.find("asset")
    if a is None:
        a = ET.SubElement(root, "asset")
    return a


def add_mesh(root, name, path):
    """Register a mesh by ABSOLUTE path, so the model's own meshdir is bypassed."""
    if root.find(f".//mesh[@name='{name}']") is None:
        ET.SubElement(_asset(root), "mesh", {"name": name, "file": str(path)})
    return name


def silence_collisions(root, body_name, ghost_alpha=None):
    """
    Make a body's own geoms collide with nothing.

    With ghost_alpha they stay drawn, faintly. That is worth doing for the
    gripper: seeing the part the XML ships GHOSTED behind the part the robot
    really has is the quickest way to notice if someone swaps the model back.
    """
    b = root.find(f".//body[@name='{body_name}']")
    if b is None:
        raise SystemExit(f"{body_name} not found in the model")
    for g in b.findall("geom"):
        g.set("contype", "0")
        g.set("conaffinity", "0")
        if ghost_alpha is not None:
            rgba = (g.get("rgba") or "0.7 0.7 0.7 1").split()
            g.set("rgba", " ".join(rgba[:3] + [str(ghost_alpha)]))


def assign_world_group(root, robot_root="pelvis", group=GROUP_WORLD):
    """
    Put everything that is NOT the robot into GROUP_WORLD.

    Done by the kinematic tree, not by a list of names: the robot is the
    `pelvis` subtree, so every other body under <worldbody>, and every bare
    <geom> directly on <worldbody>, is world. That generality is the point --
    a named list would have missed the FLOOR, which ships as a bare worldbody
    geom in group 0 and was therefore being rendered as part of the robot and
    masked out of the obstacle set. 199584 pixels of "robot" at a pose where
    the arm is out of frame is what gave that away.

    Returns how many geoms were moved.
    """
    world = root.find("worldbody")
    n = 0
    for g in world.findall("geom"):
        g.set("group", str(group))
        n += 1
    for b in world.findall("body"):
        if b.get("name") == robot_root:
            continue
        for g in b.iter("geom"):
            g.set("group", str(group))
            n += 1
    return n


def hide_body(root, body_name):
    """Make a body invisible AND non-colliding -- for the cube this model ships."""
    b = root.find(f".//body[@name='{body_name}']")
    if b is None:
        return
    for g in b.iter("geom"):
        g.set("rgba", "0 0 0 0")
        g.set("contype", "0")
        g.set("conaffinity", "0")


def patch_gripper(root, arm="right", base_xml=BASE_XML, mount_rgba="0.95 0.45 0.1 0.30",
                  jaw_rgba="0.72 0.76 0.84 1", ghost_alpha=0.10,
                  n_slices=MOUNT_SLICES, overlap=MOUNT_OVERLAP_M, transforms=None):
    """
    Give the model the gripper and the mount it really has, for collision only.

    The kinematic tree is NOT touched -- no body is moved, no joint is changed,
    the TCP site stays exactly where it was. That matters more than it sounds:
    the taught pre-grasp, the hand-eye and every number the visual servo uses are
    all referenced to this tree, so changing it would quietly invalidate the
    pick. All that changes is which SHAPES collide.

    Returns the names of the geoms added.
    """
    T = dex1_link_transforms(base_xml, arm) if transforms is None else transforms
    for b in DEX1_SILENCE:
        silence_collisions(root, f"{arm}_{b}", ghost_alpha)

    # GROUP 1, not group 4. These meshes are the gripper this robot HAS, so they
    # are what should be on screen by default -- including in the wrist camera's
    # feed, which is the window used to judge whether the plate is framed. Only
    # the mount's boxes go in group 4, because a box is a stand-in for a shape
    # rather than the shape itself.
    added = []
    for key, stl in DEX1_COLLISION.items():
        body_name = f"{arm}_{key}"
        body = root.find(f".//body[@name='{body_name}']")
        name = add_mesh(root, f"urdf_{key}", URDF_MESHES / stl)
        A = T[body_name]
        g = f"{body_name}_urdf_col"
        ET.SubElement(body, "geom", {
            "name": g, "type": "mesh", "mesh": name,
            "pos": fmt(A[:3, 3]), "quat": fmt(quat_wxyz(A[:3, :3])),
            "density": "0", "rgba": jaw_rgba, "group": "1",
            "contype": "1", "conaffinity": "1"})
        added.append(g)

    dex1 = root.find(f".//body[@name='{arm}_dex1_base_link']")
    # The mount itself, to look at only: its convex hull contains the grasp, so
    # it must never be allowed to collide. The boxes below are what collides.
    vis = SCENE_DIR / "camera_mount.stl"
    if vis.exists():
        ET.SubElement(dex1, "geom", {
            "type": "mesh", "mesh": add_mesh(root, "camera_mount", vis),
            "pos": fmt(T_MJ_URDF[:3, 3]), "quat": fmt(quat_wxyz(R_MJ_URDF)),
            "density": "0", "rgba": "0.85 0.85 0.88 1", "group": "1",
            "contype": "0", "conaffinity": "0"})
    for i, stl in enumerate(export_mount_hulls(n_slices, overlap)):
        g = f"{arm}_mount_col_{i}"
        ET.SubElement(dex1, "geom", {
            "name": g, "type": "mesh", "mesh": add_mesh(root, f"mount_hull_{i}", stl),
            "pos": fmt(T_MJ_URDF[:3, 3]), "quat": fmt(quat_wxyz(np.eye(3))),
            "density": "0", "rgba": mount_rgba, "group": "4",
            "contype": "1", "conaffinity": "1"})
        added.append(g)
    return added


def add_hand_camera(root, arm="right", sensor_dx=None):
    """
    The D405 on the mount, as a camera in the model.

    Turned 180 deg about X because MuJoCo looks down -Z with +Y up while OpenCV
    looks down +Z with +Y down, so the body carries the OpenCV optical frame and
    the camera element flips into MuJoCo's convention.
    """
    dex1 = root.find(f".//body[@name='{arm}_dex1_base_link']")
    A = T_dex1_cam(sensor_dx=sensor_dx)
    b = ET.SubElement(dex1, "body", {"name": f"{arm}_hand_cam_optical",
                                     "pos": fmt(A[:3, 3]),
                                     "quat": fmt(quat_wxyz(A[:3, :3]))})
    ET.SubElement(b, "camera", {"name": "hand_cam", "quat": "0 1 0 0",
                                "fovy": str(D405_FOVY_DEG),
                                "resolution": f"{CAM_W} {CAM_H}"})
    ET.SubElement(b, "site", {"name": "hand_cam_site", "size": "0.004",
                              "rgba": "1 0 1 0.9"})
    return A


def add_mesh_body(root, parent, name, stl, T, rgba, collide=False,
                  group=GROUP_WORLD):
    """A fixed body carrying one mesh. No joint: it changes no kinematics."""
    p = root.find(f".//body[@name='{parent}']") if parent else root.find("worldbody")
    b = ET.SubElement(p, "body", {"name": name, "pos": fmt(T[:3, 3]),
                                  "quat": fmt(quat_wxyz(T[:3, :3]))})
    ET.SubElement(b, "geom", {
        "name": f"{name}_geom", "type": "mesh",
        "mesh": add_mesh(root, f"vis_{name}", stl), "density": "0", "rgba": rgba,
        "group": str(group),
        "contype": "1" if collide else "0",
        "conaffinity": "1" if collide else "0"})
    return b


def add_boxes(root, boxes, prefix="obstacle", rgba="0.9 0.2 0.2 0.35", collide=True):
    """
    Box geoms in the world, for the obstacles the head camera's depth found.

    One body per box so each can be named and found again. MuJoCo copes with
    hundreds; what limits the count is the IK's QP, which is why
    teleop/approach_ik.py prunes them to the ones near the planned move.
    """
    world = root.find("worldbody")
    names = []
    for i, (c, h) in enumerate(boxes):
        b = ET.SubElement(world, "body", {"name": f"{prefix}_{i}", "pos": fmt(c)})
        n = f"{prefix}_{i}_geom"
        ET.SubElement(b, "geom", {
            "name": n, "type": "box", "size": fmt(h), "density": "0",
            "rgba": rgba, "group": str(GROUP_COLLISION),
            "contype": "1" if collide else "0",
            "conaffinity": "1" if collide else "0"})
        names.append(n)
    return names


# Clutter on the table, so the depth -> obstacle path has something to find that
# is NOT the table and is in no model anywhere. Each prop is placed where it
# tests something -- see the comments. A prop the planner was never told about,
# and must nonetheless avoid, is the only honest test of the pipeline.
#
# Sizes are MuJoCo's: half-extents for a box, (radius, half-length) for a
# cylinder. z is measured up from the TABLE TOP, so the props stay on the table
# if it ever moves.
PROPS = [
    # Tall, and right between the rest pose and the fixture: the arm has to go
    # round or over it, and the 270 mm mount is what will clip it first.
    ("prop_can", "cylinder", (0.033, 0.060), (0.33, -0.30, 0.060), "0.20 0.45 0.75 1"),
    # Low and wide, just past the fixture: easy to clear with the hand, easy to
    # catch with the mount's far end on the way in.
    ("prop_tray", "box", (0.070, 0.045, 0.012), (0.56, -0.12, 0.012), "0.75 0.65 0.25 1"),
    # A block beside the fixture, close enough to matter at the grasp itself.
    ("prop_block", "box", (0.030, 0.030, 0.035), (0.44, 0.02, 0.035), "0.30 0.60 0.35 1"),
    # Tall, far corner: a landmark in the depth image, and a check that the
    # voxel pruning drops things nowhere near the move.
    ("prop_post", "cylinder", (0.022, 0.090), (0.62, 0.30, 0.090), "0.60 0.25 0.55 1"),
]


def add_props(root, table_top_z, props=PROPS, collide=True):
    """Put the clutter on the table, in GROUP_WORLD like the table itself."""
    world = root.find("worldbody")
    names = []
    for name, kind, size, (x, y, dz), rgba in props:
        b = ET.SubElement(world, "body", {"name": name,
                                          "pos": fmt([x, y, table_top_z + dz])})
        n = f"{name}_geom"
        ET.SubElement(b, "geom", {
            "name": n, "type": kind, "size": fmt(size), "density": "0",
            "rgba": rgba, "group": str(GROUP_WORLD),
            "contype": "1" if collide else "0",
            "conaffinity": "1" if collide else "0"})
        names.append(n)
    return names


# --- the pick scene -----------------------------------------------------------

def export_mount_hulls(n_slices=MOUNT_SLICES, overlap=MOUNT_OVERLAP_M,
                       n_samples=MOUNT_SAMPLES):
    """
    Write the mount's slab hulls as STL and return their paths.

    Cached against the parameters AND the mount STL's timestamp, because
    hulling 400k sampled points twelve times takes a few seconds and this is
    called on every scene build. A manifest holds the parameters, so changing
    one rebuilds rather than silently reusing hulls for a different mount.
    """
    import json
    import trimesh
    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    want = {"slices": int(n_slices), "overlap": float(overlap),
            "samples": int(n_samples), "stl_mtime": mount.MOUNT_STL.stat().st_mtime}
    manifest = SCENE_DIR / "mount_hulls.json"
    paths = [SCENE_DIR / f"mount_hull_{i}.stl" for i in range(int(n_slices))]
    if manifest.exists() and all(p.exists() for p in paths):
        try:
            have = json.loads(manifest.read_text())
            if have.get("params") == want:
                return [SCENE_DIR / n for n in have["files"]]
        except Exception:
            pass
    for p in SCENE_DIR.glob("mount_hull_*.stl"):
        p.unlink()
    out = []
    for i, h in enumerate(mount_hulls(n_slices, overlap, n_samples)):
        p = SCENE_DIR / f"mount_hull_{i}.stl"
        h.export(str(p))
        out.append(p)
    manifest.write_text(json.dumps({"params": want, "files": [p.name for p in out]},
                                   indent=1))
    return out


def export_meshes():
    """The PLY assets and the mount STL, as STL where MuJoCo wants STL."""
    import trimesh
    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    for src, name in ((PLATE_PLY, "tibial_plate"), (FIXTURE_PLY, "tibial_fixture")):
        out = SCENE_DIR / f"{name}.stl"
        if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
            trimesh.load(str(src), force="mesh").export(str(out))
    out = SCENE_DIR / "camera_mount.stl"
    if not out.exists() or out.stat().st_mtime < mount.MOUNT_STL.stat().st_mtime:
        mount.mount_mesh_dex1().export(str(out))
    return SCENE_DIR


def table_top(model):
    return float(model.body("table").pos[2] + model.geom("table").size[2])


def rest_arm_q(model, arm="right"):
    """
    The arm hanging at the robot's side -- where a blind approach starts.

    Taken from the model rather than written down: it is the LEFT arm's pose in
    the home keyframe, mirrored. The home keyframe already has the left arm at
    rest and the right arm up in a working pose, so this is the one the robot
    is actually built to park at, and it needs no new numbers.

    It puts the right TCP at about (60, -279, 577) mm -- out to the side and
    163 mm BELOW the table top, so the approach genuinely has to come up and
    over the table edge with a 270 mm camera mount on the end of the arm. That
    is the move worth planning; starting from the home keyframe, with the hand
    already above the table next to the fixture, would not test anything.
    """
    d = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, d, 0)
    other = "left" if arm == "right" else "right"
    q = np.array([d.qpos[model.jnt_qposadr[model.joint(f"{other}_{j}_joint").id]]
                  for j in JOINT_ORDER])
    return MIRROR * q


def set_arm_q(model, data, q, arm="right"):
    for j, v in zip([f"{arm}_{k}_joint" for k in JOINT_ORDER], np.asarray(q, float)):
        data.qpos[model.jnt_qposadr[model.joint(j).id]] = float(v)
    mujoco.mj_forward(model, data)


def fixture_pose(model, x, y, yaw_deg):
    """
    The fixture standing on the table at (x, y), turned about the vertical.

    Its mesh runs from -42 to -22 mm in z, so its CAD origin sits 42 mm above
    whatever it stands on. The hole's mouth is then at the fixture's own top
    face -- T_hole is at z = -22.000 mm, which IS that face.
    """
    import trimesh
    z0 = -float(trimesh.load(str(FIXTURE_PLY), force="mesh").bounds[0][2])
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return pose([x, y, table_top(model) + z0],
                [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def build(out=None, arm="right", fixture_xy=(0.42, -0.16), fixture_yaw=-90.0,
          base_xml=BASE_XML, with_plate=True, props=PROPS, boxes=()):
    """
    Write the approach scene and return (path, frames).

    Contents: the robot with its real gripper shape and its camera mount, the
    D405 on that mount, the head camera the model already had, the table it
    already had, the fixture on that table, the plate SEATED in the fixture --
    which, as the docstring says, means the plate's body pose IS the fixture's
    -- and the props, which are clutter the planner is never told about and must
    find for itself in the depth image.

    Everything in the world goes in GROUP_WORLD, and the table is moved there
    too. That is not cosmetic: rendering GROUP_ROBOT alone gives the robot's own
    depth, which is how the robot gets masked out of the head camera's view of
    the scene. Without it the arm appears in its own obstacle set.

    All of it is fixed bodies. This scene is for planning and looking, and a
    free joint would only let things drift while the solver thinks.
    """
    export_meshes()
    tree = ET.parse(base_xml)
    root = tree.getroot()

    # Both of these would otherwise render into the head camera's depth as
    # objects that are not there: the cube is the other runner's, and
    # tcp_target is the teleop marker -- a sphere and three axis capsules
    # parked ON THE TABLE, which would become a phantom obstacle.
    hide_body(root, "cube")
    hide_body(root, "tcp_target")
    assign_world_group(root)
    patch_gripper(root, arm, base_xml)
    T_dex1_optical = add_hand_camera(root, arm)

    m0 = mujoco.MjModel.from_xml_path(str(base_xml))
    top = table_top(m0)
    T_world_fix = fixture_pose(m0, *fixture_xy, fixture_yaw)
    add_mesh_body(root, None, "tibial_fixture", SCENE_DIR / "tibial_fixture.stl",
                  T_world_fix, "0.10 0.10 0.12 1", collide=True)
    if with_plate:
        # Seated: the plate's frame and the fixture's frame are the same frame.
        add_mesh_body(root, None, "tibial_plate", SCENE_DIR / "tibial_plate.stl",
                      T_world_fix, "0.72 0.76 0.80 1", collide=True)
    prop_geoms = add_props(root, top, props) if props else []
    # The obstacles the planner was given, drawn where it thinks they are, so
    # what it avoided can be compared against what is really there. They do not
    # COLLIDE in this scene -- the real objects already do, and counting both
    # would report contact twice.
    box_geoms = add_boxes(root, boxes, collide=False) if len(boxes) else []

    path = Path(out) if out else SCENE_DIR / "scene.xml"
    path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(path, encoding="unicode")

    T_fix_hole = np.load(POCKET_NPZ)["T_hole"]
    return path, {"T_world_fixture": T_world_fix,
                  "T_world_plate": T_world_fix,
                  "T_world_hole": T_world_fix @ T_fix_hole,
                  "T_dex1_cam": T_dex1_optical,
                  "table_top": top,
                  "prop_geoms": prop_geoms,
                  "box_geoms": box_geoms}



# ===========================================================================
# DEPTH -> OBSTACLES, AND WHERE THE CAMERA CAN SEE FROM
#
# None of this depends on which solver is used, so it lives here rather than
# beside one. It was written for the mink version and is used unchanged by the
# cuRobo one -- that is the point: when the two are compared, only the solver
# differs.
# ===========================================================================
VOXEL_M = 0.025              # obstacle box edge; 25 mm, per the agreed design
PRUNE_RADIUS_M = 0.36        # keep voxels this far from the planned straight line
MAX_BOXES = 90               # ...and at most this many, nearest to it first
PLATE_CARVE_M = 0.075        # sphere around the plate's pose that is not an obstacle
ROBOT_DEPTH_TOL_M = 0.02     # a pixel this close to the robot's own depth IS the robot

# --- depth -> points ----------------------------------------------------------

def intrinsics(fovy_deg, w, h):
    """MuJoCo's pinhole: the vertical FOV sets both focal lengths."""
    f = (h / 2.0) / np.tan(np.radians(fovy_deg) / 2.0)
    return np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])


def camera_pose(model, data, camera):
    """
    The camera's OPENCV optical frame in the world (+Z forward, +X right, +Y
    down). MuJoCo's own camera frame looks down -Z with +Y up, so it is turned
    180 deg about X.
    """
    cid = model.camera(camera).id
    T = pose(data.cam_xpos[cid], data.cam_xmat[cid].reshape(3, 3))
    return T @ lift(np.diag([1.0, -1.0, -1.0]))


def render_depth(model, data, camera, w=CAM_W, h=CAM_H, groups=None,
                 renderer=None):
    """
    A depth image from one camera. `groups` restricts which render groups are
    drawn, which is how the robot's own depth is taken (GROUP_ROBOT alone).

    MuJoCo returns depth along the camera's viewing axis -- the z coordinate,
    not the ray length -- which is what back_project assumes. selfcheck()
    verifies that end to end by back-projecting the table and measuring how flat
    the result is.
    """
    own = renderer is None
    r = mujoco.Renderer(model, height=h, width=w) if own else renderer
    try:
        r.enable_depth_rendering()
        if groups is not None:
            for g in range(len(r._scene_option.geomgroup)):
                r._scene_option.geomgroup[g] = 1 if g in groups else 0
        r.update_scene(data, camera=camera)
        return r.render().copy()
    finally:
        if own:
            r.close()


def back_project(depth, K, T_world_cam, z_range=(0.05, 3.0), stride=1):
    """Depth image -> world points. Pixels outside z_range are dropped."""
    depth = np.asarray(depth, float)
    h, w = depth.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    d = depth[::stride, ::stride]
    ok = (d > z_range[0]) & (d < z_range[1]) & np.isfinite(d)
    if not ok.any():
        return np.zeros((0, 3))
    u, v, d = u[ok].astype(float), v[ok].astype(float), d[ok]
    x = (u - K[0, 2]) * d / K[0, 0]
    y = (v - K[1, 2]) * d / K[1, 1]
    P = np.stack([x, y, d], axis=1)
    return (np.asarray(T_world_cam)[:3, :3] @ P.T).T + np.asarray(T_world_cam)[:3, 3]


def scene_points(model, data, camera=HEAD_CAM, w=CAM_W, h=CAM_H,
                 fovy_deg=None, z_range=(0.05, 3.0), stride=2,
                 robot_tol=ROBOT_DEPTH_TOL_M):
    """
    World points the head camera sees, WITH THE ROBOT REMOVED.

    Two renders: the whole scene, and the robot alone. A pixel whose measured
    range matches the robot's own range is the robot, and goes. On the real
    robot the second render comes from the model at the measured joint angles
    instead of from the simulator, and nothing else changes.

    Returns (points, stats).
    """
    cid = model.camera(camera).id
    fovy = float(model.cam_fovy[cid]) if fovy_deg is None else float(fovy_deg)
    K = intrinsics(fovy, w, h)
    T = camera_pose(model, data, camera)
    full = render_depth(model, data, camera, w, h, groups=None)
    own = render_depth(model, data, camera, w, h, groups=set(GROUP_ROBOT))
    # A pixel showing nothing is returned at the far clip, so "the robot is
    # nearer than the scene" has to mean a REAL robot pixel, not empty space.
    is_robot = np.isfinite(own) & (own < z_range[1]) & (np.abs(full - own) <= robot_tol)
    kept = np.where(is_robot, 0.0, full)
    P = back_project(kept, K, T, z_range, stride)
    return P, {"camera": camera, "fovy_deg": fovy, "K": K, "T_world_cam": T,
               "robot_px": int(is_robot.sum()), "px": int(full.size),
               "points": int(len(P))}


# --- points -> obstacle boxes -------------------------------------------------

def voxelize(P, voxel=VOXEL_M):
    """Unique voxel centres on a grid of this pitch."""
    if len(P) == 0:
        return np.zeros((0, 3))
    idx = np.unique(np.floor(np.asarray(P, float) / voxel).astype(np.int64), axis=0)
    return (idx + 0.5) * voxel


def segment_distance(P, a, b):
    """Distance from each point to the segment ab."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    L2 = float(ab @ ab)
    t = np.zeros(len(P)) if L2 < 1e-12 else np.clip((P - a) @ ab / L2, 0.0, 1.0)
    return np.linalg.norm(P - (a + t[:, None] * ab[None, :]), axis=1)

def ray_extrude(P, cam_xyz, length=0.30, step=None, voxel=VOXEL_M):
    """
    Carry every measured point AWAY FROM THE CAMERA along its own ray, so the
    volume a surface hides becomes occupied instead of empty.

    A depth camera measures the FIRST surface along each ray. Everything beyond
    it is not empty, it is UNSEEN, and the only safe reading of unseen is
    solid. Without this the obstacle model is a shell with two kinds of hole:

      THE INSIDE OF THINGS. The tabletop came back as one voxel layer at
      z = 738 mm while the real slab is 700 to 740, so the arm flew under the
      crust through the table's own body -- the gripper finger ended up 8.5 mm
      inside it on a route the planner called clear.

      SHADOWS. Measured on one trial scene: 403 of the 648 cells of the table's
      footprint had no obstacle column at all, and each prop hid 16 to 40 of
      them behind itself. Extruding straight DOWN cannot fix those, because a
      shadowed cell has no surface to extrude down from. Extruding along the
      ray fills them from the surface that casts the shadow.

    `length` is how far behind each surface to fill. It only has to exceed the
    thickness of what the robot could otherwise slip inside.
    """
    P = np.asarray(P, float)
    if len(P) == 0:
        return P
    step = float(voxel) * 0.5 if step is None else float(step)
    d = P - np.asarray(cam_xyz, float)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    ts = np.arange(step, float(length) + 1e-9, step)
    return np.concatenate([P] + [P + t * d for t in ts], axis=0)


def _extrude_columns(C, voxel, floor_z):
    """
    Turn a surface crust into solid matter: one tall box per occupied column,
    reaching from the highest voxel in it down to floor_z.

    WHY THIS IS NOT OPTIONAL. A depth camera sees SURFACES. Voxelising its
    cloud gives a single layer where the table top is -- measured, one layer at
    z = 738 mm spanning 725 to 750 -- while the real table slab is 700 to 740.
    The band from 700 to 725 is then EMPTY as far as the planner knows, and the
    arm flies under the crust through the table's own body. That is exactly
    what happened: the gripper finger came out 8.5 mm inside the tabletop on a
    route cuRobo called collision-free, and it was right about the scene it had
    been given.

    What is behind a surface along the camera ray is UNOBSERVED, not empty, and
    the safe reading of unobserved is occupied. Extruding down to the floor
    says so.

    It also costs less than filling each column with voxels: one box per column
    instead of one per cell, so the obstacle count tracks the scene's FOOTPRINT
    rather than its volume.
    """
    C = np.asarray(C, float)
    # FLOOR, not round. Voxel centres sit at exactly (index + 0.5) * voxel, so
    # centre/voxel is always a half-integer -- and numpy rounds halves to EVEN,
    # which merges adjacent columns in pairs and quarters the count. That is
    # what hid 62% of the table from the planner: the cloud covered 638 of the
    # table's 648 cells, and only ~250 columns came out the other side.
    key = np.floor(C[:, :2] / voxel + 1e-9).astype(np.int64)
    out = []
    order = np.lexsort((key[:, 1], key[:, 0]))
    ks, cs = key[order], C[order]
    starts = np.flatnonzero(np.r_[True, (np.diff(ks, axis=0) != 0).any(axis=1)])
    for a, b in zip(starts, np.r_[starts[1:], len(ks)]):
        col = cs[a:b]
        top = col[:, 2].max() + voxel / 2.0
        base = min(float(floor_z), top - voxel)
        out.append((np.array([col[0, 0], col[0, 1], 0.5 * (top + base)]),
                    np.array([voxel / 2.0, voxel / 2.0, 0.5 * (top - base)])))
    return out


def obstacle_boxes(P, voxel=VOXEL_M, keep_near=None, radius=PRUNE_RADIUS_M,
                   max_boxes=MAX_BOXES, exclude=(), floor_z=None,
                   extrude_to=None):
    """
    World points -> [(centre, half_extent), ...] for add_boxes.

    exclude is a list of (centre, radius) spheres carved out -- the plate being
    approached goes here, or the planner would refuse every pose that can see
    it. keep_near=(start, goal) prunes to voxels within `radius` of that line,
    and max_boxes caps the count; BOTH DEFAULT TO OFF for cuRobo, which has no
    per-obstacle cost worth pruning for. They were needed for mink, where every
    obstacle became a row in a QP, and leaving them on cost the planner the
    table edges and most of the props.

    extrude_to turns each column into one solid box reaching down to that z --
    see _extrude_columns(), and do not turn it off.

    Returns (boxes, stats). The stats say what each stage dropped, because "the
    planner ignored the prop" and "the prop was pruned away" look identical
    from outside and are different bugs.
    """
    n0 = len(P)
    C = voxelize(P, voxel)
    n_vox = len(C)
    if floor_z is not None and len(C):
        C = C[C[:, 2] > floor_z]
    n_floor = len(C)
    for centre, r in exclude:
        if len(C):
            C = C[np.linalg.norm(C - np.asarray(centre, float), axis=1) > r]
    n_carve = len(C)
    d = None
    if keep_near is not None and len(C):
        d = segment_distance(C, *keep_near)
        C, d = C[d <= radius], d[d <= radius]
    n_near = len(C)
    if max_boxes is not None and len(C) > max_boxes:
        order = np.argsort(d if d is not None else np.linalg.norm(C, axis=1))
        C = C[order[:max_boxes]]
    if extrude_to is not None and len(C):
        boxes = _extrude_columns(C, voxel, float(extrude_to))
    else:
        half = np.full(3, voxel / 2.0)
        boxes = [(c, half) for c in C]
    return (boxes,
            {"points": n0, "voxels": n_vox, "after_floor": n_floor,
             "after_carve": n_carve, "after_prune": n_near, "boxes": len(boxes),
             "voxel_m": voxel, "extruded": extrude_to is not None})


# --- where to stand: the viewing region --------------------------------------
#
# The pose is chosen on ONE criterion -- can the wrist camera see the plate from
# it -- because of what the servo is. Once the plate is in shot the servo drives
# the camera onto the taught goal and the grasp follows; what it needs handed to
# it is a view, not a particular standoff. So the candidates are parameterised in
# the PLATE's frame (how far away, from which direction, rolled how far) rather
# than as offsets from the taught pre-grasp, and whether the arm can hold the
# camera there is left for the IK to answer.
#
# WHAT MAKES A POSE BAD IS NOT BEING OUT OF SHOT, IT IS BEING NEARLY OUT
# The arm arrives with 20-30 mm of error, and the plate's pose came from the head
# camera with error of its own. A pose that frames the plate exactly, and loses
# it when the plate turns out to be 25 mm from where it was thought to be, is
# worse than useless: it fails after the blind move has already happened. So
# every candidate is scored on its WORST perturbed case, not its nominal one --
# the plate displaced by the full error budget in each direction and turned by
# it, and still required to be fully in shot and in range.

ERR_POS_M = 0.030            # the operator's stated blind-move error, worst case
ERR_ROT_DEG = 5.0
# A GATE, not a goal. The requirement is "the camera can see the plate", full
# stop -- not centred, not square on, not at any particular range inside the
# limit. This is only here so that "visible" survives the blind move's own
# error: the plate's outline must still be this far inside the frame when the
# plate turns out to be 30 mm and 5 deg from where the head camera said.
# Nothing is scored on it.
MARGIN_PX = 40.0
# Camera to plate. The far limit is the D405's and is the operator's hard
# number; it is applied to the WORST perturbed case, so a chosen pose is inside
# 50 cm even when the plate is not where it was thought to be.
RANGE_M = (0.150, 0.500)
# Just under what a 40 mm request delivers (38 mm, measured), so a pose is never
# thrown away for the solver's own small undershoot. It has to clear the blind
# move's own 20-30 mm of error, which is the whole reason MIN_DIST_M is 40 and
# not 20.
MIN_CLEARANCE_M = 0.030


def perturbations(err_pos=ERR_POS_M, err_rot_deg=ERR_ROT_DEG):
    """
    World-frame displacements standing for "the plate is not where we thought".

    The six axis directions at the full error, the eight box corners at
    err/sqrt(3) (the same distance, in the diagonal directions), and a rotation
    each way about each axis. Twenty-one cases including the nominal one -- few
    enough to run on every candidate, and they bracket the error ball.
    """
    out = [np.eye(4)]
    e = float(err_pos)
    for ax in range(3):
        for s in (+1.0, -1.0):
            T = np.eye(4)
            T[ax, 3] = s * e
            out.append(T)
    d = e / np.sqrt(3.0)
    for sx in (+1.0, -1.0):
        for sy in (+1.0, -1.0):
            for sz in (+1.0, -1.0):
                T = np.eye(4)
                T[:3, 3] = (sx * d, sy * d, sz * d)
                out.append(T)
    a = np.radians(float(err_rot_deg))
    for ax in range(3):
        for s in (+1.0, -1.0):
            v = np.zeros(3)
            v[ax] = s * a
            T = np.eye(4)
            T[:3, :3] = axis_angle_matrix(v)
            out.append(T)
    return out



def half_fov_rad(margin_px=MARGIN_PX, h=CAM_H, fovy_deg=D405_FOVY_DEG):
    """
    The half-angle a point may sit at from the optical axis and still be in
    shot AT ANY ROLL, with margin_px to spare.

    The frame is 848 x 480, so what survives an arbitrary roll is the circle
    inscribed in its SHORT side. Anything inside that cone is in the image
    however the camera is turned about its own axis.
    """
    f = (h / 2.0) / np.tan(np.radians(fovy_deg) / 2.0)
    return float(np.arctan(max(h / 2.0 - margin_px, 1.0) / f))


def view_quality(eye, T_world_plate, perturb, margin_px=MARGIN_PX, rng=RANGE_M,
                 aim=None):
    """
    Can the camera standing at `eye` and aimed at the plate SEE it -- whatever
    roll the arm happens to pick -- over the whole error ball?

    ROLL-INVARIANT ON PURPOSE. The pose is reached with mink's LookAtTask,
    which fixes where the camera looks and deliberately leaves the roll free
    for the arm to use (that freedom is worth 3-13x the reachable poses). A
    gate that assumed a roll would then be testing a pose the solver is not
    obliged to produce. So instead of projecting into the rectangle, this asks
    for every point of the plate to lie inside the CONE that is in shot at any
    roll -- the circle inscribed in the frame's short side. Pass this and the
    plate is in the image no matter how the wrist ends up turned.

    The range test needs no such care: how far the plate is from the camera
    does not depend on the roll at all.

    Perturbations turn the plate ABOUT ITS OWN CENTRE, so a rotation is not
    also counted as a translation.
    """
    verts = hull_vertices()
    eye = np.asarray(eye, float)
    T0 = np.asarray(T_world_plate, float)
    centre = T0[:3, 3] if aim is None else np.asarray(aim, float)
    to_c, back = np.eye(4), np.eye(4)
    to_c[:3, 3], back[:3, 3] = -T0[:3, 3], T0[:3, 3]
    cone = half_fov_rad(margin_px)
    worst_ang, worst_near, worst_far = 0.0, np.inf, -np.inf
    for D in perturb:
        T_plate = back @ D @ to_c @ T0
        P = (T_plate[:3, :3] @ verts.T).T + T_plate[:3, 3] - eye
        d = np.linalg.norm(P, axis=1)
        # Angle of each point from the gaze direction (eye -> the aim point).
        g = centre - eye
        g = g / max(float(np.linalg.norm(g)), 1e-9)
        cos = np.clip((P @ g) / np.maximum(d, 1e-9), -1.0, 1.0)
        worst_ang = max(worst_ang, float(np.arccos(cos).max()))
        worst_near = min(worst_near, float(d.min()))
        worst_far = max(worst_far, float(d.max()))
    return {"angle_deg": float(np.degrees(worst_ang)),
            "cone_deg": float(np.degrees(cone)),
            "margin_deg": float(np.degrees(cone - worst_ang)),
            "z_min": worst_near, "z_max": worst_far,
            "ok": bool(worst_ang <= cone and worst_near >= rng[0]
                       and worst_far <= rng[1])}


def candidate_cameras(T_world_plate, ranges, azimuths_deg, elevations_deg,
                      rolls_deg=(0.0,), aim=(0.0, 0.0, 0.0)):
    """
    Camera poses on a sphere around the plate, all looking at it.

    Azimuth is measured in the WORLD about the plate's centre (0 = towards +X,
    i.e. straight out in front of the robot) and elevation above the horizontal,
    so the grid means the same thing however the plate itself is turned -- the
    arm's reach is a world-frame fact, not a plate-frame one.
    """
    centre = np.asarray(T_world_plate, float)[:3, 3] + np.asarray(aim, float)
    out = []
    for r in ranges:
        for az in azimuths_deg:
            for el in elevations_deg:
                ca, sa = np.cos(np.radians(az)), np.sin(np.radians(az))
                ce, se = np.cos(np.radians(el)), np.sin(np.radians(el))
                eye = centre + r * np.array([ce * ca, ce * sa, se])
                for roll in rolls_deg:
                    out.append(((r, az, el, roll),
                                look_at(eye, centre, roll)))
    return out



# --- checks -------------------------------------------------------------------

def selfcheck():
    """
    Re-derive every claim the docstring makes and fail if the files stop agreeing.

    This is the file's whole defence. Everything here is a reading of meshes and
    models that someone may replace, and a blind move planned against a stale
    reading is exactly the failure this is meant to prevent.
    """
    import trimesh
    from teleop import goals

    ok = True

    def say(good, label, detail=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"  [{'ok ' if good else 'FAIL'}] {label}" + (f"   {detail}" if detail else ""))

    print("=== frames ===")
    m = mujoco.MjModel.from_xml_path(str(BASE_XML))
    A = T_site_cam(m)
    B = mount.T_tcp_cam()
    d = float(np.linalg.norm(A[:3, 3] - B[:3, 3]))
    dR = float(np.abs(A[:3, :3] - B[:3, :3]).max())
    say(abs(d - 0.01655) < 1e-5 and dR < 1e-12,
        "T_site_cam vs hand_cam_mount.T_tcp_cam is a pure 16.55 mm translation",
        f"{d*1000:.2f} mm, rotation {dR:.2e}")
    say(abs(float(m.site("right_tcp").pos[1]) - 0.12005) < 1e-9,
        "the MuJoCo right_tcp site is still at 120.05 mm")
    say(abs(mount.TCP_OFFSET_X - 0.1035) < 1e-9,
        "hand_cam_mount.TCP_OFFSET_X is still 103.50 mm")

    print("\n=== the real gripper ===")
    T = dex1_link_transforms(check=True)          # raises if not constant
    say(True, "URDF -> MuJoCo Dex1 transform is constant over the whole jaw range")
    base = T["right_dex1_base_link"]
    dt = float(np.linalg.norm(base[:3, 3]))
    dr = float(np.abs(base[:3, :3] - R_MJ_URDF).max())
    say(dt < 1e-5 and dr < 1e-5,
        "the dex1 frames share an origin and differ by exactly Rz(+90 deg)",
        f"origin {dt*1e6:.2f} um apart, rotation {dr:.2e}")
    reach = trimesh.load(str(URDF_MESHES / "dex1_col_1.stl"), force="mesh")
    jaw = float(reach.bounds[1][0]) - mount.TCP_OFFSET_X
    say(abs(jaw * 1000 - 39.8) < 0.1,
        "the URDF jaws reach 39.8 mm past the TCP, as view_camera_tibial_plate measured",
        f"{jaw*1000:.2f} mm")

    print("\n=== the camera mount ===")
    mesh = mount.mount_mesh_dex1()
    hull = mesh.convex_hull
    pieces = mount_hulls()
    vol = float(sum(h.volume for h in pieces))
    say(hull.volume / mesh.volume > 4.0,
        "the mount's single convex hull is far bigger than the mount",
        f"{hull.volume/mesh.volume:.2f}x ({hull.volume*1e6:.0f} vs {mesh.volume*1e6:.0f} cm3)")
    say(len(pieces) <= 16 and vol / mesh.volume < 2.5,
        f"{len(pieces)} slab hulls hold it at {vol/mesh.volume:.2f}x the true volume",
        f"{sum(len(h.faces) for h in pieces)} faces in all")

    # Verified against an INDEPENDENTLY SEEDED sample. Re-using the sample the
    # hulls were built from would only prove they bound their own input, which
    # is true by construction and worth nothing.
    S, _ = trimesh.sample.sample_surface(mesh, 200_000, seed=7)
    S = np.vstack([np.asarray(S, float), np.asarray(mesh.vertices, float)])
    Smj = (R_MJ_URDF @ S.T).T
    out = np.full(len(Smj), np.inf)
    for h in pieces:
        out = np.minimum(out, outside_by(h, Smj))
    say(out.max() <= 1e-4,
        f"a fresh sample of {len(S)} surface points is inside the hulls",
        f"worst point {out.max()*1e6:.1f} um outside")

    # And the hulls must not over-reach: geometry that is not there is what
    # makes a planner refuse poses that are fine.
    prox = trimesh.proximity.ProximityQuery(mesh)
    over = 0.0
    for h in pieces:
        v = (R_MJ_URDF.T @ np.asarray(h.vertices, float).T).T     # back to URDF dex1
        over = max(over, float(max(0.0, (-prox.signed_distance(v)).max())))
    say(over < 5e-4, "the hulls do not stick out past the real mount",
        f"{over*1000:.2f} mm (slab BOXES reach 28.0 mm past it)")

    # The test that actually matters: the single hull swallows the grasp, the
    # slab hulls must leave it well clear.
    T_dex1_tcp = lift(np.eye(3), [mount.TCP_OFFSET_X, 0, 0])
    T_urdf_plate = T_dex1_tcp @ mount.T_tcp_cam() @ goals.load_goal("tibial_plate")
    P = trimesh.transformations.transform_points(
        np.asarray(trimesh.load(str(PLATE_PLY), force="mesh").vertices), T_urdf_plate)
    Pmj = (R_MJ_URDF @ P.T).T
    near = np.full(len(Pmj), np.inf)
    for h in pieces:
        near = np.minimum(near, outside_by(h, Pmj))
    say(int(hull.contains(P).sum()) > 0,
        "the single convex hull DOES swallow the grasp (so it cannot be used)",
        f"{int(hull.contains(P).sum())}/{len(P)} plate vertices inside")
    say(near.min() > 0.03, "the slab hulls leave the taught grasp well clear",
        f"nearest plate vertex {near.min()*1000:.1f} mm outside every hull")

    print("\n=== the pick is from the fixture ===")
    import sys as _s
    _s.path.insert(0, str(ROOT / "third_party" / "FoundationPose"))
    import fp_realsense_tibial_plate as PL
    T_plate_stem, stem = PL.stem_tip_frame(trimesh.load(str(PLATE_PLY), force="mesh"))
    T_hole = np.load(POCKET_NPZ)["T_hole"]
    rel = np.linalg.inv(T_hole) @ T_plate_stem     # seated: plate frame == fixture frame
    depth = -float(rel[2, 3])
    tilt = float(np.degrees(np.arccos(np.clip(abs(rel[2, 2]), -1.0, 1.0))))
    lat = float(np.hypot(rel[0, 3], rel[1, 3]))
    say(abs(depth - 0.017) < 5e-5 and tilt < 1e-4 and lat < 5e-5,
        "plate at the fixture's pose = seated, 17.0 mm down the hole axis",
        f"depth {depth*1000:.3f} mm, tilt {tilt:.4f} deg, lateral {lat*1000:.4f} mm")
    import json
    meta = json.loads(goals.goal_path("tibial_plate").read_text())
    say("fixture" in meta.get("description", "").lower(),
        "the taught goal says it was taught in the fixture",
        f"\"{meta.get('description', '')}\"")

    print("\n=== the scene compiles ===")
    path, fr = build()
    sm = mujoco.MjModel.from_xml_path(str(path))
    say(True, f"{path.relative_to(ROOT)} compiles", f"{sm.ngeom} geoms, {sm.nbody} bodies")
    say(sm.camera("hand_cam").id >= 0 and sm.camera(HEAD_CAM).id >= 0,
        "both cameras are present (hand_cam, head_cam)")
    sd = mujoco.MjData(sm)
    mujoco.mj_resetDataKeyframe(sm, sd, 0)
    mujoco.mj_forward(sm, sd)
    cid = sm.camera("hand_cam").id
    want = fr["T_dex1_cam"]
    T_dex1 = pose(sd.body("right_dex1_base_link").xpos,
                  sd.body("right_dex1_base_link").xmat)
    got = np.linalg.inv(T_dex1) @ pose(sd.cam_xpos[cid], sd.cam_xmat[cid].reshape(3, 3))
    # the camera element is flipped 180 deg about X, so compare the position only
    say(float(np.linalg.norm(got[:3, 3] - want[:3, 3])) < 1e-9,
        "the hand camera sits where T_dex1_cam says",
        f"{np.linalg.norm(got[:3,3]-want[:3,3])*1e6:.3f} um")

    print("\n" + ("all checks passed" if ok else "SOMETHING IS WRONG -- read the failures above"))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true", help="write the scene and stop")
    ap.add_argument("--fixture-xy", type=float, nargs=2, default=(0.42, -0.16),
                    metavar=("X", "Y"))
    ap.add_argument("--fixture-yaw", type=float, default=-90.0, metavar="DEG")
    args = ap.parse_args()
    if args.build:
        path, fr = build(fixture_xy=args.fixture_xy, fixture_yaw=args.fixture_yaw)
        print(f"{path}")
        for k, v in fr.items():
            print(f"  {k}: {np.round(np.asarray(v, float).ravel()[-4:], 4)}"
                  if np.size(v) > 1 else f"  {k}: {v}")
        return
    sys.exit(0 if selfcheck() else 1)


if __name__ == "__main__":
    main()
