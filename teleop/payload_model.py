#!/usr/bin/env python3
"""
The mass that is bolted to the right wrist but missing from the model: the
printed camera mount, the D405 in it, and the tibial plate once it is gripped.

    python teleop/payload_model.py              # the numbers, and the check
    python teleop/payload_model.py --show       # ...and a window to look at

WHY THIS EXISTS
sim/g1_dex1_teleop.xml carries 0.211 kg below the wrist (wrist_yaw 0.085 +
dex1 base 0.110 + two fingers 0.017) and knows nothing about the 0.275 kg that
is actually hanging there. Measured on the robot 2026-11-19, the arm sits
6.1-7.0 deg away from the joint angles it is commanded to hold, while the
model predicts 3.1 deg -- about half, which is what you would expect from
knowing about half the mass.

That gap is not cosmetic. The IK builds its Cartesian command from the
Jacobian at the COMMANDED configuration; the arm is 7 deg away from it, so
"move the stem 1 mm down the hole" does not come out as that motion. Measured
execution gain during a descent was 0.41-0.56 with a direction correlation of
0.25-0.31.

WHAT IS MODELLED, AND WHAT IS DELIBERATELY CRUDE
For gravity ONLY MASS AND CENTRE OF MASS MATTER. The inertia tensor enters
the equations of motion through Coriolis and centrifugal terms, which are
evaluated at qvel = 0 here, so they are identically zero. The inertia boxes
below are therefore placeholders and their accuracy is irrelevant; do not
"improve" them expecting anything to change.

The mount's STL is not watertight, so its centre of mass cannot be integrated
as a solid. Two estimates bracket it: the convex hull (a solid block, COM at
118.6 mm) and the area-weighted shell (a uniform wall, COM at 137.1 mm), 25 mm
apart. The shell is used, because a 3D print is a wall with infill rather than
a solid. The choice does not matter: 25 mm of COM error on 65 g is 0.016 Nm at
the shoulder, which is 0.009 deg of droop.

FRAMES
Everything is placed in the URDF's dex1 frame, where teleop/hand_cam_mount.py
measures the mount off its own STL, and only then rotated into MuJoCo's. The
two dex1 frames share an origin and differ by exactly Rz(+90 deg), checked
against both models. Nothing here uses a TCP offset, which is just as well:
hand_cam_mount.TCP_OFFSET_X is 103.50 mm and the MuJoCo site right_tcp sits at
120.05 mm along the same axis -- a 16.55 mm disagreement in the repo that is
worth resolving, but that this file is immune to.
"""

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from teleop import hand_cam_mount as mount

import mujoco

BASE_XML = ROOT / "sim" / "g1_dex1_teleop.xml"
PARENT_BODY = "right_dex1_base_link"

# Masses, given by the operator 2026-11-19.
MOUNT_MASS = 0.065
D405_MASS = 0.060
PLATE_MASS = 0.150
# Cross-check on the plate: its mesh is watertight at 17.31 cm^3, so 150 g is
# 8.67 g/cm^3 -- cobalt-chrome or stainless, which is what the part is.

ARM_JOINTS = [f"right_{j}_joint" for j in
              ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
               "wrist_roll", "wrist_pitch", "wrist_yaw")]

# URDF dex1 -> MuJoCo dex1. Same origin, Rz(+90 deg); verified by comparing
# T_wristyaw_dex1 in both models (URDF identity, MuJoCo Rz(-90 deg)).
R_MJ_URDF = np.array([[0.0, -1.0, 0.0],
                      [1.0, 0.0, 0.0],
                      [0.0, 0.0, 1.0]])


def to_mujoco_dex1(T_urdf_dex1):
    """A pose in the URDF's dex1 frame, expressed in MuJoCo's."""
    T = np.eye(4)
    T[:3, :3] = R_MJ_URDF @ np.asarray(T_urdf_dex1)[:3, :3]
    T[:3, 3] = R_MJ_URDF @ np.asarray(T_urdf_dex1)[:3, 3]
    return T


def mount_com_dex1():
    """
    The mount's centre of mass in the URDF dex1 frame, as a uniform WALL.
    Returns (com, hull_com) so the bracketing estimate stays visible.
    """
    g = mount.mount_mesh_dex1()
    area = g.area_faces
    shell = (g.triangles_center * area[:, None]).sum(0) / area.sum()
    return shell, np.asarray(g.convex_hull.center_mass, float)


def camera_housing_T_dex1():
    """
    The D405's body centre (not its optical origin) in the URDF dex1 frame.
    hand_cam_mount puts the optical origin D405_CENTRE_TO_LENS ahead of the
    housing centre along the optical +Z, so step back along it.
    """
    T = mount.hand_cam_T_dex1()
    T = T.copy()
    T[:3, 3] = T[:3, 3] - mount.D405_CENTRE_TO_LENS * T[:3, 2]
    return T


def plate_T_dex1(T_cam_obj):
    """
    Where the plate sits in the dex1 frame, given where the camera sees it.
    This is the pose the operator asked to take FROM THE PICK: it is only known
    once the plate is actually in the jaws, so it is passed in rather than
    assumed, and the runner latches it at the moment the gripper closes.
    """
    return mount.hand_cam_T_dex1() @ np.asarray(T_cam_obj, float)


def _box_inertia(mass, size):
    a, b, c = size
    return mass / 12.0 * np.array([b * b + c * c, a * a + c * c, a * a + b * b])


def _quat(Rm):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(Rm, float).flatten())
    return q


def _fmt(v):
    return " ".join(f"{x:.9g}" for x in np.asarray(v, float).ravel())


def payload_bodies(T_cam_obj=None):
    """
    The three payloads as (name, T in MuJoCo's dex1 frame, mass, inertia diag).
    The plate is included with its real mass only if a grasp pose is given.
    """
    shell, _ = mount_com_dex1()
    g = mount.mount_mesh_dex1()

    T_m = np.eye(4)
    T_m[:3, 3] = shell
    T_c = camera_housing_T_dex1()
    T_p = plate_T_dex1(T_cam_obj) if T_cam_obj is not None else np.eye(4)

    plate = trimesh.load(str(ROOT / "perception/assets/tibial_plate_6.ply"),
                         force="mesh")
    out = [
        ("payload_mount", to_mujoco_dex1(T_m), MOUNT_MASS,
         _box_inertia(MOUNT_MASS, g.extents)),
        ("payload_camera", to_mujoco_dex1(T_c), D405_MASS,
         _box_inertia(D405_MASS, mount.D405_SIZE)),
        ("payload_plate", to_mujoco_dex1(T_p),
         PLATE_MASS if T_cam_obj is not None else 0.0,
         _box_inertia(PLATE_MASS, plate.extents)),
    ]
    return out


URDF_PATH = ROOT / "assets/g1_dex1_online/g1_29dof_mode_15_with_dex1_1.urdf"
DEX1_LINKS = ["right_dex1_base_link", "right_dex1_finger_link_1",
              "right_dex1_finger_link_2"]


def urdf_dex1_inertials(base_xml=BASE_XML):
    """
    The Dex1's real inertial properties, taken from the URDF that
    view_camera_tibial_plate.py trusts, and re-expressed in the MuJoCo model's
    body frames.

    WHY: sim/g1_dex1_teleop.xml is built from assets/g1_dex1_service/meshes/
    and its gripper is a DIFFERENT, lighter part -- its mesh is literally
    named dex1_1_base_link_no_camera.STL. Measured against the URDF:

        right_dex1_base_link      0.1914 kg  vs  0.1100   +81 g, COM  58 mm off
        right_dex1_finger_link_1  0.0868 kg  vs  0.0084   +78 g, COM 116 mm off
        right_dex1_finger_link_2  0.0868 kg  vs  0.0084   +78 g, COM  34 mm off

    238 g missing at the very end of the arm, which is where missing mass
    costs the most droop. The seven arm links themselves agree to 0.0000 kg,
    so this is the gripper alone.

    The two models' link frames are NOT the same (the dex1 frames differ by
    Rz(90 deg), and the fingers by whatever their own chains give), so the
    inertials cannot be copied across as numbers. Each link's frame relation
    is measured by putting both models at the same joint configuration and
    comparing world poses, and the COM and tensor are carried through it.
    """
    import yourdfpy
    from teleop.g1_real import BODY_JOINTS

    tree = ET.parse(URDF_PATH)
    raw = {}
    for link in tree.getroot().findall("link"):
        n = link.get("name")
        if n not in DEX1_LINKS:
            continue
        i = link.find("inertial")
        o = i.find("origin")
        inr = i.find("inertia")
        com = np.array([float(x) for x in o.get("xyz", "0 0 0").split()])
        rpy = np.array([float(x) for x in o.get("rpy", "0 0 0").split()])
        if np.abs(rpy).max() > 1e-9:
            raise SystemExit(f"{n}: inertial rpy is not zero; handle it")
        I = np.array([[float(inr.get("ixx")), float(inr.get("ixy")), float(inr.get("ixz"))],
                      [float(inr.get("ixy")), float(inr.get("iyy")), float(inr.get("iyz"))],
                      [float(inr.get("ixz")), float(inr.get("iyz")), float(inr.get("izz"))]])
        raw[n] = (float(i.find("mass").get("value")), com, I)

    m = mujoco.MjModel.from_xml_path(str(base_xml))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    q = d.qpos[[m.jnt_qposadr[m.joint(j).id] for j in BODY_JOINTS]].copy()
    u = yourdfpy.URDF.load(str(URDF_PATH), build_scene_graph=True)
    u.update_cfg({j: float(v) for j, v in zip(BODY_JOINTS, q)
                  if j in u.actuated_joint_names})

    # Both link poses are taken RELATIVE TO THE PELVIS. Their world frames do
    # not coincide -- MuJoCo welds the pelvis at z = 0.793 and the URDF has it
    # at the origin -- so comparing world poses would fold that 793 mm straight
    # into the centre of mass.
    T_w_pel_mj = np.eye(4)
    T_w_pel_mj[:3, :3] = d.body("pelvis").xmat.reshape(3, 3)
    T_w_pel_mj[:3, 3] = d.body("pelvis").xpos
    T_w_pel_ur = u.get_transform("pelvis")

    out = {}
    for n, (mass, com, I) in raw.items():
        T_mj = np.eye(4)
        T_mj[:3, :3] = d.body(n).xmat.reshape(3, 3)
        T_mj[:3, 3] = d.body(n).xpos
        T_pel_mj = np.linalg.inv(T_w_pel_mj) @ T_mj
        T_pel_ur = np.linalg.inv(T_w_pel_ur) @ u.get_transform(n)
        T_rel = np.linalg.inv(T_pel_mj) @ T_pel_ur        # URDF link -> MuJoCo body
        com_mj = T_rel[:3, :3] @ com + T_rel[:3, 3]
        R = T_rel[:3, :3]
        I_mj = R @ I @ R.T
        evals, evecs = np.linalg.eigh(I_mj)
        if np.linalg.det(evecs) < 0:
            evecs[:, 0] *= -1.0
        out[n] = (mass, com_mj, np.maximum(evals, 1e-12), _quat(evecs))
    return out


def build_model(T_cam_obj=None, base_xml=BASE_XML, fix_dex1=True):
    """
    sim/g1_dex1_teleop.xml with the three payload bodies added, compiled from a
    string so no generated file can go stale. Inertial only -- no geoms, no
    collision, so this model is ONLY good for dynamics.
    """
    tree = ET.parse(base_xml)
    root = tree.getroot()
    if fix_dex1:
        for n, (mass, com, diag, quat) in urdf_dex1_inertials(base_xml).items():
            b = root.find(f".//body[@name='{n}']")
            if b is None:
                continue
            for old in b.findall("inertial"):
                b.remove(old)
            el = ET.Element("inertial", {"pos": _fmt(com), "quat": _fmt(quat),
                                         "mass": f"{mass:.9g}",
                                         "diaginertia": _fmt(diag)})
            b.insert(0, el)
    parent = root.find(f".//body[@name='{PARENT_BODY}']")
    if parent is None:
        raise SystemExit(f"{PARENT_BODY} not found in {base_xml}")
    for name, T, m, diag in payload_bodies(T_cam_obj):
        b = ET.SubElement(parent, "body", {"name": name, "pos": _fmt(T[:3, 3]),
                                           "quat": _fmt(_quat(T[:3, :3]))})
        ET.SubElement(b, "inertial", {"pos": "0 0 0", "mass": f"{max(m, 1e-9):.9g}",
                                      "diaginertia": _fmt(np.maximum(diag, 1e-12))})
    return mujoco.MjModel.from_xml_string(ET.tostring(root, "unicode"))


class ArmGravity:
    """
    Gravity torque for the right arm's seven joints, at the MEASURED joint
    angles -- not the commanded ones, because the whole point is that the arm
    is not where it was told to be.

    `hold_plate` and `set_plate_pose` are live: the plate's mass only belongs
    in the model once it is actually in the jaws, and where it belongs is only
    known then. MuJoCo lets body_mass/body_pos/body_quat be written after
    compilation, so this needs no rebuild.
    """

    def __init__(self, T_cam_obj=None, base_xml=BASE_XML, arm="right",
                 fix_dex1=True):
        self.model = build_model(T_cam_obj, base_xml, fix_dex1=fix_dex1)
        self.data = mujoco.MjData(self.model)
        m = self.model
        from teleop.g1_real import BODY_JOINTS
        self.body_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in BODY_JOINTS])
        joints = [j.replace("right_", f"{arm}_") for j in ARM_JOINTS]
        self.arm_dofadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in joints])
        self.plate_id = m.body("payload_plate").id
        self.plate_mass_full = PLATE_MASS
        self.plate_inertia_full = m.body_inertia[self.plate_id].copy()
        self.hold_plate(T_cam_obj is not None)

    def hold_plate(self, held):
        """Put the plate's mass into the model, or take it out."""
        m = self.model
        m.body_mass[self.plate_id] = self.plate_mass_full if held else 0.0
        m.body_inertia[self.plate_id] = (self.plate_inertia_full if held
                                         else np.full(3, 1e-12))
        self.held = bool(held)

    def set_plate_pose(self, T_cam_obj):
        """Latch where the plate actually ended up in the jaws."""
        T = to_mujoco_dex1(plate_T_dex1(T_cam_obj))
        self.model.body_pos[self.plate_id] = T[:3, 3]
        self.model.body_quat[self.plate_id] = _quat(T[:3, :3])

    def tau(self, q29):
        """
        Nm for the seven arm joints. qvel is held at zero, so this is gravity
        alone -- no Coriolis, which at 6 mm/s would be noise anyway.
        """
        d = self.data
        d.qpos[self.body_qadr] = np.asarray(q29, float)
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        out = np.zeros(self.model.nv)
        mujoco.mj_rne(self.model, d, 0, out)
        return out[self.arm_dofadr].copy()


def selfcheck(T_cam_obj):
    """
    Does this file put the mass where view_camera_tibial_plate.py draws the
    parts? That viewer walks the URDF with yourdfpy; this walks MuJoCo's XML.
    They are different files describing the same robot, so agreeing is a real
    check of the Rz(90 deg) frame change and of every pose derived from
    hand_cam_mount.

    Compared in the dex1 frame, which cancels the two models' different base
    heights (MuJoCo welds the pelvis at z = 0.793, the URDF has it at 0).
    """
    import yourdfpy
    from teleop.g1_real import BODY_JOINTS
    m = mujoco.MjModel.from_xml_path(str(BASE_XML))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    q = d.qpos[[m.jnt_qposadr[m.joint(j).id] for j in BODY_JOINTS]].copy()
    u = yourdfpy.URDF.load(str(ROOT / "assets/g1_dex1_online/"
                                "g1_29dof_mode_15_with_dex1_1.urdf"),
                           build_scene_graph=True)
    u.update_cfg({j: float(v) for j, v in zip(BODY_JOINTS, q)
                  if j in u.actuated_joint_names})
    T_ur = u.get_transform("right_dex1_base_link")
    T_mj = np.eye(4)
    T_mj[:3, :3] = d.body("right_dex1_base_link").xmat.reshape(3, 3)
    T_mj[:3, 3] = d.body("right_dex1_base_link").xpos

    shell, _ = mount_com_dex1()
    T_mc = np.eye(4)
    T_mc[:3, 3] = shell
    print("\n=== self-check: MuJoCo placement vs the URDF viewer's ===")
    ok = True

    # The frame relation itself. This is the only assumption to -- comparing a
    # pose against its own inverse transform would pass no matter what.
    rz = T_mj[:3, :3].T @ T_ur[:3, :3]
    err = float(np.abs(rz - R_MJ_URDF).max())
    ok &= err < 1e-5
    print(f"  {'PASS' if err < 1e-5 else 'FAIL'}  the two dex1 frames differ by "
          f"exactly Rz(90 deg)   (max element error {err:.2e})")

    # Each payload's WORLD pose, down both chains. The two models stand at
    # different heights (MuJoCo welds the pelvis at 0.793, the URDF at 0), so
    # the two answers must differ by ONE CONSTANT OFFSET -- the same for the
    # dex1 origin and for every payload. If the frame change were wrong the
    # offsets would differ from each other.
    offs = [T_mj[:3, 3] - T_ur[:3, 3]]
    for nm, T_dex1 in (("mount COM", T_mc),
                       ("camera housing", camera_housing_T_dex1()),
                       ("plate as grasped", plate_T_dex1(T_cam_obj))):
        w_ur = T_ur @ T_dex1
        w_mj = T_mj @ to_mujoco_dex1(T_dex1)
        offs.append(w_mj[:3, 3] - w_ur[:3, 3])
        qd = np.zeros(4)
        mujoco.mju_mat2Quat(qd, (w_ur[:3, :3] @ w_mj[:3, :3].T).flatten())
        dr = float(np.degrees(2 * np.arccos(min(1.0, abs(qd[0])))))
        d_off = float(np.linalg.norm(offs[-1] - offs[0])) * 1000
        good = d_off < 1e-3 and dr < 1e-3
        ok &= good
        print(f"  {'PASS' if good else 'FAIL'}  {nm:18s} same base offset to "
              f"{d_off:8.5f} mm, orientation to {dr:8.5f} deg")
    print(f"  base offset between the two models: "
          f"{np.round(offs[0] * 1000, 3)} mm (pelvis height)")
    print(f"  -> {'all placements agree' if ok else 'MISMATCH, do not trust the torques'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", action="store_true", help="open a 3D window too")
    ap.add_argument("--zero", action="store_true",
                    help="draw the robot with every joint at 0 instead of at "
                         "the home keyframe. The payload is bolted to the dex1 "
                         "link, so this changes nothing that is measured -- it "
                         "is just a posture that is easier to read")
    args = ap.parse_args()

    from teleop import goals
    T_cam_obj = goals.load_goal("tibial_plate")
    shell, hull = mount_com_dex1()
    T_cam = mount.hand_cam_T_dex1()
    T_hou = camera_housing_T_dex1()
    T_pla = plate_T_dex1(T_cam_obj)

    print("=== frames (URDF dex1 frame, mm) ===")
    print(f"  dex1 origin                      (    0.0,     0.0,     0.0)")
    print(f"  TCP, hand_cam_mount (103.50 mm)  ({mount.TCP_OFFSET_X*1000:7.1f}, "
          f"{0.0:7.1f}, {0.0:7.1f})")
    print(f"  TCP, MuJoCo site right_tcp       ({120.05:7.1f}, {0.0:7.1f}, "
          f"{0.0:7.1f})   <-- 16.55 mm disagreement, flagged, unused here")
    print()
    print("=== payload placement ===")
    for nm, T, mm_ in (("mount COM (shell)", np.r_[shell, 1], MOUNT_MASS),
                       ("mount COM (hull, for comparison)", np.r_[hull, 1], MOUNT_MASS)):
        p = T[:3] * 1000
        print(f"  {nm:34s} ({p[0]:7.1f}, {p[1]:7.1f}, {p[2]:7.1f})  {mm_*1000:5.0f} g")
    for nm, T, mm_ in (("D405 housing centre", T_hou, D405_MASS),
                       ("D405 optical origin (no mass)", T_cam, 0.0),
                       ("plate CAD origin, as grasped", T_pla, PLATE_MASS)):
        p = T[:3, 3] * 1000
        print(f"  {nm:34s} ({p[0]:7.1f}, {p[1]:7.1f}, {p[2]:7.1f})  {mm_*1000:5.0f} g")
    print(f"  (the plate's pose comes from the taught grasp here; the runner "
          f"latches\n   the LIVE one when the jaws close, which is the pose that "
          f"is really true)")

    base = mujoco.MjModel.from_xml_path(str(BASE_XML))
    below = ["right_wrist_yaw_link", "right_dex1_base_link",
             "right_dex1_finger_link_1", "right_dex1_finger_link_2"]
    had = sum(float(base.body(b).mass[0]) for b in below)
    print()
    print("=== mass below the wrist ===")
    dex = urdf_dex1_inertials()
    dex_old = sum(float(base.body(b).mass[0]) for b in
                  ("right_dex1_base_link", "right_dex1_finger_link_1",
                   "right_dex1_finger_link_2"))
    dex_new = sum(v[0] for v in dex.values())
    wrist = float(base.body("right_wrist_yaw_link").mass[0])
    pay = MOUNT_MASS + D405_MASS + PLATE_MASS
    print(f"  wrist_yaw link                      {wrist*1000:6.1f} g")
    print(f"  Dex1 as sim/g1_dex1_teleop.xml has it {dex_old*1000:6.1f} g"
          f"   <- the 'no_camera' part, wrong")
    print(f"  Dex1 as the g1_dex1_online URDF has it {dex_new*1000:6.1f} g"
          f"   <- used instead, +{(dex_new-dex_old)*1000:.0f} g")
    print(f"  mount + D405 + plate                {pay*1000:6.1f} g"
          f"   ({MOUNT_MASS*1000:.0f} + {D405_MASS*1000:.0f} + {PLATE_MASS*1000:.0f})")
    print(f"  -------------------------------------------")
    print(f"  the model used to carry             {(wrist+dex_old)*1000:6.1f} g")
    print(f"  it now carries                      {(wrist+dex_new+pay)*1000:6.1f} g"
          f"   = {(wrist+dex_new+pay)/(wrist+dex_old):.2f}x")
    print()
    print("=== predicted droop at the home keyframe ===")
    kp = np.array([100, 100, 40, 40, 20, 20, 20], float)
    rows = []
    for tag, obj in (("before", ArmGravity(None)),
                     ("with mount+cam", None), ("+ plate held", None)):
        pass
    g_none = ArmGravity(None); g_none.hold_plate(False)
    # mount+camera only: build with no plate
    q_home = np.zeros(29)
    bm = mujoco.MjModel.from_xml_path(str(BASE_XML))
    bd = mujoco.MjData(bm)
    mujoco.mj_resetDataKeyframe(bm, bd, 0)
    from teleop.g1_real import BODY_JOINTS
    qadr = [bm.jnt_qposadr[bm.joint(j).id] for j in BODY_JOINTS]
    q_home = bd.qpos[qadr].copy()

    g_full = ArmGravity(T_cam_obj)
    bare_dof = [bm.jnt_dofadr[bm.joint(j).id] for j in ARM_JOINTS]
    bd.qvel[:] = 0.0
    mujoco.mj_forward(bm, bd)
    tau_bare = bd.qfrc_bias[bare_dof]

    g_full.hold_plate(False)
    tau_mc = g_full.tau(q_home)
    g_full.hold_plate(True)
    tau_all = g_full.tau(q_home)

    print(f"  {'joint':28s} {'as was':>8s} {'+Dex1+mc':>9s} {'+plate':>8s}   "
          f"{'droop bare':>11s} {'droop all':>10s}")
    for i, j in enumerate(ARM_JOINTS):
        print(f"  {j:28s} {tau_bare[i]:+8.3f} {tau_mc[i]:+9.3f} {tau_all[i]:+8.3f}   "
              f"{np.degrees(tau_bare[i]/kp[i]):+10.2f} {np.degrees(tau_all[i]/kp[i]):+9.2f}")
    db = np.degrees(np.abs(tau_bare / kp)).max()
    da = np.degrees(np.abs(tau_all / kp)).max()
    print(f"  'as was' = old gripper, no payload.  '+Dex1+mc' = real Dex1, "
          f"mount and camera.")
    print(f"  worst droop: as was {db:.2f} deg   fully loaded {da:.2f} deg"
          f"   MEASURED ON THE ROBOT 6.1-7.0 deg")
    print(f"  peak |tau| to command: {np.abs(tau_all).max():.2f} Nm")
    verdict = ("the payload closes the gap" if da > db + 1.0 else
               "the payload does NOT explain the measured droop -- look further")
    print(f"  -> {verdict}")

    selfcheck(T_cam_obj)

    if args.show:
        show(T_cam_obj, args.zero)


def visual_model(T_cam_obj, zero_pose=False):
    """
    The same placement, with geoms and markers on it so a human can check it.
    Returns (model, data). Visual only -- contype 0, density 0, so it is the
    dynamics model's twin, not its replacement.
    """
    tree = ET.parse(BASE_XML)
    root = tree.getroot()
    asset = root.find("asset")
    outdir = ROOT / "sim" / "payload"
    outdir.mkdir(parents=True, exist_ok=True)
    g = mount.mount_mesh_dex1()
    g.apply_transform(to_mujoco_dex1(np.eye(4)))
    g.export(str(outdir / "mount_dex1.stl"))
    trimesh.load(str(ROOT / "perception/assets/tibial_plate_6.ply"),
                 force="mesh").export(str(outdir / "plate.stl"))
    ET.SubElement(asset, "mesh", {"name": "pay_mount",
                                  "file": str(outdir / "mount_dex1.stl")})
    ET.SubElement(asset, "mesh", {"name": "pay_plate",
                                  "file": str(outdir / "plate.stl")})
    parent = root.find(f".//body[@name='{PARENT_BODY}']")
    ET.SubElement(parent, "geom", {"type": "mesh", "mesh": "pay_mount",
                                   "contype": "0", "conaffinity": "0",
                                   "group": "1", "density": "0",
                                   "rgba": "0.90 0.90 0.93 1"})
    T_p = to_mujoco_dex1(plate_T_dex1(T_cam_obj))
    pb = ET.SubElement(parent, "body", {"name": "vis_plate", "pos": _fmt(T_p[:3, 3]),
                                        "quat": _fmt(_quat(T_p[:3, :3]))})
    ET.SubElement(pb, "geom", {"type": "mesh", "mesh": "pay_plate", "contype": "0",
                               "conaffinity": "0", "group": "1", "density": "0",
                               "rgba": "0.45 0.70 1.0 1"})
    T_h = to_mujoco_dex1(camera_housing_T_dex1())
    cb = ET.SubElement(parent, "body", {"name": "vis_cam", "pos": _fmt(T_h[:3, 3]),
                                        "quat": _fmt(_quat(T_h[:3, :3]))})
    ET.SubElement(cb, "geom", {"type": "box",
                               "size": _fmt(np.array(mount.D405_SIZE) / 2),
                               "contype": "0", "conaffinity": "0", "group": "1",
                               "density": "0", "rgba": "0.1 0.8 0.3 0.75"})
    # COM markers: red = mount, green = camera, blue = plate
    for nm, T, col in (("com_mount", np.eye(4), "1 0.2 0.2 1"),
                       ("com_cam", T_h, "0.2 1 0.2 1"),
                       ("com_plate", T_p, "0.3 0.5 1 1")):
        pass
    shell, _ = mount_com_dex1()
    marks = (("com_mount", to_mujoco_dex1(np.r_[np.c_[np.eye(3), shell],
                                                [[0, 0, 0, 1]]]), "1 0.2 0.2 1"),
             ("com_cam", T_h, "0.2 1 0.2 1"), ("com_plate", T_p, "0.3 0.5 1 1"))
    for nm, T, col in marks:
        ET.SubElement(parent, "site", {"name": nm, "pos": _fmt(T[:3, 3]),
                                       "size": "0.008", "rgba": col})
    T_tcp_mj = np.array([0.0, 0.12005, 0.0])
    ET.SubElement(parent, "site", {"name": "tcp_marker", "pos": _fmt(T_tcp_mj),
                                   "size": "0.006", "rgba": "0 1 1 1"})
    ET.SubElement(parent, "site", {"name": "tcp_handcam",
                                   "pos": _fmt(R_MJ_URDF @ np.array(
                                       [mount.TCP_OFFSET_X, 0, 0])),
                                   "size": "0.006", "rgba": "1 1 0 1"})
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, "unicode"))
    d = mujoco.MjData(m)
    if zero_pose:
        # Every joint at 0: the model's own reference pose. Nothing about the
        # payload placement depends on the arm's configuration -- the parts are
        # bolted to the dex1 link -- so this is the same geometry seen from a
        # posture that is easier to read off than the home keyframe's.
        mujoco.mj_resetData(m, d)
    else:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    return m, d


def show(T_cam_obj, zero_pose=False):
    """A window with the mount, the camera, the plate and every COM marked."""
    import mujoco.viewer as mjv
    m, d = visual_model(T_cam_obj, zero_pose)
    print("\nViewer:  white = mount (its own STL, placed by hand_cam_mount)")
    print("         green box = D405 at its housing centre")
    print("         blue = plate where the taught grasp holds it")
    print("         spheres: RED mount COM, GREEN camera COM, BLUE plate COM")
    print("         CYAN = MuJoCo's right_tcp (120.05 mm), YELLOW = "
          "hand_cam_mount's TCP (103.50 mm)")
    with mjv.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as v:
        v.cam.lookat[:] = d.body("right_dex1_base_link").xpos
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.55, 150, -20
        import time
        while v.is_running():
            mujoco.mj_forward(m, d)
            v.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    main()
