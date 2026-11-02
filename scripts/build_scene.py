#!/usr/bin/env python3
"""
Build the MuJoCo visual-servoing scene for the Unitree G1 + Dex3-1 hands.

Takes Unitree's stock MJCF (g1_29dof_lock_waist_with_hand_rev_1_0.xml, where
"with_hand" == Dex3-1: thumb 3 + index 2 + middle 2 = 7 DOF/hand) and injects:

  * head_cam        - RealSense D435i on the head    (eye-to-hand, wide, min-Z 28cm)
  * wrist_cam_right - RealSense D405 on the wrist    (eye-in-hand, THE servo camera)
  * wrist_cam_left  - D405 on the left wrist         (idle-arm observer, cheap ObAct)
  * a table and coloured blocks
  * lighting/materials suitable for rendering
  * optional fixed pelvis (v1: test the servo, not the balance controller)

Regenerate with:  python scripts/build_scene.py
"""
import numpy as np, xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path("/home/dishant/Documents/Mujoco_VS")
HAND = "dex1"          # "dex1" (parallel gripper) or "dex3" (3-finger hand)

_DESC = ROOT/"assets/_unitree_ros/robots/g1_description"
SRC  = _DESC/("g1_29dof_lock_waist_rev_1_0.xml" if HAND == "dex1"
              else "g1_29dof_lock_waist_with_hand_rev_1_0.xml")
DEX1_URDF = _DESC/"g1_29dof_mode_15_with_dex1_1.urdf"
MESH = _DESC/"meshes"
OUT  = ROOT/"sim/g1_vs_scene.xml"

FIX_PELVIS = True          # weld pelvis to world for v1
PELVIS_Z   = 0.793

# ---------------------------------------------------------------- cameras ---
# Real hardware (see plan): D405 depth FOV 87x58 deg, min-Z 7cm, 848x480/1280x720
#                           D435i depth FOV 87x58 deg, min-Z 28cm
# MuJoCo fovy is the VERTICAL field of view in degrees.
# Both are 87 x 58 deg. With square pixels a pinhole ties fovx to fovy through
# the aspect ratio, so 87 x 58 is only self-consistent at ~16:9 -- which is the
# native 848x480 depth mode. At 640x480 the same fovy yields fovx = 72.9 deg,
# i.e. a camera 14 deg narrower than the real one.
D405_FOVY, D435_FOVY = 58.0, 58.0
CAM_RES = (848, 480)          # -> fovx = 88.8 deg, fy = 433 px (real D405: ~431)

# Wrist camera pose, in right_wrist_yaw_link local frame.
# Hand geometry measured from the model (local frame of right_wrist_yaw_link):
#     +X = out along the hand   (fingertips ~x=0.20)
#     +Y = thumb side           (thumb_2 at y=+0.062)
#     +Z = index side           (index at z=+0.0285, middle at z=-0.0285)
# Fingers flex about +Z toward +Y, so the pinch volume sits on the +Y side.
# Mount matches Unitree's official right_wrist_D405_camera_mount.STEP intent:
# on the wrist, aimed into the gap between fingers and thumb.
# Unitree's bracket is a RING clamped to the wrist, aligned with the wrist joint
# seam. Measured from the meshes, that seam is exactly x = +0.0415 in this frame:
# the wrist_yaw_link mesh ends there and the palm mesh begins. Wrist tube radius
# at the seam is ~30 mm. So the camera sits ON that ring, and the only free
# parameters are the angle around the wrist axis and the standoff radius.
#
# Chosen by scripts/tune_wrist_mount.py, which sweeps both and measures block
# visibility, hand clearance across open/pre-grasp/closed poses, and range:
#   angle  30 / 330 deg (+Y, thumb side) -> bracket fouls the thumb, and the
#                                             pinch point falls to 7 cm, at the
#                                             D405's depth floor
#   angle 120 deg and beyond (-Y, back)    -> palm blocks the view
#   angle  60 / 90 / 300 deg               -> workable
# 300 deg sees the most (92%) but only 9.7 cm to the pinch point; 90 deg trades
# 14 points of visibility for 13.0 cm, i.e. 3 cm of margin above the D405 floor.
# Depth is not negotiable, occlusion is what the EKF coast is for -- so 90 deg.
SEAM_X           = 0.0415                      # wrist/hand seam, measured
MOUNT_ANGLE_DEG  = 90.0                        # 0=+Y thumb, 90=+Z index, 270=-Z middle
MOUNT_RADIUS     = 0.075                       # standoff from the wrist axis
_th = np.deg2rad(MOUNT_ANGLE_DEG)
WRIST_CAM_POS    = np.array([SEAM_X, MOUNT_RADIUS*np.cos(_th), MOUNT_RADIUS*np.sin(_th)])
# TCP: measured by sweeping the gripper through its travel and tracking the two
# jaw faces. Dex1-1 is a parallel gripper, so unlike the Dex3 the pinch point is
# fixed -- it does not move as the jaws close:
#     q = -20.0 mm -> jaw gap  12.5 mm
#     q = + 5.0 mm -> jaw gap  62.5 mm
#     q = +24.5 mm -> jaw gap 101.5 mm   (fully open)
# TCP sits ON the hand axis (y = z = 0), and only +6.0 mm of gripper protrudes
# past it -- against +29 mm for the Dex3 wrap, which is what buried the knuckles
# in the table (see VISUAL_SERVOING.md §5.6).
GRASP_TCP        = np.array([0.1787, 0.0, 0.0])
WRIST_CAM_TARGET = GRASP_TCP.copy()                  # camera is aimed at the TCP by design
# Camera roll about its own optical axis -- a free choice (the D405 can be
# rotated in its bracket), so picked by measurement. Two things compete:
#   * hand at the BOTTOM of the frame  (the eye-in-hand convention: you look
#     out past your own fingers, not back over them)
#   * image world-upright              (horizon at top, shadows falling down)
# They cannot both be satisfied, because the wrist itself is pitched ~60 deg at
# the working pose. Mounting ABOVE the hand (60 deg) puts the hand at the bottom
# for every roll choice; +Y is then the most upright of those, at 77 deg.
# Measured at the ready pose, mount 60 deg:
#     +Y thumb     77 deg  hand at BOTTOM  <- chosen
#     radial out   78 deg  hand at BOTTOM
#     +Z index     83 deg  hand at BOTTOM
#     -Z / radial-in / -Y   97-104 deg  hand at TOP
# scripts/check_camera_roll.py re-runs this.
WRIST_CAM_UP     = np.array([0.0, 1.0, 0.0])

# Head camera, in waist_yaw_link local frame. Head mesh measured at world
# z in [1.116, 1.323], front face x=0.071; waist_yaw_link origin is z=0.793.
HEAD_CAM_POS   = np.array([0.075, 0.0, 1.255 - PELVIS_Z])
HEAD_CAM_PITCH = -32.0     # deg, nose-down so the table is centred

# ------------------------------------------------------------------ scene ---
TABLE_TOP   = 0.78
TABLE_CX    = 0.45
TABLE_HALF  = (0.28, 0.50, 0.02)     # x,y,z half-extents of the top slab
BLOCK_HALF  = 0.0225                 # 4.5 cm cubes, like the reference photo
# Block placement is constrained by reach, not aesthetics. With the waist
# locked, the right TCP (the pinch volume, ~145 mm ahead of the wrist) reaches
# the table plane out to x ~ 0.29 in the grasp orientation; past x = 0.34 the
# IK residual is already 26-100 mm. Re-measured after the TCP was corrected to
# the true pinch centre, which moved it 51 mm closer to the wrist and therefore
# cost 51 mm of reach.
BLOCKS = [   # name,        x,     y,     rgba
    ("block_red",    0.26, -0.14, "0.80 0.12 0.12 1"),
    ("block_yellow", 0.28, -0.01, "0.90 0.75 0.10 1"),
    ("block_green",  0.25,  0.12, "0.15 0.65 0.25 1"),
]

# ------------------------------------------------------------------ utils ---
def look_at_quat(pos, target, up):
    """MuJoCo camera quat (wxyz). MuJoCo cameras look down -Z, with +Y up."""
    f = target - pos; f = f/np.linalg.norm(f)      # forward (view direction)
    z = -f                                          # camera +Z points backward
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-8:
        x = np.cross(np.array([1.0,0,0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.column_stack([x, y, z])
    # rotation matrix -> quaternion (wxyz)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t+1.0)*2; w = 0.25*s
        qx = (R[2,1]-R[1,2])/s; qy = (R[0,2]-R[2,0])/s; qz = (R[1,0]-R[0,1])/s
    elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
        s = np.sqrt(1.0+R[0,0]-R[1,1]-R[2,2])*2
        w = (R[2,1]-R[1,2])/s; qx = 0.25*s
        qy = (R[0,1]+R[1,0])/s; qz = (R[0,2]+R[2,0])/s
    elif R[1,1] > R[2,2]:
        s = np.sqrt(1.0+R[1,1]-R[0,0]-R[2,2])*2
        w = (R[0,2]-R[2,0])/s; qx = (R[0,1]+R[1,0])/s
        qy = 0.25*s; qz = (R[1,2]+R[2,1])/s
    else:
        s = np.sqrt(1.0+R[2,2]-R[0,0]-R[1,1])*2
        w = (R[1,0]-R[0,1])/s; qx = (R[0,2]+R[2,0])/s
        qy = (R[1,2]+R[2,1])/s; qz = 0.25*s
    q = np.array([w,qx,qy,qz]); return q/np.linalg.norm(q)

def quat_to_mat(q):
    w,x,y,z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y)],
                     [2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y)]])

def s(a):  return " ".join(f"{v:.6g}" for v in np.asarray(a).ravel())
def sub(parent, tag, **kw): return ET.SubElement(parent, tag, {k:str(v) for k,v in kw.items()})

# ------------------------------------------------------------------ build ---
tree = ET.parse(SRC); root = tree.getroot()
root.set("model", "g1_dex3_visual_servoing")

# absolute meshdir so the scene can live anywhere
root.find("compiler").set("meshdir", str(MESH))

wb = root.find("worldbody")
asset0 = root.find("asset")

# --- actuator dynamics ------------------------------------------------------
# The stock MJCF has no armature or damping. The Dex3 finger links have tiny
# inertias (~1e-5 kg m^2), so at dt=2 ms any useful PD gain makes them ring at
# hundreds of rad/s. Real geared BLDC joints are dominated by reflected rotor
# inertia, so add it -- this is physical, not a numerical hack.
ARMATURE = [("hand_", 0.004, 0.020), ("wrist_", 0.010, 0.060),
            ("elbow", 0.015, 0.100), ("shoulder_", 0.015, 0.100),
            ("waist_", 0.020, 0.200), ("hip_", 0.020, 0.200),
            ("knee",  0.020, 0.200), ("ankle_", 0.010, 0.100)]
for jt in wb.iter("joint"):
    jn = jt.get("name", "")
    for key, arm, damp in ARMATURE:
        if key in jn:
            jt.set("armature", str(arm)); jt.set("damping", str(damp)); break

# --- fixed base -------------------------------------------------------------
pelvis = wb.find("./body[@name='pelvis']")
if FIX_PELVIS:
    fj = pelvis.find("./joint[@name='floating_base_joint']")
    if fj is not None: pelvis.remove(fj)
    pelvis.set("pos", f"0 0 {PELVIS_Z}")

# --- Dex1-1 parallel gripper ------------------------------------------------
# Unitree ships no MJCF for Dex1-1, only a URDF, so the chain is grafted on:
#   right_dex1_base_link   fixed at (0.0415, 0, 0) on right_wrist_yaw_link
#                          -- the same wrist/hand seam the Dex3 palm starts at
#   finger_link_1/2        prismatic, axis -/+Y, range [-0.020, 0.0245] m
# The two fingers are independent joints in the URDF; a real Dex1-1 drives them
# as one DoF, so they are coupled with an equality constraint and a single
# actuator (see below).
DEX1_ATTACH  = np.array([0.0415, 0.0, 0.0])
DEX1_RANGE   = (-0.020, 0.0245)
DEX1_LINKS = [   # name,                 mesh,                 collision mesh, com, mass
    ("dex1_base_link",     "Dex1_base_link",     None,
     (0.043853, -0.0001306, 1.4003e-05), 0.19138,
     (7.4842e-05, 5.861e-05, 3.9364e-05)),
    ("dex1_finger_link_1", "Dex1_finger_link_1", "dex1_col_1",
     (0.073453, -0.011173, 0.0086355), 0.086783,
     (2.5583e-05, 1.4549e-05, 3.6013e-05)),
    ("dex1_finger_link_2", "Dex1_finger_link_2", "dex1_col_2",
     (0.073453, 0.011173, -0.0086355), 0.086783,
     (2.5583e-05, 1.4549e-05, 3.6013e-05)),
]

if HAND == "dex1":
    for nm, vis, col, com, mass, diag in DEX1_LINKS:
        sub(asset0, "mesh", name=nm, file=f"{vis}.STL")
        if col: sub(asset0, "mesh", name=col, file=f"{col}.stl")
    for side in ("right", "left"):
        link = wb.find(f".//body[@name='{side}_wrist_yaw_link']")
        att = DEX1_ATTACH * (np.array([1,-1,1]) if side == "left" else 1)
        base = sub(link, "body", name=f"{side}_dex1_base_link", pos=s(att))
        _, _, _, com, mass, diag = DEX1_LINKS[0]
        c = np.array(com) * (np.array([1,-1,1]) if side == "left" else 1)
        sub(base, "inertial", pos=s(c), mass=mass, diaginertia=s(diag))
        sub(base, "geom", type="mesh", mesh="dex1_base_link", rgba="0.2 0.2 0.22 1",
            contype="0", conaffinity="0", group="1", density="0")
        sub(base, "geom", type="mesh", mesh="dex1_base_link", rgba="0.2 0.2 0.22 1")
        for i, ax in ((1, -1.0), (2, +1.0)):
            nm, vis, col, com, mass, diag = DEX1_LINKS[i]
            mir = np.array([1,-1,1]) if side == "left" else np.array([1,1,1])
            fb = sub(base, "body", name=f"{side}_dex1_finger_link_{i}")
            sub(fb, "inertial", pos=s(np.array(com)*mir), mass=mass, diaginertia=s(diag))
            sub(fb, "joint", name=f"{side}_dex1_finger_joint_{i}", type="slide",
                axis=s([0.0, ax*(-1 if side == "left" else 1), 0.0]),
                range=f"{DEX1_RANGE[0]} {DEX1_RANGE[1]}",
                armature="0.01", damping="5.0", actuatorfrcrange="-20 20")
            sub(fb, "geom", type="mesh", mesh=nm, rgba="0.25 0.25 0.27 1",
                contype="0", conaffinity="0", group="1", density="0")
            sub(fb, "geom", type="mesh", mesh=col, rgba="0.25 0.25 0.27 1",
                friction="1.4 0.05 0.002", solimp="0.97 0.99 0.001", solref="0.004 1")

# --- wrist cameras (eye-in-hand) -------------------------------------------
for side in ("right", "left"):
    link = wb.find(f".//body[@name='{side}_wrist_yaw_link']")
    p, t, up = WRIST_CAM_POS.copy(), WRIST_CAM_TARGET.copy(), WRIST_CAM_UP.copy()
    if side == "left":                      # mirror mount, target AND up about Y
        p = p*np.array([1,-1,1]); t = t*np.array([1,-1,1]); up = up*np.array([1,-1,1])
    q = look_at_quat(p, t, up)
    sub(link, "camera", name=f"wrist_cam_{side}", mode="fixed",
        pos=s(p), quat=s(q), fovy=D405_FOVY, resolution=f"{CAM_RES[0]} {CAM_RES[1]}")
    # site marks the camera's OPTICAL frame origin for the frames module
    sub(link, "site", name=f"wrist_cam_{side}_site", pos=s(p), quat=s(q),
        size="0.006", rgba="1 0 1 1", group="3")
    # TCP = centre of the pre-grasp volume between thumb and index/middle.
    # Frame: +X = hand approach axis, +Y = thumb side, +Z = index side.
    tcp = GRASP_TCP * (np.array([1,-1,1]) if side == "left" else np.array([1,1,1]))
    sub(link, "site", name=f"{side}_grasp_tcp", pos=s(tcp), size="0.008",
        rgba="0 1 0 0.9", group="3")
    # small visual stand-in for the D405 body so occlusion looks right
    # body offset +0.016 along the camera's own +Z (i.e. behind the lens)
    Rc = quat_to_mat(q)
    sub(link, "geom", name=f"wrist_cam_{side}_body", type="box", size="0.023 0.013 0.011",
        pos=s(p + Rc @ np.array([0.0, 0.0, 0.016])), quat=s(q),
        rgba="0.12 0.12 0.14 1", contype="0", conaffinity="0", group="1", density="0")
    # the wrist collar: Unitree's ring clamp, sitting on the seam
    sub(link, "geom", name=f"wrist_ring_{side}", type="cylinder",
        fromto=f"{SEAM_X-0.007} 0 0 {SEAM_X+0.007} 0 0", size="0.0345",
        rgba="0.10 0.10 0.12 1", contype="0", conaffinity="0", group="1", density="0")
    # arm from the collar out to the camera
    radial = np.array([0.0, p[1], p[2]]); radial /= np.linalg.norm(radial)
    sub(link, "geom", name=f"wrist_cam_{side}_arm", type="capsule",
        fromto=s(np.concatenate([np.array([SEAM_X, 0, 0]) + 0.030*radial,
                                 p + Rc @ np.array([0.0, 0.0, 0.024])])),
        size="0.0055", rgba="0.10 0.10 0.12 1", contype="0", conaffinity="0",
        group="1", density="0")

# --- head camera (eye-to-hand) ---------------------------------------------
waist = wb.find(".//body[@name='waist_yaw_link']")
pitch = np.deg2rad(HEAD_CAM_PITCH)
head_target = HEAD_CAM_POS + np.array([np.cos(pitch), 0.0, np.sin(pitch)])
qh = look_at_quat(HEAD_CAM_POS, head_target, np.array([0.,0.,1.]))
sub(waist, "camera", name="head_cam", mode="fixed", pos=s(HEAD_CAM_POS), quat=s(qh),
    fovy=D435_FOVY, resolution=f"{CAM_RES[0]} {CAM_RES[1]}")
sub(waist, "site", name="head_cam_site", pos=s(HEAD_CAM_POS), quat=s(qh),
    size="0.008", rgba="0 1 1 1", group="3")

# --- table ------------------------------------------------------------------
tb = sub(wb, "body", name="table", pos=f"{TABLE_CX} 0 {TABLE_TOP-TABLE_HALF[2]}")
sub(tb, "geom", name="table_top", type="box", size=s(TABLE_HALF), material="table_mat",
    friction="1.0 0.02 0.001")
for dx in (-1, 1):
    for dy in (-1, 1):
        lx = dx*(TABLE_HALF[0]-0.04); ly = dy*(TABLE_HALF[1]-0.04)
        sub(tb, "geom", type="box", size=f"0.02 0.02 {(TABLE_TOP-TABLE_HALF[2])/2:.4f}",
            pos=f"{lx} {ly} {-(TABLE_TOP-TABLE_HALF[2])/2:.4f}", rgba="0.30 0.30 0.33 1")

# --- blocks (free bodies: graspable + liftable) -----------------------------
for name, bx, by, rgba in BLOCKS:
    b = sub(wb, "body", name=name, pos=f"{bx} {by} {TABLE_TOP+BLOCK_HALF+0.001}")
    sub(b, "freejoint", name=f"{name}_free")
    sub(b, "geom", name=f"{name}_geom", type="box", size=s([BLOCK_HALF]*3), rgba=rgba,
        mass="0.05", friction="1.2 0.05 0.002", solimp="0.97 0.99 0.001", solref="0.004 1")
    sub(b, "site", name=f"{name}_site", size="0.004", rgba="1 1 1 0.6", group="3")

# --- lighting / materials / visuals -----------------------------------------
asset = root.findall("asset")[-1]
sub(asset, "material", name="table_mat", rgba="0.62 0.58 0.52 1", specular="0.08", shininess="0.1")

extra_wb = root.findall("worldbody")[-1]     # the trailing floor/light worldbody
for lp, ld in [((0.6, 0.6, 2.2), (-0.2,-0.2,-1)), ((0.6,-0.6, 2.2), (-0.2, 0.2,-1))]:
    sub(extra_wb, "light", pos=s(lp), dir=s(ld), directional="false",
        diffuse="0.35 0.35 0.35", specular="0.12 0.12 0.12", castshadow="true")
sub(extra_wb, "camera", name="overview", mode="fixed", pos="1.35 -0.95 1.55",
    xyaxes="0.57 0.82 0 -0.35 0.24 0.90", fovy="45", resolution="1280 960")
sub(extra_wb, "camera", name="front", mode="fixed", pos="1.55 0 1.15",
    xyaxes="0 1 0 -0.30 0 0.95", fovy="45", resolution="1280 960")

vis = root.find("visual")
if vis is None: vis = sub(root, "visual")
for tag, attrs in [("global", {"offwidth":"1280","offheight":"960"}),
                   ("quality", {"shadowsize":"4096"}),
                   # lift ambient so the palm is not a black silhouette in the
                   # wrist view -- the real D405 has auto-exposure
                   ("headlight", {"ambient":"0.22 0.22 0.22", "diffuse":"0.25 0.25 0.25",
                                  "specular":"0.05 0.05 0.05"})]:
    el = vis.find(tag)
    if el is None: el = sub(vis, tag)
    for k,v in attrs.items(): el.set(k, v)

if HAND == "dex1":
    # one physical DoF per gripper: couple the two fingers, actuate finger 1
    eq = root.find("equality") or sub(root, "equality")
    act = root.find("actuator")
    for side in ("right", "left"):
        sub(eq, "joint", name=f"{side}_dex1_coupling",
            joint1=f"{side}_dex1_finger_joint_1", joint2=f"{side}_dex1_finger_joint_2",
            polycoef="0 1 0 0 0")
        for i in (1, 2):
            sub(act, "motor", name=f"{side}_dex1_finger_joint_{i}",
                joint=f"{side}_dex1_finger_joint_{i}", ctrlrange="-20 20")

OUT.parent.mkdir(parents=True, exist_ok=True)
ET.indent(tree, space="  ")
tree.write(OUT, encoding="utf-8", xml_declaration=False)
print(f"wrote {OUT}")
print(f"  wrist cam local pos {s(WRIST_CAM_POS)} -> target {s(WRIST_CAM_TARGET)}"
      f"  (range {np.linalg.norm(WRIST_CAM_TARGET-WRIST_CAM_POS)*100:.1f} cm)")
