#!/usr/bin/env python3
"""Build scene.xml: the G1 (mode 15 + Dex1-1) on a fixed base at a table, with a
D405 on each wrist.

The robot model, TCP offset and right-camera extrinsics are imported from
view_camera.py (URDF_PATH, OFFSET_X, T_tcp_cam), so re-running this after a new
solve_hand_eye.py result keeps the sim camera on the calibrated pose. The left
camera has no calibration yet; see T_TCP_CAM.

    ~/miniforge3/envs/tv/bin/python g1_wristcam_scene/build_scene.py

Frames added on top of the URDF, for side in {right, left}:
  {side}_tcp                 site, {side}_dex1_base_link + [OFFSET_X, 0, 0]
  {side}_wrist_cam_optical   body, {side}_dex1_base_link @ T_offset @ T_TCP_CAM[side]
                             (OpenCV optical frame: +Z forward, +X right, +Y down)
  {side}_wrist_cam           camera in that body, rotated 180 deg about X because
                             MuJoCo cameras look along -Z with +Y up

Free objects on the table (body frame = part centre, part axis = local z):
  hex_rod             black ABS hexagonal rod, lying on a flat face, in front of the right gripper
  tube                green PLA hollow cylinder, standing on its end, in front of the left gripper
"""
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from view_camera import OFFSET_X, T_tcp_cam, URDF_PATH  # noqa: E402

URDF = REPO / URDF_PATH
MESH_DIR = URDF.parent / "meshes"
OUT_XML = HERE / "scene.xml"

# Pelvis welded to the world at standing height; feet end up ~1 mm above the floor.
PELVIS_Z = 0.793

# Table in the world frame (robot faces +X, pelvis at x = y = 0).
TABLE_TOP_Z = 0.83                  # ~27 mm below the grippers at home (their underside is at 0.857)
TABLE_NEAR_X = 0.09                 # near edge, 3 cm in front of the torso (its front is at x = 0.057)
TABLE_DEPTH, TABLE_WIDTH = 0.60, 1.00
TABLE_THICKNESS = 0.04
TABLE_CENTER_Y = 0.0

# Free objects on the table. Dimensions are the measured parts (mm -> m).
HEX_SIDE = 4.87e-3                  # regular hexagon: side = circumradius, 9.74 mm vertex to vertex
HEX_LENGTH = 99.25e-3
TUBE_ID, TUBE_OD = 10.40e-3, 16.80e-3   # the rod's 9.74 mm vertex circle fits the bore with 0.66 mm to spare
TUBE_R_IN, TUBE_R_OUT = TUBE_ID / 2, TUBE_OD / 2
TUBE_LENGTH = 69.91e-3
TUBE_SEGMENTS = 32                  # collision boxes; bore and outside stay within 0.04 mm

# Bulk density (kg/m^3) and dry sliding friction. Object geoms get contact
# priority, so these friction values (not the table's or the fingers') are used.
# Printed parts with partial infill are lighter than bulk: set mass= once weighed.
MATERIALS = {
    "ABS": dict(density=1040.0, friction=0.45),
    "PLA": dict(density=1240.0, friction=0.35),
}
# Stiffer than MuJoCo's default contact (solref 0.02): under an 11 N grip the default let
# each finger sink ~1 mm into a part. 0.004 s is the stable minimum (2 x timestep).
STIFF_SOLREF, STIFF_SOLIMP = [0.004, 1.0], [0.95, 0.99, 0.001, 0.5, 2.0]
HEX_ROD = dict(material="ABS", rgba=[0.05, 0.05, 0.05, 1], mass=None,
               xy=(0.33, -0.150), yaw_deg=0.0)      # flat, along x, under the right gripper (straight-down pinch reaches x 0.32-0.34)
TUBE = dict(material="PLA", rgba=[0.10, 0.62, 0.20, 1], mass=None,
            xy=(0.41, 0.150))                       # standing, 12 mm past the left fingertips (side grasp reaches to x 0.44)

# Real D405 colour stream (serial 260322270850), as streamed by
# fp_realsense_direct.py and saved in data/recordings/*/meta.json.
# MuJoCo renders an ideal pinhole, so the small Brown-Conrady distortion is not modelled.
CAM_WIDTH, CAM_HEIGHT = 848, 480
CAM_FX, CAM_FY = 436.36669921875, 435.1441650390625
CAM_CX, CAM_CY = 422.4356994628906, 245.48641967773438
CAM_PIXEL_PITCH = 3e-6              # only sets the sensor size; intrinsics are in pixels
D405_SIZE = (0.042, 0.042, 0.023)   # housing, drawn behind the optical centre

# Camera extrinsics per arm, in the TCP frame. The left D405 sits on the same
# bracket mounted the same way, and both Dex1 grippers have identical frames, so
# it starts from the right calibration. Replace it with the left arm's
# solve_hand_eye.py result once that exists (same intrinsics assumed too).
T_TCP_CAM = {"right": T_tcp_cam, "left": T_tcp_cam}

# Position servos, matched by joint-name substring (first match wins).
# (kp, joint damping, armature)
GAINS = [
    ("dex1_finger", (2000.0, 20.0, 0.001)),
    ("ankle",       (100.0, 2.0, 0.01)),
    ("hip",         (300.0, 5.0, 0.01)),
    ("knee",        (300.0, 5.0, 0.01)),
    ("waist",       (300.0, 5.0, 0.01)),
    ("wrist",       (40.0, 1.0, 0.01)),
    ("shoulder",    (100.0, 3.0, 0.01)),
    ("elbow",       (100.0, 3.0, 0.01)),
]


def orthonormalize(R):
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def mat2quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return q


def T_base_cam_optical(T_tcp_cam):
    """Camera optical frame in {side}_dex1_base_link, exactly as view_camera.py builds it."""
    T_offset = np.eye(4)
    T_offset[0, 3] = OFFSET_X
    T = T_offset @ T_tcp_cam
    R = orthonormalize(T[:3, :3])
    drift = np.degrees(np.arccos(np.clip((np.trace(R.T @ T[:3, :3]) - 1) / 2, -1, 1)))
    T[:3, :3] = R
    return T, drift


def add_polygon(verts, faces, pts):
    """Append a planar polygon (CCW seen from outside) with its own vertices, fan-triangulated."""
    base = len(verts)
    verts.extend(pts)
    faces.extend([base, base + i, base + i + 1] for i in range(1, len(pts) - 1))


def hex_prism_mesh(side, length):
    """Hexagonal prism along z, flats facing +-y. Every face has its own vertices so edges stay sharp."""
    ang = np.radians(np.arange(6) * 60.0)
    ring = np.c_[side * np.cos(ang), side * np.sin(ang)]
    z0, z1 = -length / 2, length / 2
    verts, faces = [], []
    add_polygon(verts, faces, [(x, y, z1) for x, y in ring])
    add_polygon(verts, faces, [(x, y, z0) for x, y in ring[::-1]])
    for i in range(6):
        (xa, ya), (xb, yb) = ring[i], ring[(i + 1) % 6]
        add_polygon(verts, faces, [(xa, ya, z0), (xb, yb, z0), (xb, yb, z1), (xa, ya, z1)])
    return np.array(verts), np.array(faces)


def tube_mesh(r_in, r_out, length, n=96):
    """Hollow cylinder along z: smooth walls, flat annular end faces."""
    ang = 2 * np.pi * np.arange(n) / n
    c, s = np.cos(ang), np.sin(ang)
    verts, faces = [], []

    def ring(r, z):
        base = len(verts)
        verts.extend(zip(r * c, r * s, np.full(n, z)))
        return base

    z0, z1 = -length / 2, length / 2
    ob, ot, ib, it = ring(r_out, z0), ring(r_out, z1), ring(r_in, z0), ring(r_in, z1)
    bo, bi, to, ti = ring(r_out, z0), ring(r_in, z0), ring(r_out, z1), ring(r_in, z1)
    for i in range(n):
        j = (i + 1) % n
        faces += [[ob + i, ob + j, ot + j], [ob + i, ot + j, ot + i]]   # outer wall
        faces += [[ib + i, it + j, ib + j], [ib + i, it + i, it + j]]   # bore, facing the axis
        faces += [[to + i, to + j, ti + j], [to + i, ti + j, ti + i]]   # top
        faces += [[bo + i, bi + j, bo + j], [bo + i, bi + i, bi + j]]   # bottom
    return np.array(verts), np.array(faces)


def yaw_quat(yaw):
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def yaw_mat(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def add_hex_rod(spec, cfg):
    mat = MATERIALS[cfg["material"]]
    area = 1.5 * np.sqrt(3) * HEX_SIDE ** 2
    m = cfg["mass"] or mat["density"] * area * HEX_LENGTH
    i_axis = m * 5 / 12 * HEX_SIDE ** 2
    i_cross = m * (5 / 24 * HEX_SIDE ** 2 + HEX_LENGTH ** 2 / 12)

    verts, faces = hex_prism_mesh(HEX_SIDE, HEX_LENGTH)
    spec.add_mesh(name="hex_rod", uservert=verts.ravel(), userface=faces.ravel())

    # Rod axis (local z) horizontal along yaw, a flat (local -y) on the table.
    R0 = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
    R = yaw_mat(np.radians(cfg["yaw_deg"])) @ R0
    across_flats = np.sqrt(3) * HEX_SIDE
    body = spec.worldbody.add_body(name="hex_rod", pos=[*cfg["xy"], TABLE_TOP_Z + across_flats / 2],
                                   quat=mat2quat(R))
    body.add_freejoint(name="hex_rod_free")
    body.explicitinertial = True
    body.mass, body.inertia = m, [i_cross, i_cross, i_axis]
    body.ipos, body.iquat = [0, 0, 0], [1, 0, 0, 0]     # MjSpec otherwise copies pos/quat here
    body.add_geom(name="hex_rod", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="hex_rod",
                  rgba=cfg["rgba"], group=2, priority=1, condim=4,
                  friction=[mat["friction"], 0.003, 0.0001], solref=STIFF_SOLREF, solimp=STIFF_SOLIMP)
    body.add_site(name="hex_rod_center", size=[0.003], group=4)
    return m


def add_tube(spec, cfg):
    mat = MATERIALS[cfg["material"]]
    r2 = TUBE_R_OUT ** 2 + TUBE_R_IN ** 2
    m = cfg["mass"] or mat["density"] * np.pi * (TUBE_R_OUT ** 2 - TUBE_R_IN ** 2) * TUBE_LENGTH
    i_axis = m * r2 / 2
    i_cross = m * (3 * r2 + TUBE_LENGTH ** 2) / 12

    verts, faces = tube_mesh(TUBE_R_IN, TUBE_R_OUT, TUBE_LENGTH)
    spec.add_mesh(name="tube", uservert=verts.ravel(), userface=faces.ravel())

    body = spec.worldbody.add_body(name="tube", pos=[*cfg["xy"], TABLE_TOP_Z + TUBE_LENGTH / 2])
    body.add_freejoint(name="tube_free")
    body.explicitinertial = True
    body.mass, body.inertia = m, [i_cross, i_cross, i_axis]
    body.ipos, body.iquat = [0, 0, 0], [1, 0, 0, 0]     # MjSpec otherwise copies pos/quat here
    # MuJoCo collides with a mesh's convex hull, which would fill the bore, so the
    # exact mesh is visual only and a ring of boxes does the colliding. Their
    # inner faces form a polygon with inradius r_in, their outer faces one with r_out.
    body.add_geom(name="tube_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="tube",
                  rgba=cfg["rgba"], group=2, contype=0, conaffinity=0)
    half_w = TUBE_R_OUT * np.tan(np.pi / TUBE_SEGMENTS)
    r_mid = (TUBE_R_IN + TUBE_R_OUT) / 2
    for k in range(TUBE_SEGMENTS):
        a = 2 * np.pi * k / TUBE_SEGMENTS
        body.add_geom(name=f"tube_col{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[(TUBE_R_OUT - TUBE_R_IN) / 2, half_w, TUBE_LENGTH / 2],
                      pos=[r_mid * np.cos(a), r_mid * np.sin(a), 0], quat=yaw_quat(a),
                      rgba=cfg["rgba"], group=3, priority=1, condim=4,
                      friction=[mat["friction"], 0.003, 0.0001], solref=STIFF_SOLREF, solimp=STIFF_SOLIMP)
    body.add_site(name="tube_center", size=[0.003], group=4)
    return m


def urdf_efforts():
    root = ET.parse(URDF).getroot()
    return {j.get("name"): float(j.find("limit").get("effort"))
            for j in root.iter("joint") if j.find("limit") is not None}


def load_robot():
    txt = URDF.read_text()
    compiler = (f'<mujoco><compiler meshdir="{MESH_DIR}" strippath="true" '
                f'discardvisual="false" fusestatic="false" balanceinertia="true"/></mujoco>')
    txt, n = re.subn(r"<mujoco>.*?</mujoco>", compiler, txt, flags=re.S)
    if n == 0:
        txt = txt.replace(">", ">" + compiler, 1)
    return mujoco.MjSpec.from_string(txt)


def make_robot_spec(modelname, wrist_cams=("right", "left")):
    """The robot half of a scene: the G1 + Dex1 welded at PELVIS_Z with position
    servos, coupled fingers, a TCP site on each gripper and the hand-eye
    calibrated D405 on the wrists named in wrist_cams, plus the physics and
    visual options. g1_tibial_scene/build_scene.py builds on this too (with its
    own camera), so a change here (gains, hand-eye) reaches both scenes.
    Returns (spec, cam_T) with cam_T[side] the optical frame in {side}_dex1_base_link."""
    spec = load_robot()
    spec.modelname = modelname
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # Elliptic cones with a high impratio make friction stiff enough to hold a
    # grasp: a lifted tube slips 0.5 mm instead of 4 mm with the default settings.
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0

    vis = spec.visual
    vis.global_.offwidth, vis.global_.offheight = 1920, 1080
    vis.global_.azimuth, vis.global_.elevation = 150, -20
    vis.headlight.ambient = [0.3, 0.3, 0.3]
    vis.headlight.diffuse = [0.5, 0.5, 0.5]
    vis.map.znear = 0.005           # D405 min range is ~7 cm; keep near-plane clipping out of view

    # URDF visuals come in as group 1 / collisions as group 0. Show visuals,
    # hide collision meshes (group 3) so they do not z-fight with the visuals.
    for g in spec.geoms:
        if g.contype == 0 and g.conaffinity == 0:
            g.group = 2
        else:
            g.group = 3

    pelvis = spec.body("pelvis")
    pelvis.pos = [0, 0, PELVIS_Z]
    for b in spec.bodies:
        if b.name != "world":
            b.gravcomp = 1.0

    efforts = urdf_efforts()
    for j in spec.joints:
        kp, damping, armature = next(v for k, v in GAINS if k in j.name)
        j.damping[0], j.armature = damping, armature
        if "dex1_finger_joint_2" in j.name:
            continue                 # driven by the equality below
        act = spec.add_actuator(name=j.name.replace("_joint", ""), target=j.name,
                                trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=kp)
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.ctrlrange = j.range
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange = [-efforts[j.name], efforts[j.name]]

    # Each Dex1 is one motor: finger 2 mirrors finger 1.
    # The real fingers share a rigid linkage; with the default soft constraint finger 2
    # gave way by up to 3 mm under an 11 N squeeze, so finger 1 shoved the part 1.5 mm.
    for side in ("left", "right"):
        spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT,
                          name=f"{side}_dex1_coupling",
                          name1=f"{side}_dex1_finger_joint_2", name2=f"{side}_dex1_finger_joint_1",
                          data=[0, 1, 0, 0, 0] + [0] * 6,
                          solref=STIFF_SOLREF, solimp=STIFF_SOLIMP)

    # TCP and wrist camera on each gripper, rigid on {side}_dex1_base_link.
    cam_T = {}
    for side in ("right", "left"):
        gripper = spec.body(f"{side}_dex1_base_link")
        gripper.add_site(name=f"{side}_tcp", pos=[OFFSET_X, 0, 0], size=[0.004], group=4,
                         rgba=[1, 0.2, 0.2, 1])
        if side not in wrist_cams:
            continue
        T_cam, drift = T_base_cam_optical(T_TCP_CAM[side])
        cam_T[side] = T_cam
        add_d405(gripper, f"{side}_wrist_cam", f"{side}_d405_housing", T_cam)
    return spec, cam_T


def add_d405(parent, cam_name, housing_name, T_parent_optical):
    """A D405 rigid on `parent`, its OpenCV optical frame (+Z forward, +X right,
    +Y down) at T_parent_optical. Adds body and site {cam_name}_optical, the
    housing box drawn behind the optical centre, and the camera {cam_name} with
    the real colour intrinsics."""
    cam_body = parent.add_body(name=f"{cam_name}_optical", pos=T_parent_optical[:3, 3],
                               quat=mat2quat(T_parent_optical[:3, :3]))
    cam_body.gravcomp = 1.0
    cam_body.add_site(name=f"{cam_name}_optical", size=[0.003], group=4,
                      rgba=[0.2, 0.4, 1, 1])
    cam_body.add_geom(name=housing_name, type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[s / 2 for s in D405_SIZE],
                      pos=[0, 0, -D405_SIZE[2] / 2 - 0.001],
                      contype=0, conaffinity=0, group=2, mass=0,
                      rgba=[0.15, 0.15, 0.17, 1])
    # MuJoCo cameras look along -Z with +Y up: 180 deg about X from the optical frame.
    cam = cam_body.add_camera(name=cam_name, quat=[0, 1, 0, 0])
    cam.resolution = [CAM_WIDTH, CAM_HEIGHT]
    cam.sensor_size = [CAM_WIDTH * CAM_PIXEL_PITCH, CAM_HEIGHT * CAM_PIXEL_PITCH]
    cam.focal_pixel = [CAM_FX, CAM_FY]
    # MuJoCo's principal offset is measured from the image centre with the opposite
    # sign to OpenCV's (cx, cy), and its pixel centres sit at +0.5. Checked by
    # rendering markers: they land within 0.2 px of K @ p.
    cam.principal_pixel = [CAM_WIDTH / 2 - CAM_CX - 0.5, CAM_HEIGHT / 2 - CAM_CY - 0.5]
    return cam_body


def add_environment(spec):
    """Floor, lights and the table (top at TABLE_TOP_Z, near edge at TABLE_NEAR_X)."""
    spec.add_texture(name="skybox", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.3, 0.5, 0.7], rgb2=[0, 0, 0], width=512, height=3072)
    spec.add_texture(name="groundplane", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3],
                     mark=mujoco.mjtMark.mjMARK_EDGE, markrgb=[0.8, 0.8, 0.8],
                     width=300, height=300)
    floor_mat = spec.add_material(name="groundplane", texrepeat=[5, 5], texuniform=True,
                                  reflectance=0.2)
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "groundplane"
    spec.add_material(name="table_top", rgba=[0.62, 0.48, 0.33, 1], reflectance=0.05)
    spec.add_material(name="table_leg", rgba=[0.25, 0.25, 0.27, 1])

    world = spec.worldbody
    directional = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    world.add_light(name="key", pos=[0.8, -0.6, 2.5], dir=[-0.3, 0.2, -1],
                    type=directional, diffuse=[0.6, 0.6, 0.6], castshadow=True)
    world.add_light(name="fill", pos=[-1.0, 1.0, 2.5], dir=[0.4, -0.4, -1],
                    type=directional, diffuse=[0.25, 0.25, 0.25], castshadow=False)
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                   material="groundplane")

    table = world.add_body(name="table",
                           pos=[TABLE_NEAR_X + TABLE_DEPTH / 2, TABLE_CENTER_Y, TABLE_TOP_Z])
    table.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[TABLE_DEPTH / 2, TABLE_WIDTH / 2, TABLE_THICKNESS / 2],
                   pos=[0, 0, -TABLE_THICKNESS / 2], material="table_top", friction=[1, 0.005, 0.0001])
    leg_h = TABLE_TOP_Z - TABLE_THICKNESS
    for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        table.add_geom(name=f"table_leg{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                       size=[0.02, 0.02, leg_h / 2],
                       pos=[sx * (TABLE_DEPTH / 2 - 0.04), sy * (TABLE_WIDTH / 2 - 0.04),
                            -TABLE_THICKNESS - leg_h / 2],
                       material="table_leg")
    table.add_site(name="table_top_center", pos=[0, 0, 0], size=[0.005], group=4)


def robot_home_qpos(model):
    """qpos0 with every robot joint at zero (the configuration view_camera.py
    visualises) and every free body where it was placed."""
    robot_dofs = np.zeros(model.nq, bool)
    for j in range(model.njnt):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            robot_dofs[model.jnt_qposadr[j]] = True
    qpos = model.qpos0.copy()
    qpos[robot_dofs] = 0.0
    return qpos


def write_xml(spec, out_xml, header, meshdir=MESH_DIR):
    """Save the spec with meshdir made relative to out_xml, so the scene file moves with the repo."""
    xml = spec.to_xml()
    rel_meshdir = Path(os.path.relpath(meshdir, out_xml.parent))
    xml = xml.replace(f'meshdir="{meshdir}/"', f'meshdir="{rel_meshdir}/"')
    xml = xml.replace(f'meshdir="{meshdir}"', f'meshdir="{rel_meshdir}"')
    out_xml.write_text(header + xml)


def build():
    spec, cam_T = make_robot_spec("g1_dex1_wristcam")
    add_environment(spec)

    rod_mass = add_hex_rod(spec, HEX_ROD)
    tube_mass = add_tube(spec, TUBE)

    # "home": robot at the all-zero configuration view_camera.py visualises,
    # objects at their initial poses on the table.
    model = spec.compile()
    spec.add_key(name="home", qpos=robot_home_qpos(model), ctrl=np.zeros(model.nu))
    model = spec.compile()

    header = ("<!-- Generated by build_scene.py from "
              f"{URDF.relative_to(REPO)} and the hand-eye result in view_camera.py.\n"
              "     Do not edit by hand; change build_scene.py and re-run it. -->\n")
    write_xml(spec, OUT_XML, header)
    print(f"Wrote {OUT_XML.relative_to(REPO)}  (nq={model.nq}, nu={model.nu}, "
          f"ncam={model.ncam})")
    drift = T_base_cam_optical(T_TCP_CAM["left"])[1]
    print(f"T_tcp_cam rotation re-orthonormalised (moved {drift:.4f} deg)")
    print(f"hex_rod {HEX_ROD['material']} {rod_mass * 1000:.2f} g, "
          f"tube {TUBE['material']} {tube_mass * 1000:.2f} g")
    return cam_T


def check(cam_T):
    """Compare each compiled camera against view_camera.py's yourdfpy chain."""
    import yourdfpy

    model = mujoco.MjModel.from_xml_path(str(OUT_XML))
    data = mujoco.MjData(model)
    urdf = yourdfpy.URDF.load(str(URDF), build_scene_graph=True, load_meshes=False)
    T_world_pelvis = np.eye(4)
    T_world_pelvis[2, 3] = PELVIS_Z
    flip = np.diag([1.0, -1.0, -1.0])

    for side, T_base_cam in cam_T.items():
        rng = np.random.default_rng(0)
        arm = [f"{side}_{n}_joint" for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw",
                                             "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
        bid = model.body(f"{side}_wrist_cam_optical").id
        cid = model.camera(f"{side}_wrist_cam").id
        worst_p = worst_r = 0.0
        for trial in range(6):
            mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
            cfg = {}
            if trial:
                for n in arm:
                    jid = model.joint(n).id
                    lo, hi = model.jnt_range[jid]
                    cfg[n] = rng.uniform(0.6 * lo, 0.6 * hi)
                    data.qpos[model.jnt_qposadr[jid]] = cfg[n]
            mujoco.mj_forward(model, data)
            urdf.update_cfg(cfg or {n: 0.0 for n in arm})
            T_ref = T_world_pelvis @ urdf.get_transform(f"{side}_dex1_base_link") @ T_base_cam

            R_body = data.xmat[bid].reshape(3, 3)
            R_cam = data.cam_xmat[cid].reshape(3, 3) @ flip     # MuJoCo camera -> optical
            for R in (R_body, R_cam):
                c = np.clip((np.trace(R.T @ T_ref[:3, :3]) - 1) / 2, -1, 1)
                worst_r = max(worst_r, np.degrees(np.arccos(c)))
            worst_p = max(worst_p, np.linalg.norm(data.xpos[bid] - T_ref[:3, 3]),
                          np.linalg.norm(data.cam_xpos[cid] - T_ref[:3, 3]))
        print(f"{side}_wrist_cam vs yourdfpy chain over 6 arm configs: "
              f"max {worst_p * 1000:.4f} mm, {worst_r:.4f} deg")

    sens = model.cam_sensorsize[cid]
    res = model.cam_resolution[cid]
    fx_mj = model.cam_intrinsic[cid][0] / sens[0] * res[0]
    fy_mj = model.cam_intrinsic[cid][1] / sens[1] * res[1]
    cx_mj = res[0] / 2 - 0.5 - model.cam_intrinsic[cid][2] / sens[0] * res[0]
    cy_mj = res[1] / 2 - 0.5 - model.cam_intrinsic[cid][3] / sens[1] * res[1]
    print(f"Compiled K: fx={fx_mj:.3f} fy={fy_mj:.3f} cx={cx_mj:.3f} cy={cy_mj:.3f} "
          f"@ {res[0]}x{res[1]}")


if __name__ == "__main__":
    check(build())
