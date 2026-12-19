#!/usr/bin/env python3
"""
Build the HV1V2 tibial-plate scene for hv1v2/tibial_base_plate_pick_place_VS.py:
the robot at a table with the tibial base plate seated in its fixture, as TWO
models of the same scene.

    ~/miniforge3/envs/tv/bin/python hv1v2/make_hv1v2_dex1_urdf.py     (once)
    ~/miniforge3/envs/tv/bin/python hv1v2/build_tibial_scene.py

Writes hv1v2/sim/hv1v2_tibial_ik.xml, hv1v2/sim/hv1v2_tibial_plant.xml and
hv1v2/renders/tibial_scene.png.

WHY TWO MODELS
On the real robot there are two of everything: the joint angles the controller
has COMMANDED, and the joint angles the arm is actually AT. The servo is
written around that difference (the push guard, the tracking figures, the
gravity feed-forward all exist because of it), so the simulation keeps it.

  the IK model     what the controller believes. The whole robot, every joint,
                   no physics: mink integrates joint velocities on it exactly
                   as on the G1. Its collision check is the robot against its
                   own body, and nothing else -- the same as the G1's on the
                   real robot, where the table and the parts are not in the
                   model either.
  the plant        the robot. MuJoCo physics: the right arm's seven joints and
                   the two fingers are driven by joint-level position servos,
                   every other joint is welded at its home angle, and the hand
                   touches the table, the fixture and the plate through real
                   contact.

THE PLANT'S MOTORS ARE THE ROBOT'S
Each arm joint gets a position servo -- PD at the joint, run every physics
step, as the drives do at 1 kHz -- with the gains the robot itself uses for
its arms (the robot's SDK, merai_manip/joints.py, the same numbers as its
merai_mode.yaml READY gains): kp 200 / kd 12 on the shoulder, elbow and wrist
roll, 100 / 6 on the wrist pitch and yaw, torque limited to the drives' 43 /
20 / 10.5 Nm. The joints carry the damping, rotor inertia and friction the
SDK's own MuJoCo model gives every joint (1 Nm s/rad, 0.01 kg m^2, 0.1 Nm).
The arm's own weight is cancelled by a feed-forward (MuJoCo's gravcomp on the
arm's bodies); the SDK can send one too, and the servo file adds the plate's.

STILL ASSUMED: the jaws. The SDK drives Inspire hands, not the Dex1, so it has
nothing for this gripper -- FINGER_* are estimates. So is the gravity model
being exact: the SDK notes the real shoulder roll and elbow need about 0.65 of
the model's torque.

THE SCENE IS NOT THE TELEOP SCENE'S
The taught grasp comes in level -- the gripper's axis horizontal, 43 mm above
whatever the fixture stands on -- so the forearm has to be level at the plate.
On this robot that puts the table at 1.04 m (searched over 0.95-1.08 m: 20.8
deg of joint margin there, 2.4 deg at 0.95 m), and it puts the fixture 85 mm
from the table's near edge: the wrist is 45 mm deep below the gripper's axis
(the G1's is 30), so over the table itself it would be 2 mm INTO the top.
The fixture faces so the hand comes in straight ahead.

Geometry of the parts: g1_tibial_scene/meshes (the visual meshes and the CoACD
convex pieces the plate-in-fixture scene already uses) and the contact settings
of g1_tibial_scene/build_scene.py, which seat the plate 0.4 mm proud of CAD.
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys
from pathlib import Path

import cv2
import mink
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import make_hv1v2_dex1_urdf as urdf
from teleop import goals
from teleop import hand_cam_mount as mount

OUT_IK = HERE / "sim" / "hv1v2_tibial_ik.xml"
OUT_PLANT = HERE / "sim" / "hv1v2_tibial_plant.xml"
RENDER = HERE / "renders" / "tibial_scene.png"
PART_MESHES = ROOT / "g1_tibial_scene" / "meshes"
PLATE, FIXTURE = "tibial_plate_6", "fixture"
OBJECT = "tibial_plate"

# --- the scene ----------------------------------------------------------------
TABLE_TOP = 1.04
FIXTURE_XY = (0.42, -0.32)                 # the fixture's (= the seated plate's) CAD origin
HEADING_DEG = 0.0                          # the way the hand comes in: 0 = straight ahead (+x)
EDGE_TO_FIXTURE = 0.085                    # table's near edge to the fixture's origin
TABLE_HALF = np.array([0.30, 0.55, 0.02])
HOME_BACK, HOME_UP = 0.030, 0.100          # home TCP: this far behind and above the grasp
CAM_FOVY, CAM_W, CAM_H = 58.0, 848, 480
COLLISION_GROUP = 3

ARM = [f"right_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw",
                                    "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
FINGERS = ["right_dex1_finger_joint_1", "right_dex1_finger_joint_2"]
SEEDS = [{}, {"right_shoulder_pitch_joint": -0.3, "right_elbow_joint": 0.3},
         {"right_shoulder_pitch_joint": 0.3, "right_shoulder_roll_joint": -0.2, "right_elbow_joint": -0.3}]
LEFT_ARM_REST = {"left_shoulder_pitch_joint": 0.15, "left_shoulder_roll_joint": 0.12, "left_elbow_joint": 1.25}
HEAD_HOME = {"head_pitch_joint": 0.30}

# --- the plant's motors: the robot's own arm gains (see the module docstring) ---
MOTOR_KP = dict(shoulder_pitch=200.0, shoulder_roll=200.0, shoulder_yaw=200.0, elbow=200.0,
                wrist_roll=200.0, wrist_pitch=100.0, wrist_yaw=100.0)        # Nm/rad
MOTOR_KD = dict(shoulder_pitch=12.0, shoulder_roll=12.0, shoulder_yaw=12.0, elbow=12.0,
                wrist_roll=12.0, wrist_pitch=6.0, wrist_yaw=6.0)             # Nm s/rad
MOTOR_EFFORT = dict(shoulder_pitch=43.0, shoulder_roll=43.0, shoulder_yaw=43.0, elbow=43.0,
                    wrist_roll=20.0, wrist_pitch=10.5, wrist_yaw=10.5)       # Nm
# every joint of the SDK's MuJoCo model (pico/robot/hv1v2.xml, <default><joint .../>)
JOINT_DAMPING, JOINT_ARMATURE, JOINT_FRICTIONLOSS = 1.0, 0.01, 0.1
# the jaws are NOT from the SDK (it has no Dex1): estimates
FINGER_KP, FINGER_KV, FINGER_FORCE = 3000.0, 60.0, 20.0     # N/m, N s/m, N (the URDF's effort limit)

# --- contact (g1_tibial_scene/build_scene.py and g1_wristcam_scene's values) ---
TIMESTEP = 0.001
STIFF_SOLREF, STIFF_SOLIMP = [0.004, 1.0], [0.95, 0.99, 0.001, 0.5, 2.0]
PLATE_MASS = 0.150                          # weighed (teleop/payload_model.py)
# Friction is the larger of the two surfaces' values unless one has priority. The pads are rubber
# (1.0 against the plate's 0.4 -> 1.0). The plate in the pocket is polished metal on printed plastic,
# so the fixture's 0.2 is given priority there. Both are estimates, and this one matters: at 0.5
# the stem wedged in the pocket when lifted straight up, the hand rose 13 mm of a commanded 75 and
# 20 N of pull did not free it; at 0.2 the plate comes out with the hand and does not shift in the jaws.
PLATE_FRICTION, FIXTURE_FRICTION, PAD_FRICTION = 0.4, 0.2, 1.0
PLATE_RGBA = [137 / 255, 129 / 255, 125 / 255, 1]
FIXTURE_RGBA = [0.05, 0.05, 0.05, 1]
SETTLE_S = 1.0

TORSO_BODIES = ["pelvis", "waist_yaw_link", "waist_roll_link", "torso_link", "head_yaw_link", "head_pitch_link"]
LEG_BODIES = [f"{s}_{b}" for s in ("left", "right") for b in ("hip_pitch_link", "hip_roll_link", "hip_yaw_link", "knee_link")]


def mat2quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


def pose(pos, R):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(R, float).reshape(3, 3), pos
    return T


def fixture_pose():
    """The fixture standing on the table: its CAD frame (= the seated plate's) in the world."""
    import trimesh
    z0 = -float(trimesh.load(str(PART_MESHES / f"{FIXTURE}.stl"), force="mesh").bounds[0][2])
    yaw = np.radians(HEADING_DEG - 90.0)        # the plate's +Y is the way the hand comes in
    c, s = np.cos(yaw), np.sin(yaw)
    return pose([*FIXTURE_XY, TABLE_TOP + z0], [[c, -s, 0], [s, c, 0], [0, 0, 1]])


def grasp_tcp_pose():
    """Where the TCP is, in the world, at the taught grasp of the seated plate."""
    T_tcp_obj = mount.T_tcp_cam() @ goals.load_goal(OBJECT)
    return fixture_pose() @ np.linalg.inv(T_tcp_obj)


def home_tcp_pose():
    """
    Above the grasp, not behind it. The camera sits out past the fingertips
    looking BACK at the jaws, so a plate straight ahead of the hand is behind
    the lens: 120 mm behind the grasp the plate is 42 deg off the optical axis
    of a camera whose view ends at 29. Hovering over it puts it mid-image.
    """
    T = grasp_tcp_pose()
    T[:3, 3] += -HOME_BACK * T[:3, 0] + [0.0, 0.0, HOME_UP]
    return T


def table_centre():
    a = np.array([np.cos(np.radians(HEADING_DEG)), np.sin(np.radians(HEADING_DEG))])
    return np.array(FIXTURE_XY) + (TABLE_HALF[0] - EDGE_TO_FIXTURE) * a


def add_scene(spec, pelvis_z, physics):
    """Lights, floor, table, the teleop target marker and the two cameras."""
    spec.body("pelvis").pos = [0, 0, pelvis_z]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    spec.visual.headlight.ambient = [0.25, 0.25, 0.25]
    spec.visual.headlight.diffuse = [0.35, 0.35, 0.35]
    wb = spec.worldbody
    wb.add_light(pos=[1.0, -0.8, 3.0], dir=[-0.3, 0.3, -1], diffuse=[0.6, 0.6, 0.6], castshadow=True)
    wb.add_light(pos=[-0.8, 0.8, 2.8], dir=[0.3, -0.3, -1], diffuse=[0.25, 0.25, 0.25])
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], rgba=[0.30, 0.33, 0.38, 1])

    yaw = np.radians(HEADING_DEG)
    table = wb.add_body(name="table", pos=[*table_centre(), TABLE_TOP - TABLE_HALF[2]],
                        quat=mat2quat([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]))
    table.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=TABLE_HALF.tolist(),
                   rgba=[0.62, 0.58, 0.52, 1], friction=[0.6, 0.005, 0.0001])
    leg_h = (TABLE_TOP - 2 * TABLE_HALF[2]) / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            table.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.02, leg_h],
                           pos=[sx * (TABLE_HALF[0] - 0.03), sy * (TABLE_HALF[1] - 0.03), -TABLE_HALF[2] - leg_h],
                           rgba=[0.25, 0.25, 0.28, 1], contype=0, conaffinity=0)

    target = wb.add_body(name="tcp_target", mocap=True)
    target.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.008, 0, 0], rgba=[1.0, 0.55, 0.0, 0.7],
                    contype=0, conaffinity=0)
    for axis, rgba in ((0, [0.9, 0.1, 0.1, 0.8]), (1, [0.1, 0.8, 0.1, 0.8]), (2, [0.1, 0.3, 0.9, 0.8])):
        end = [0.0, 0.0, 0.0]
        end[axis] = 0.045
        target.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, *end], size=[0.003, 0, 0],
                        rgba=rgba, contype=0, conaffinity=0)

    import build_teleop_scene as teleop_scene
    centre, look = teleop_scene.head_camera_pose()
    x_img = np.array([0.0, -1.0, 0.0])
    spec.body("head_d435i_link").add_camera(
        name="head_cam", pos=centre.tolist(), fovy=CAM_FOVY, resolution=[CAM_W, CAM_H],
        quat=mat2quat(np.column_stack([x_img, np.cross(-look, x_img), -look])).tolist())
    spec.body(f"{urdf.CAMERA_ARM}_hand_cam_optical").add_camera(name="hand_cam", quat=[0, 1, 0, 0], fovy=CAM_FOVY,
                                                                resolution=[CAM_W, CAM_H])
    if not physics:
        for g in spec.geoms:                       # the hulls are what the IK avoids, not what is drawn
            if g.name not in ("floor", "table") and (g.contype or g.conaffinity):
                g.group = COLLISION_GROUP


# --- the IK model -------------------------------------------------------------

def build_ik(pelvis_z):
    spec = urdf.load_spec()
    spec.modelname = "hv1v2_tibial_ik"
    add_scene(spec, pelvis_z, physics=False)
    return spec


def ik_to(model, cfg, T, freeze, limits, iters=1500):
    task = mink.FrameTask("right_tcp", "site", position_cost=1.0, orientation_cost=1.0, lm_damping=1e-2)
    task.set_target(mink.SE3.from_matrix(T))
    posture = mink.PostureTask(model, cost=1e-3)
    posture.set_target_from_configuration(cfg)
    for _ in range(iters):
        err = task.compute_error(cfg)
        if np.linalg.norm(err[:3]) < 2e-4 and np.linalg.norm(err[3:]) < np.deg2rad(0.1):
            break
        vel = mink.solve_ik(cfg, [task, posture], 0.01, "daqp", damping=1e-3, limits=limits, constraints=[freeze])
        cfg.integrate_inplace(vel, 0.01)
    err = task.compute_error(cfg)
    return float(np.linalg.norm(err[:3])), float(np.degrees(np.linalg.norm(err[3:])))


def arm_margin(model, q):
    worst = (np.inf, None)
    for j in ARM:
        jid = model.joint(j).id
        lo, hi = model.jnt_range[jid]
        v = q[model.jnt_qposadr[jid]]
        if min(v - lo, hi - v) < worst[0]:
            worst = (min(v - lo, hi - v), j)
    return worst


def solve_home(model):
    """
    The home posture, chosen over the whole job rather than at home alone: a
    seed must reach home, the standoff, the grasp and the lift-out one after
    the other, and the one with the most joint margin over all four is kept.
    """
    arm_dofs = {int(model.jnt_dofadr[model.joint(j).id]) for j in ARM}
    freeze = mink.DofFreezingTask(model, dof_indices=[i for i in range(model.nv) if i not in arm_dofs])
    limits = [mink.ConfigurationLimit(model)]
    grip_open = float(model.jnt_range[model.joint(FINGERS[0]).id][1]) - 0.0005
    Tg = grasp_tcp_pose()

    def moved(back, up):
        T = Tg.copy()
        T[:3, 3] += -back * Tg[:3, 0] + [0.0, 0.0, up]
        return T

    route = [("home", home_tcp_pose()), ("standoff", moved(0.050, 0.025)), ("grasp", Tg), ("lifted 70 mm", moved(0.0, 0.070))]
    best = None
    for seed_id, seed in enumerate(SEEDS):
        cfg = mink.Configuration(model)
        q = cfg.q.copy()
        for joint, value in {**seed, **LEFT_ARM_REST, **HEAD_HOME}.items():
            q[model.jnt_qposadr[model.joint(joint).id]] = value
        for side in ("left", "right"):
            for k in (1, 2):
                q[model.jnt_qposadr[model.joint(f"{side}_dex1_finger_joint_{k}").id]] = grip_open
        cfg.update(q)
        margin, ok, q_home, notes = (np.inf, None), True, None, []
        for name, T in route:
            e = ik_to(model, cfg, T, freeze, limits)
            if name == "home":
                q_home = cfg.q.copy()
            m = arm_margin(model, cfg.q)
            margin = min(margin, m, key=lambda x: x[0])
            ok &= e[0] < 1e-3 and e[1] < 0.5
            notes.append(f"{name} {e[0]*1e3:.1f} mm")
        print(f"  seed {seed_id}: " + ", ".join(notes) + f" | least margin {np.degrees(margin[0]):.1f} deg "
              f"({margin[1].replace('right_', '').replace('_joint', '')}){'' if ok else '  [not reached]'}")
        if ok and (best is None or margin[0] > best["margin"]):
            best = dict(margin=margin[0], joint=margin[1], q=q_home, seed=seed_id)
    assert best is not None, "no posture reaches home, the standoff, the grasp and the lift"
    return best


# --- the plant ----------------------------------------------------------------

def weld_all_but(spec, keep, model_ik, q_home):
    """
    Delete every joint not in `keep`, leaving its body where the joint's home
    angle put it. A URDF joint sits at its child body's origin, so a hinge at
    angle q about axis a is the body's own frame turned by (a, q).
    """
    for joint in list(spec.joints):
        if joint.name in keep:
            continue
        q = float(q_home[model_ik.jnt_qposadr[model_ik.joint(joint.name).id]])
        body = joint.parent
        if joint.type == mujoco.mjtJoint.mjJNT_HINGE:
            dq, out = np.zeros(4), np.zeros(4)
            mujoco.mju_axisAngle2Quat(dq, np.asarray(joint.axis, float), q)
            mujoco.mju_mulQuat(out, np.asarray(body.quat, float), dq)
            body.quat = out
        elif joint.type == mujoco.mjtJoint.mjJNT_SLIDE:
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, np.asarray(body.quat, float))
            body.pos = np.asarray(body.pos, float) + R.reshape(3, 3) @ np.asarray(joint.axis, float) * q
        spec.delete(joint)


def body_chain(body):
    out = []
    while body is not None and body.name != "world":
        out.append(body.name)
        body = body.parent
    return out


def add_part(spec, parent, name, rgba, **contact):
    """One part: its visual mesh (group 2) and its convex pieces for contact (group 3)."""
    spec.add_material(name=name, rgba=rgba, specular=0.5, shininess=0.6, reflectance=0.15 if name == PLATE else 0.0)
    spec.add_mesh(name=name, file=str(PART_MESHES / f"{name}.stl"))
    parent.add_geom(name=f"{name}_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, material=name,
                    group=2, contype=0, conaffinity=0, mass=0)
    hulls = sorted(PART_MESHES.glob(f"{name}_hull*.stl"))
    assert hulls, f"no convex pieces for {name} in {PART_MESHES}"
    for path in hulls:
        spec.add_mesh(name=path.stem, file=str(path))
        parent.add_geom(name=path.stem, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=path.stem, rgba=rgba,
                        group=COLLISION_GROUP, **contact)
    return len(hulls)


def plate_inertia():
    import trimesh
    m = trimesh.load(str(PART_MESHES / f"{PLATE}.stl"), force="mesh")
    scale = PLATE_MASS / m.mass
    I = m.moment_inertia * scale
    return m.center_mass, [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]


def build_plant(pelvis_z, model_ik, q_home):
    spec = urdf.load_spec()
    spec.modelname = "hv1v2_tibial_plant"
    for mesh in spec.meshes:                         # absolute, so the parts' meshes can live elsewhere
        mesh.file = str(urdf.OUT_MESHES / mesh.file)
    spec.meshdir = ""
    add_scene(spec, pelvis_z, physics=True)
    weld_all_but(spec, set(ARM + FINGERS), model_ik, q_home)

    # Who touches what. A geom pair collides when one's contype meets the other's conaffinity.
    #   the world (table, fixture, plate) and the welded body   contype 1, conaffinity 1
    #   the right forearm, wrist, hand, mount and camera        contype 0, conaffinity 1
    #   the right upper arm                                     neither
    # so the hand feels the world and the robot's own body, the plate feels everything, and no two
    # links of the arm push on each other: each is the convex hull of its whole mesh, neighbours
    # overlap, and letting them collide would wrench the joints apart. The upper arm is left out
    # for the same reason -- its hull overlaps the torso's at the shoulder -- and stays off the
    # body by the IK's 20 mm instead.
    moving = set()
    for joint in spec.joints:
        moving.add(joint.parent.name)
    forearm_root = "right_elbow_link"
    for g in spec.geoms:
        if g.name in ("floor", "table") or not (g.contype or g.conaffinity):
            continue
        chain = body_chain(g.parent)
        g.group = COLLISION_GROUP
        if forearm_root in chain:
            g.contype, g.conaffinity = 0, 1
            g.solref, g.solimp = STIFF_SOLREF, STIFF_SOLIMP
            if "dex1_finger" in g.parent.name:
                g.friction, g.condim = [PAD_FRICTION, 0.005, 0.0001], 4
        elif any(b in moving for b in chain):
            g.contype, g.conaffinity = 0, 0
        else:
            g.contype, g.conaffinity = 1, 1

    # the arm: rotor inertia, and its own weight cancelled (the feed-forward)
    for body in spec.bodies:
        if "right_shoulder_pitch_link" in body_chain(body):
            body.gravcomp = 1.0
    for j in ARM:
        spec.joint(j).armature = JOINT_ARMATURE
        spec.joint(j).damping = [JOINT_DAMPING, 0.0, 0.0]
        spec.joint(j).frictionloss = JOINT_FRICTIONLOSS
    for j in FINGERS:
        spec.joint(j).damping = [2.0, 0.0, 0.0]
    # one motor drives both jaws through a rack, so they cannot move apart
    eq = spec.add_equality(name="dex1_jaws_together", type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT,
                           name1=FINGERS[0], name2=FINGERS[1])
    eq.data[:5] = [0.0, 1.0, 0.0, 0.0, 0.0]

    # the parts
    T_fix = fixture_pose()
    fixture = spec.worldbody.add_body(name="fixture", pos=T_fix[:3, 3], quat=mat2quat(T_fix[:3, :3]))
    n_fix = add_part(spec, fixture, FIXTURE, FIXTURE_RGBA, friction=[FIXTURE_FRICTION, 0.005, 0.0001],
                     priority=1, solref=STIFF_SOLREF, solimp=STIFF_SOLIMP)
    fixture.add_site(name="fixture_frame", size=[0.003, 0, 0], group=4)
    plate = spec.worldbody.add_body(name="tibial_plate", pos=T_fix[:3, 3], quat=mat2quat(T_fix[:3, :3]))
    plate.add_freejoint(name="tibial_plate_free")
    com, inertia = plate_inertia()
    plate.explicitinertial = True
    plate.mass, plate.ipos, plate.fullinertia = PLATE_MASS, com, inertia
    n_plate = add_part(spec, plate, PLATE, PLATE_RGBA, condim=4, friction=[PLATE_FRICTION, 0.003, 0.0001],
                       solref=STIFF_SOLREF, solimp=STIFF_SOLIMP)
    plate.add_site(name="tibial_plate_frame", size=[0.003, 0, 0], group=4)

    spec.option.timestep = TIMESTEP
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC       # with a high impratio, friction holds a part still
    spec.option.impratio = 10.0

    # motors: the robot's gains. The joint's own inertia at home is worked out only to report what
    # those gains make of it (natural frequency and damping ratio).
    model = spec.compile()
    data = mujoco.MjData(model)
    for j in ARM:
        data.qpos[model.jnt_qposadr[model.joint(j).id]] = q_home[model_ik.jnt_qposadr[model_ik.joint(j).id]]
    mujoco.mj_forward(model, data)
    M = np.zeros((model.nv, model.nv))
    for i in range(model.nv):                        # column by column: M e_i
        e, col = np.zeros(model.nv), np.zeros(model.nv)
        e[i] = 1.0
        mujoco.mj_mulM(model, data, col, e)
        M[:, i] = col
    gains = {}
    for j in ARM:
        short = j.replace("right_", "").replace("_joint", "")
        inertia_j = float(M[model.jnt_dofadr[model.joint(j).id], model.jnt_dofadr[model.joint(j).id]])
        kp, kv, effort = MOTOR_KP[short], MOTOR_KD[short], MOTOR_EFFORT[short]
        gains[short] = (inertia_j, kp, kv, effort)
        lo, hi = model.jnt_range[model.joint(j).id]
        act = spec.add_actuator(name=short, target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.gaintype, act.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0], act.biasprm[1], act.biasprm[2] = kp, -kp, -kv
        act.ctrllimited, act.ctrlrange = True, [lo, hi]
        act.forcelimited, act.forcerange = True, [-effort, effort]
    for k, j in enumerate(FINGERS, 1):
        lo, hi = model.jnt_range[model.joint(j).id]
        act = spec.add_actuator(name=f"finger_{k}", target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.gaintype, act.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0], act.biasprm[1], act.biasprm[2] = FINGER_KP, -FINGER_KP, -FINGER_KV
        act.ctrllimited, act.ctrlrange = True, [lo, hi]
        act.forcelimited, act.forcerange = True, [-FINGER_FORCE, FINGER_FORCE]
    return spec, gains, n_fix, n_plate


def settle(model, q_arm, grip):
    """Home: arm at its home angles and held there, jaws open, plate dropped into the pocket."""
    data = mujoco.MjData(model)
    for j, q in zip(ARM, q_arm):
        data.qpos[model.jnt_qposadr[model.joint(j).id]] = q
    for j in FINGERS:
        data.qpos[model.jnt_qposadr[model.joint(j).id]] = grip
    data.ctrl[:] = [*q_arm, grip, grip]
    while data.time < SETTLE_S:
        mujoco.mj_step(model, data)
    return data


def render_preview(model, data):
    def free_cam(lookat, distance, azimuth, elevation):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        return cam

    plate = data.body("tibial_plate").xpos.copy()
    mid = (data.site("right_tcp").xpos + plate) / 2
    views = [("overview", free_cam([0.30, -0.05, 1.10], 2.6, 140, -15)),
             ("the hand over the plate", free_cam(mid, 0.75, 120, -20)),
             ("from the robot's right", free_cam(mid, 0.75, 90, -5)),
             ("head_cam (D435i)", "head_cam"),
             ("hand_cam (D405): the plate in its fixture", "hand_cam"),
             ("plate and fixture, contact shapes", free_cam(plate, 0.30, 60, -30))]
    tiles = []
    with mujoco.Renderer(model, 480, 640) as r:
        for i, (label, cam) in enumerate(views):
            opt = mujoco.MjvOption()
            if i == 5:
                opt.geomgroup[:] = 0
                opt.geomgroup[0] = opt.geomgroup[COLLISION_GROUP] = 1
            r.update_scene(data, camera=cam, scene_option=opt)
            img = np.ascontiguousarray(r.render()[..., ::-1])
            cv2.rectangle(img, (0, 0), (640, 28), (0, 0, 0), -1)
            cv2.putText(img, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(img)
    RENDER.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(RENDER), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))


def main():
    if not urdf.OUT_URDF.exists():
        sys.exit(f"{urdf.OUT_URDF} is missing; run hv1v2/make_hv1v2_dex1_urdf.py first")
    spec0 = urdf.load_spec()
    m0 = spec0.compile()
    d0 = mujoco.MjData(m0)
    mujoco.mj_forward(m0, d0)
    pelvis_z = urdf.standing_height(m0, d0)

    # --- the IK model
    spec_ik = build_ik(pelvis_z)
    model_ik = spec_ik.compile()
    print("choosing the home posture (each seed must reach home, the standoff, the grasp and the lift):")
    best = solve_home(model_ik)
    spec_ik.add_key(name="home", qpos=best["q"].tolist())
    spec_ik.compile()
    OUT_IK.parent.mkdir(parents=True, exist_ok=True)
    OUT_IK.write_text(spec_ik.to_xml())
    model_ik = mujoco.MjModel.from_xml_path(str(OUT_IK))
    data_ik = mujoco.MjData(model_ik)
    mujoco.mj_resetDataKeyframe(model_ik, data_ik, model_ik.key("home").id)
    mujoco.mj_forward(model_ik, data_ik)
    q_arm = [float(best["q"][model_ik.jnt_qposadr[model_ik.joint(j).id]]) for j in ARM]
    grip = float(best["q"][model_ik.jnt_qposadr[model_ik.joint(FINGERS[0]).id]])
    print(f"wrote {OUT_IK.relative_to(ROOT)}: {model_ik.nq} joints, seed {best['seed']}, least margin over the job "
          f"{np.degrees(best['margin']):.1f} deg ({best['joint']})")
    print("  home q (right arm, deg): " + ", ".join(
        f"{j.replace('right_', '').replace('_joint', '')} {np.degrees(q):+.1f}" for j, q in zip(ARM, q_arm)))

    # --- the plant
    spec_p, gains, n_fix, n_plate = build_plant(pelvis_z, model_ik, best["q"])
    model = spec_p.compile()
    data = settle(model, q_arm, grip)
    spec_p.add_key(name="home", qpos=data.qpos.tolist(), ctrl=data.ctrl.tolist())
    spec_p.compile()
    OUT_PLANT.write_text(spec_p.to_xml())

    model = mujoco.MjModel.from_xml_path(str(OUT_PLANT))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    data.mocap_pos[model.body("tcp_target").mocapid[0]] = data.site("right_tcp").xpos
    print(f"wrote {OUT_PLANT.relative_to(ROOT)}: {model.nq - 7} driven joints + the plate, {model.nbody} bodies, "
          f"{model.ngeom} geoms ({n_plate} plate pieces, {n_fix} fixture pieces), timestep {model.opt.timestep*1000:.0f} ms")
    print("  motors (the robot's own arm gains, from its SDK):")
    for short, (inertia_j, kp, kv, effort) in gains.items():
        w = np.sqrt(kp / inertia_j)
        zeta = (kv + JOINT_DAMPING) / (2.0 * np.sqrt(kp * inertia_j))
        print(f"    {short:15s} kp {kp:5.0f} Nm/rad, kd {kv:4.0f} Nm s/rad, limit {effort:4.1f} Nm | on {inertia_j:.3f} "
              f"kg m^2 that is {w / (2 * np.pi):4.1f} Hz, damping ratio {zeta:.2f}")
    print(f"    jaws (ASSUMED)  kp {FINGER_KP:.0f} N/m, kd {FINGER_KV:.0f} N s/m, limit {FINGER_FORCE:.0f} N each")

    # the two models must be the same robot in the same place
    worst = 0.0
    for b in range(1, model_ik.nbody):
        name = model_ik.body(b).name
        if name in ("table", "tcp_target"):
            continue
        worst = max(worst, float(np.linalg.norm(data_ik.xpos[b] - data.body(name).xpos)))
    ok = worst < 2e-4
    print(f"  {'PASS' if ok else 'FAIL'}  every body of the plant is where the IK model has it at home: worst {worst*1000:.3f} mm")

    T_fix = fixture_pose()
    plate = pose(data.body("tibial_plate").xpos, data.body("tibial_plate").xmat)
    rel = np.linalg.inv(T_fix) @ plate
    tilt = np.degrees(np.arccos(np.clip(rel[2, 2], -1, 1)))
    print(f"  plate settled in the pocket: {rel[2, 3]*1000:+.2f} mm from the CAD seat along the fixture's z, "
          f"{np.hypot(rel[0, 3], rel[1, 3])*1000:.2f} mm sideways, {tilt:.2f} deg tilted")
    fromto = np.zeros(6)
    table = model.geom("table").id
    hand = [g for g in range(model.ngeom) if model.geom_conaffinity[g] and not model.geom_contype[g]]
    d_home = min(mujoco.mj_geomDistance(model, data, g, table, 1.0, fromto) for g in hand)
    print(f"  home: forearm and hand {d_home*1000:.0f} mm above the table ({len(hand)} contact shapes)")
    cid = model.camera("hand_cam").id
    T_cam = pose(data.cam_xpos[cid], data.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0]))
    p = (np.linalg.inv(T_cam) @ np.r_[plate[:3, 3], 1.0])[:3]
    f = (CAM_H / 2) / np.tan(np.deg2rad(CAM_FOVY) / 2)
    u, v = f * p[0] / p[2] + CAM_W / 2, f * p[1] / p[2] + CAM_H / 2
    print(f"  home: plate in hand_cam at ({u:.0f}, {v:.0f}) px of {CAM_W}x{CAM_H}, {np.linalg.norm(p)*1000:.0f} mm away")

    import time
    t0, n = time.perf_counter(), 0
    while time.perf_counter() - t0 < 1.5:
        mujoco.mj_step(model, data)
        n += 1
    wall = time.perf_counter() - t0
    print(f"  physics: {n / wall:.0f} steps/s = {n / wall * model.opt.timestep:.1f}x real time")
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    render_preview(model, data)
    print(f"  preview: {RENDER.relative_to(ROOT)}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
