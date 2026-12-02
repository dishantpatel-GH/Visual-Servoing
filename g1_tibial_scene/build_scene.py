#!/usr/bin/env python3
"""Build scene.xml: the G1 (mode 15 + Dex1-1) at the table, with the tibial base
plate (MTUUX600, size 6) seated in its fixture in front of the right gripper.

    ~/miniforge3/envs/tv/bin/python g1_tibial_scene/build_scene.py
    ~/miniforge3/envs/tv/bin/python g1_tibial_scene/view_scene.py

The robot, the floor and the table come from g1_wristcam_scene/build_scene.py
(make_robot_spec() and add_environment()), but without its two forward-looking
wrist cameras. This script adds the two parts and one hand-facing camera. The
part meshes are generated once by make_assets.py into meshes/.

Bodies added:
  fixture        static, sitting on the table. Its frame is the PLATE's CAD frame
                 (see make_assets.py), so the fixture's underside is at z = -42 mm.
  tibial_plate   free joint. Body frame = the plate's CAD frame: origin at the
                 rim-top centre, +Z out of the tray, +Y away from the notch. This
                 is the frame FoundationPose reports, so a tracked pose drops
                 straight into qpos.
  right_hand_cam_optical
                 a D405 out in front of the right gripper, looking back at the jaws
                 so that a held plate's stem and the fixture's pocket are both in
                 view (see HAND_CAM_*). Camera: right_hand_cam.

Keyframes:
  home    robot at all-zero, the plate settled in the pocket under gravity.
  lifted  the plate held in the right gripper, LIFT_M above its seat: the moment
          before putting it back. The arm pose is solved by IK at build time.
"""
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from g1_wristcam_scene import build_scene as base  # noqa: E402

OUT_XML = HERE / "scene.xml"
MESHES = HERE / "meshes"
PLATE, FIXTURE = "tibial_plate_6", "fixture"

# Fixture (= plate CAD frame) in the world. The robot faces +X, its pelvis at x = y = 0.
# Yaw -90 deg puts the notch towards the robot and the plate's 72 mm width across
# the jaws, as the real plate was taught on 2026-11-03. x keeps the fixture
# clear of the right gripper in the home pose.
FIXTURE_XY = (0.42, -0.150)
FIXTURE_YAW_DEG = -90.0

# Neither part has been weighed. The plate assumes cobalt-chrome (8.3 g/cm^3) for
# 17.3 cm^3, about 143 g. Set PLATE_MASS once it has been weighed. The fixture is static.
PLATE_DENSITY, PLATE_MASS = 8290.0, None
PLATE_FRICTION = 0.4          # polished metal on the Dex1 pads / printed fixture; a guess
PLATE_RGBA = [137 / 255, 129 / 255, 125 / 255, 1]   # tray floor, measured (make_tibial_plate_assets.py)
FIXTURE_RGBA = [0.05, 0.05, 0.05, 1]                # the black fixture

SETTLE_S = 1.5                # let the plate drop onto the pocket walls before saving 'home'

# Hand-facing D405, rigid on right_dex1_base_link (x along the jaws, z up at home).
# The layout follows assets/Tibial_base_plate/camera_mount/Step.STEP: a 10 mm wide
# base on the gripper, a 250 mm arm running forward along the jaws, and the D405
# at its end looking back at them.
# Where the base sits (user, 2026-11-13): on the Dex1's round neck, ending where
# the notches start. In right_dex1_base_link the Ø49 neck runs from the Dex1 face
# (x = 0) to 32.6 mm, the notch tabs and flange take 32.6..40 mm, and the box with
# the four bolts starts at 40 mm (all measured off Dex1_base_link.STL). So the
# 10 mm base covers x = 22.6..32.6 mm and its centre, MOUNT_X, is at 27.6 mm;
# L is measured from there. Earlier candidates (2026-11-12) measured L from
# x = 5 mm, a clamp right at the wrist: subtract 22.6.
# The camera sits above the gripper axis. The other sides do not work:
#   below  the camera would reach the table while the plate is over the fixture
#   beside the jaws are on that side and hide the plate
#   above  the stem is offset 7 mm towards the tray's front edge, so it shows
#          below that edge, and the pocket under it is in view too
# The camera is placed by its housing centre, in the mount's terms:
# search_hand_cam.py picks these within the limits.
NOTCHES_X = 0.0326                             # where the notch tabs start on the neck
MOUNT_BASE_W = 0.010
MOUNT_BASE_X0 = NOTCHES_X - MOUNT_BASE_W      # base on the neck, x = 22.6..32.6 mm
MOUNT_X = MOUNT_BASE_X0 + MOUNT_BASE_W / 2     # mount centre on the hand: L is measured from here
# Until a candidate is picked: the spot the STEP mount put the camera when clamped
# at the wrist (L 212.9 from x = 5 mm), re-measured from the mount centre.
HAND_CAM_L = 0.2129 + 0.005 - MOUNT_X          # camera centre ahead of the mount centre (<= 0.240)
HAND_CAM_H = 0.0814           # camera centre above the gripper axis (<= 0.092)
HAND_CAM_PITCH_DEG = 43.0     # optical axis below the gripper axis, looking back towards the jaws
HAND_CAM_PORTRAIT = False     # True: turned 90 deg, the image's long side along the gripper
D405_CENTRE_TO_LENS = base.D405_SIZE[2] / 2 + 0.001    # where add_d405 draws the housing

# 'lifted': the plate in the right gripper as it was grasped when taught on
# 2026-11-03 (rounded): level, its +Y along the jaws' approach, its origin 15 mm
# ahead of the TCP and 3 mm below it. The stem reaches 17.2 mm into the fixture,
# so a 30 mm lift leaves its tip 12.8 mm above the fixture top.
GRASP_AHEAD, GRASP_BELOW = 0.015, 0.003
LIFT_M = 0.030
RIGHT_ARM = [f"right_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw",
                                          "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]


def hand_cam_T(L=HAND_CAM_L, H=HAND_CAM_H, pitch_deg=HAND_CAM_PITCH_DEG, portrait=HAND_CAM_PORTRAIT):
    """Optical frame (OpenCV: +Z forward, +X right, +Y down) in right_dex1_base_link.

    Landscape: the hand is at the top of the image and the robot's left on the right.
    Portrait: the camera is turned 90 deg about its optical axis, so the hand is at
    the image's right edge. Rotate the image 90 deg counter-clockwise to view it upright."""
    p = np.radians(pitch_deg)
    z_opt = np.array([-np.cos(p), 0, -np.sin(p)])      # back towards the jaws, and down
    y_opt = np.array([np.sin(p), 0, -np.cos(p)])       # image down = away from the hand
    x_opt = np.cross(y_opt, z_opt)                     # = +y: the robot's left
    if portrait:
        x_opt, y_opt = -y_opt, x_opt
    T = np.eye(4)
    T[:3, :3] = np.c_[x_opt, y_opt, z_opt]
    T[:3, 3] = np.array([MOUNT_X + L, 0, H]) + D405_CENTRE_TO_LENS * z_opt
    return T


def pose(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def T_tcp_plate():
    """The held plate in the TCP frame: plate X = -TCP y, Y = TCP x, Z = TCP z."""
    return pose(np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float), [GRASP_AHEAD, 0, -GRASP_BELOW])


def solve_ik(model, qpos, site, T_target, joints, iters=400):
    """Damped least squares on `joints` until `site` reaches T_target. Returns qpos, mm, deg."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    jid = [model.joint(j).id for j in joints]
    qadr, dadr = model.jnt_qposadr[jid], model.jnt_dofadr[jid]
    lo, hi = model.jnt_range[jid].T
    sid = model.site(site).id
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    quat, rotvec = np.zeros(4), np.zeros(3)
    for _ in range(iters):
        mujoco.mj_forward(model, data)
        e_p = T_target[:3, 3] - data.site_xpos[sid]
        mujoco.mju_mat2Quat(quat, (T_target[:3, :3] @ data.site_xmat[sid].reshape(3, 3).T).ravel())
        mujoco.mju_quat2Vel(rotvec, quat, 1.0)
        e = np.r_[e_p, rotvec]
        if np.linalg.norm(e_p) < 1e-5 and np.linalg.norm(rotvec) < 1e-4:
            break
        mujoco.mj_jacSite(model, data, jacp, jacr, sid)
        J = np.r_[jacp, jacr][:, dadr]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        data.qpos[qadr] = np.clip(data.qpos[qadr] + dq, lo, hi)
    return data.qpos.copy(), np.linalg.norm(e_p) * 1000, np.degrees(np.linalg.norm(rotvec))


def lifted_key(model, home_qpos, seat_T):
    """qpos/ctrl with the plate held LIFT_M above its seat and the right jaws just touching it."""
    T_plate = seat_T.copy()
    T_plate[2, 3] += LIFT_M
    T_tcp = T_plate @ np.linalg.inv(T_tcp_plate())
    qpos, err_mm, err_deg = solve_ik(model, home_qpos, "right_tcp", T_tcp, RIGHT_ARM)
    assert err_mm < 0.1 and err_deg < 0.05, f"lifted pose out of reach ({err_mm:.2f} mm, {err_deg:.2f} deg)"
    adr = model.jnt_qposadr[model.joint("tibial_plate_free").id]
    qpos[adr:adr + 3] = T_plate[:3, 3]
    mujoco.mju_mat2Quat(qpos[adr + 3:adr + 7], T_plate[:3, :3].ravel())

    # Close the jaws until they are 0.2 mm off the plate's hulls, so the scene
    # starts without overlap. The servo target is fully closed, so the grip
    # tightens as soon as the simulation runs.
    data = mujoco.MjData(model)
    fingers = [model.joint(f"right_dex1_finger_joint_{k}").id for k in (1, 2)]
    def colliders(body):
        b = model.body(body).id
        return [g for g in range(model.ngeom) if model.geom_bodyid[g] == b and model.geom_contype[g]]

    pads = colliders("right_dex1_finger_link_1") + colliders("right_dex1_finger_link_2")
    hulls = colliders("tibial_plate")
    fromto = np.zeros(6)

    def gap(q):
        data.qpos[:] = qpos
        data.qpos[model.jnt_qposadr[fingers]] = q
        mujoco.mj_forward(model, data)
        return min(mujoco.mj_geomDistance(model, data, a, b, 0.05, fromto) for a in pads for b in hulls)

    lo, hi = model.jnt_range[fingers[0]]
    for _ in range(30):                        # gap(q) grows with q (opening)
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gap(mid) < 2e-4 else (lo, mid)
    qpos[model.jnt_qposadr[fingers]] = hi

    ctrl = np.zeros(model.nu)
    for a in range(model.nu):
        j = model.actuator_trnid[a, 0]
        ctrl[a] = qpos[model.jnt_qposadr[j]]
    ctrl[model.actuator("right_dex1_finger_1").id] = model.jnt_range[fingers[0]][0]
    return qpos, ctrl, hi


def add_part(spec, parent, name, rgba, **contact):
    """Visual mesh (group 2) plus the CoACD hulls (group 3) of one part, on `parent`."""
    spec.add_mesh(name=name, file=f"{MESHES.relative_to(REPO)}/{name}.stl")
    parent.add_geom(name=f"{name}_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
                    material=name, group=2, contype=0, conaffinity=0)
    spec.add_material(name=name, rgba=rgba, specular=0.5, shininess=0.6,
                      reflectance=0.15 if name == PLATE else 0.0)
    hulls = sorted(MESHES.glob(f"{name}_hull*.stl"))
    assert hulls, f"no hulls for {name} in {MESHES}; run make_assets.py"
    for path in hulls:
        spec.add_mesh(name=path.stem, file=f"{MESHES.relative_to(REPO)}/{path.name}")
        parent.add_geom(name=path.stem, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=path.stem,
                        rgba=rgba, group=3, **contact)
    return len(hulls)


def plate_inertia():
    """Mass, centre of mass and full inertia of the plate in its CAD frame, from the visual mesh."""
    m = trimesh.load(MESHES / f"{PLATE}.stl", force="mesh")
    m.density = PLATE_DENSITY
    scale = 1.0 if PLATE_MASS is None else PLATE_MASS / m.mass
    I = m.moment_inertia * scale                 # about the centre of mass, CAD axes
    return m.mass * scale, m.center_mass, [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]


def build():
    spec, _ = base.make_robot_spec("g1_dex1_tibial_plate", wrist_cams=())
    base.add_d405(spec.body("right_dex1_base_link"), "right_hand_cam", "right_hand_d405_housing",
                  hand_cam_T())
    # Root every mesh path at the repo, so the robot's meshes and this scene's can
    # share one meshdir (it is written to scene.xml as "..").
    spec.meshdir, spec.strippath = str(REPO), False
    rel = base.MESH_DIR.relative_to(REPO)
    for m in spec.meshes:
        m.file = f"{rel}/{m.file}"
    base.add_environment(spec)

    seat = np.array([*FIXTURE_XY, base.TABLE_TOP_Z])
    fix_mesh = trimesh.load(MESHES / f"{FIXTURE}.stl", force="mesh")
    seat[2] -= fix_mesh.bounds[0, 2]             # fixture underside on the table top
    quat = base.yaw_quat(np.radians(FIXTURE_YAW_DEG))

    fixture = spec.worldbody.add_body(name="fixture", pos=seat, quat=quat)
    n_fix = add_part(spec, fixture, FIXTURE, FIXTURE_RGBA, friction=[0.5, 0.005, 0.0001])
    fixture.add_site(name="fixture_frame", size=[0.003], group=4)

    plate = spec.worldbody.add_body(name="tibial_plate", pos=seat, quat=quat)
    plate.add_freejoint(name="tibial_plate_free")
    mass, com, full_inertia = plate_inertia()
    plate.explicitinertial = True
    plate.mass, plate.ipos, plate.fullinertia = mass, com, full_inertia
    n_plate = add_part(spec, plate, PLATE, PLATE_RGBA, priority=1, condim=4,
                       friction=[PLATE_FRICTION, 0.003, 0.0001],
                       solref=base.STIFF_SOLREF, solimp=base.STIFF_SOLIMP)
    plate.add_site(name="tibial_plate_frame", size=[0.003], group=4)

    # 'home': robot at zero, plate where it comes to rest in the pocket.
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:] = base.robot_home_qpos(model)
    adr = model.jnt_qposadr[model.joint("tibial_plate_free").id]
    while data.time < SETTLE_S:
        mujoco.mj_step(model, data)
    home_qpos = base.robot_home_qpos(model)
    home_qpos[adr:adr + 7] = data.qpos[adr:adr + 7]
    spec.add_key(name="home", qpos=home_qpos, ctrl=np.zeros(model.nu))

    seat_T = pose(base.yaw_mat(np.radians(FIXTURE_YAW_DEG)), seat)
    lifted_qpos, lifted_ctrl, q_jaw = lifted_key(model, home_qpos, seat_T)
    spec.add_key(name="lifted", qpos=lifted_qpos, ctrl=lifted_ctrl)
    model = spec.compile()

    header = ("<!-- Generated by g1_tibial_scene/build_scene.py from "
              f"{base.URDF.relative_to(REPO)} and g1_tibial_scene/meshes/.\n"
              "     Do not edit by hand; change build_scene.py and re-run it. -->\n")
    base.write_xml(spec, OUT_XML, header, meshdir=REPO)
    print(f"Wrote {OUT_XML.relative_to(REPO)}  (nq={model.nq}, nu={model.nu}, ncam={model.ncam}, "
          f"ngeom={model.ngeom})")
    print(f"tibial_plate {mass * 1000:.1f} g, {n_plate} hulls; fixture {n_fix} hulls; "
          f"seat at {np.round(seat, 4)} yaw {FIXTURE_YAW_DEG:g} deg")
    print(f"lifted: plate {LIFT_M * 1000:.0f} mm above its seat, right jaws at q = {q_jaw:.4f} "
          f"(0.2 mm off the tray)")
    return seat


def check(seat):
    """The saved scene loads, the robot clears both parts at home, the plate rests
    in the fixture, and the right gripper holds it in 'lifted'."""
    model = mujoco.MjModel.from_xml_path(str(OUT_XML))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)

    parts = {model.body("tibial_plate").id, model.body("fixture").id}
    robot = [g for g in range(model.ngeom)
             if model.geom_contype[g] and model.body_rootid[model.geom_bodyid[g]] == model.body("pelvis").id]
    objs = [g for g in range(model.ngeom) if model.geom_contype[g] and model.geom_bodyid[g] in parts]
    fromto = np.zeros(6)
    gap = min(mujoco.mj_geomDistance(model, data, a, b, 0.2, fromto) for a in robot for b in objs)
    print(f"home: closest robot geom to plate/fixture {gap * 1000:.1f} mm")
    assert gap > 0.005, "the robot touches the plate or the fixture at home"

    pid = model.body("tibial_plate").id
    p0 = data.xpos[pid].copy()
    print(f"plate settled {(p0[2] - seat[2]) * 1000:+.2f} mm in z from the CAD seat "
          f"(the stem's design clearance is 0.42 mm), "
          f"{np.linalg.norm(p0[:2] - seat[:2]) * 1000:.2f} mm sideways")

    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    n, vmax, wall = 0, 0.0, time.perf_counter()
    while data.time < 2.0:
        mujoco.mj_step(model, data)
        vmax = max(vmax, np.linalg.norm(data.cvel[pid][3:]))
        n += 1
    wall = time.perf_counter() - wall
    drift = np.linalg.norm(data.xpos[pid] - p0)
    print(f"2 s from 'home': plate moved {drift * 1000:.3f} mm, peak speed {vmax * 1000:.2f} mm/s; "
          f"{n / wall:.0f} steps/s ({n / wall * model.opt.timestep:.1f}x real time)")
    assert drift < 0.5e-3, "the plate does not rest in the fixture"

    # 'lifted' is a physical state, not just a picture: run it and the grip must hold.
    mujoco.mj_resetDataKeyframe(model, data, model.key("lifted").id)
    mujoco.mj_forward(model, data)
    tcp = model.site("right_tcp").id

    def plate_in_tcp():
        R = data.site_xmat[tcp].reshape(3, 3)
        return R.T @ (data.xpos[pid] - data.site_xpos[tcp])

    rel0, tcp0 = plate_in_tcp(), data.site_xpos[tcp].copy()
    while data.time < 2.0:
        mujoco.mj_step(model, data)
    slip = np.linalg.norm(plate_in_tcp() - rel0)
    sag = np.linalg.norm(data.site_xpos[tcp] - tcp0)
    print(f"2 s from 'lifted': plate slipped {slip * 1000:.2f} mm in the jaws, TCP moved {sag * 1000:.2f} mm")
    assert slip < 2e-3, "the right gripper does not hold the plate in 'lifted'"


if __name__ == "__main__":
    check(build())
