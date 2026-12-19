#!/usr/bin/env python3
"""
Build the HV1V2 keyboard-teleop scene: the combined URDF from
hv1v2/make_hv1v2_dex1_urdf.py, standing at a table with a 50 mm green cube.

    ~/miniforge3/envs/tv/bin/python hv1v2/make_hv1v2_dex1_urdf.py
    ~/miniforge3/envs/tv/bin/python hv1v2/build_teleop_scene.py

Writes hv1v2/sim/hv1v2_dex1_teleop.xml and hv1v2/renders/teleop_scene.png.

The same scene teleop/build_teleop_scene.py builds for the G1, with the same
names, so the teleop reads it the same way. Added on top of the URDF; the
robot's kinematics are untouched:

    right_tcp, left_tcp   103.5 mm ahead of each Dex1's back face. Axes are the
                          wrist yaw link's: +x approach, jaws slide along +-y
    head_cam              on head_d435i_link. That housing is drawn tilted in
                          its link, so the camera looks along the housing's own
                          front-face normal, read off the mesh (35 deg down)
    hand_cam              the D405 on the right hand's mount, at
                          right_hand_cam_optical
    table, cube           50 mm green cube on a table in front of the robot
    tcp_target            mocap marker showing the teleop target
    geom group 3          the robot's collision shapes (hidden in the viewer by
                          default; the viewer's "Geom groups" panel shows them)
    keyframe "home"       right TCP 15 cm above the cube, jaws along world y,
                          camera on top; the head nods 17 deg down at the table

THE ROBOT IS NOT THE G1, AND TWO THINGS FOLLOW
  The table is at 0.95 m, not 0.74 m. The pelvis stands at 0.99 m and the
  shoulder at 1.47 m; a cube on a 0.74 m table is out of this arm's reach in
  any posture that was tried (TABLE_TOP is the one number to change).

  The wrist is the tight joint. It pitches +-30 deg and yaws +-62 deg (the
  G1's: +-92.5 both), so the hand can tilt very little against the forearm and
  the approach angle comes from the elbow and shoulder instead. The home pose
  is therefore searched over shallow approaches only, always with the camera
  on top, and the best one is kept by joint-limit margin over both the home
  pose and the cube itself.
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys
from pathlib import Path

import cv2
import mink
import mujoco
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import make_hv1v2_dex1_urdf as urdf

OUT = HERE / "sim" / "hv1v2_dex1_teleop.xml"
RENDER = HERE / "renders" / "teleop_scene.png"

CAM_FOVY, CAM_W, CAM_H = 58.0, 848, 480
TABLE_TOP = 0.95
TABLE_CENTER = np.array([0.60, 0.0])
TABLE_HALF = np.array([0.28, 0.55, 0.02])
CUBE_HALF = 0.025
CUBE_POS = np.array([0.50, -0.30, TABLE_TOP + CUBE_HALF])
HOME_ABOVE = 0.15                                     # home TCP height above the cube centre
GRASP_ABOVE = 0.012                                   # reachability check: TCP just above the cube centre
PITCHES_DEG = (45, 30, 20, 10)                        # approach angle below horizontal
GRIP_HOME_INSIDE = 0.0005                             # home: jaws open, just inside the joint limit

ARM = [f"right_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw",
                                    "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
# Natural reaches only: elbow down, no upper-arm twist. The search also finds
# elbow-out postures with a few degrees more margin (shoulder yaw past 100 deg),
# which are no place to start a teleop from.
SEEDS = [{"right_shoulder_pitch_joint": -0.3, "right_shoulder_roll_joint": -0.15, "right_elbow_joint": 0.4},
         {"right_shoulder_pitch_joint": 0.2, "right_shoulder_roll_joint": -0.30, "right_elbow_joint": -0.2},
         {"right_shoulder_pitch_joint": -0.6, "right_shoulder_roll_joint": -0.25, "right_elbow_joint": 0.8}]
NATURAL_YAW = np.deg2rad(45.0)                        # |shoulder yaw| and |wrist roll| a natural reach stays inside
LEFT_ARM_REST = {"left_shoulder_pitch_joint": 0.15, "left_shoulder_roll_joint": 0.12, "left_elbow_joint": 1.25}
HEAD_HOME = {"head_pitch_joint": 0.30}                # nod down, so the cube is not on the image's bottom edge
R_MJ2CV = np.diag([1.0, -1.0, -1.0])
COLLISION_GROUP = 3

TORSO_BODIES = ["pelvis", "waist_yaw_link", "waist_roll_link", "torso_link", "head_yaw_link", "head_pitch_link"]
LEG_BODIES = [f"{s}_{b}" for s in ("left", "right") for b in ("hip_pitch_link", "hip_roll_link", "hip_yaw_link", "knee_link")]


def mat2quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


def tcp_rotation(pitch_deg):
    """TCP axes in world: +x approach, forward and pitch_deg below horizontal; +y jaws along world +y,
    which puts +z -- the side the camera is on -- up."""
    th = np.deg2rad(pitch_deg)
    approach = np.array([np.cos(th), 0.0, -np.sin(th)])
    jaw = np.array([0.0, 1.0, 0.0])
    return np.column_stack([approach, jaw, np.cross(approach, jaw)])


def collidable(model, geoms):
    return [g for g in geoms if model.geom_contype[g] or model.geom_conaffinity[g]]


def subtree_geoms(model, root_name):
    root = model.body(root_name).id
    out = []
    for g in range(model.ngeom):
        b = model.geom_bodyid[g]
        while b not in (0, root):
            b = model.body_parentid[b]
        if b == root:
            out.append(g)
    return collidable(model, out)


def body_geoms(model, names):
    ids = {model.body(n).id for n in names}
    return collidable(model, [g for g in range(model.ngeom) if model.geom_bodyid[g] in ids])


def head_camera_pose():
    """
    Where the head D435i looks, in head_d435i_link: (front-face centre, unit normal).

    The link frame is not rotated with the housing, so the frame alone says the
    camera looks straight ahead. The housing says otherwise: its largest flat
    face -- the glass -- points 35 deg below the link's +x.
    """
    m = trimesh.load(str(urdf.OUT_MESHES / "head_d435i_link.STL"))
    n, a, c = np.asarray(m.face_normals), np.asarray(m.area_faces), np.asarray(m.triangles_center)
    key = np.round(n, 2)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    area = np.bincount(inv.ravel(), weights=a)
    front = uniq[[i for i in np.argsort(-area) if uniq[i][0] > 0.3][0]]
    sel = (key == front).all(axis=1)
    normal = (n[sel] * a[sel, None]).sum(0)
    normal /= np.linalg.norm(normal)
    centre = (c[sel] * a[sel, None]).sum(0) / a[sel].sum()
    return centre, normal


def build_spec():
    spec = urdf.load_spec()                                # the URDF, plus right_tcp / left_tcp
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    pelvis_z = urdf.standing_height(model, data)

    spec.modelname = "hv1v2_dex1_teleop"
    spec.body("pelvis").pos = [0, 0, pelvis_z]
    # The robot's collision shapes are convex hulls of its meshes. They are what the IK avoids, not
    # what the robot looks like, so they go in group 3, which the viewer hides until asked.
    for g in spec.geoms:
        if g.contype or g.conaffinity:
            g.group = COLLISION_GROUP
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    spec.visual.headlight.ambient = [0.25, 0.25, 0.25]
    spec.visual.headlight.diffuse = [0.35, 0.35, 0.35]

    wb = spec.worldbody
    wb.add_light(pos=[1.0, -0.8, 3.0], dir=[-0.3, 0.3, -1], diffuse=[0.6, 0.6, 0.6], castshadow=True)
    wb.add_light(pos=[-0.8, 0.8, 2.8], dir=[0.3, -0.3, -1], diffuse=[0.25, 0.25, 0.25])
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], rgba=[0.30, 0.33, 0.38, 1])

    table = wb.add_body(name="table", pos=[*TABLE_CENTER, TABLE_TOP - TABLE_HALF[2]])
    table.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=TABLE_HALF.tolist(),
                   rgba=[0.62, 0.58, 0.52, 1])
    leg_h = (TABLE_TOP - 2 * TABLE_HALF[2]) / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            table.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.02, leg_h],
                           pos=[sx * (TABLE_HALF[0] - 0.03), sy * (TABLE_HALF[1] - 0.03), -TABLE_HALF[2] - leg_h],
                           rgba=[0.25, 0.25, 0.28, 1], contype=0, conaffinity=0)

    cube = wb.add_body(name="cube", pos=CUBE_POS.tolist())
    cube.add_freejoint(name="cube_free")
    cube.add_geom(name="cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_HALF] * 3,
                  rgba=[0.12, 0.62, 0.22, 1], mass=0.05)

    target = wb.add_body(name="tcp_target", mocap=True)
    target.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.008, 0, 0], rgba=[1.0, 0.55, 0.0, 0.7],
                    contype=0, conaffinity=0)
    for axis, rgba in ((0, [0.9, 0.1, 0.1, 0.8]), (1, [0.1, 0.8, 0.1, 0.8]), (2, [0.1, 0.3, 0.9, 0.8])):
        end = [0.0, 0.0, 0.0]
        end[axis] = 0.045
        target.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, *end], size=[0.003, 0, 0],
                        rgba=rgba, contype=0, conaffinity=0)

    # A MuJoCo camera looks down its -z with +y up. Head: -z along the glass's normal, image x to the robot's right.
    centre, look = head_camera_pose()
    x_img = np.array([0.0, -1.0, 0.0])
    R_link_cam = np.column_stack([x_img, np.cross(-look, x_img), -look])
    spec.body("head_d435i_link").add_camera(name="head_cam", pos=centre.tolist(), quat=mat2quat(R_link_cam).tolist(),
                                            fovy=CAM_FOVY, resolution=[CAM_W, CAM_H])
    # Hand: the optical frame is OpenCV's (+z forward, +y down), 180 deg about x from MuJoCo's.
    spec.body(f"{urdf.CAMERA_ARM}_hand_cam_optical").add_camera(name="hand_cam", quat=[0, 1, 0, 0], fovy=CAM_FOVY,
                                                                resolution=[CAM_W, CAM_H])
    return spec, pelvis_z, float(np.degrees(np.arcsin(-look[2])))


def arm_margins(model, q):
    out = {}
    for j in ARM:
        jid = model.joint(j).id
        lo, hi = model.jnt_range[jid]
        v = q[model.jnt_qposadr[jid]]
        out[j] = min(v - lo, hi - v)
    return out


def ik_to(model, cfg, R, p, freeze, limits, iters=1500):
    """Iterate mink IK from cfg's current state to TCP pose (R, p); returns (pos err m, rot err deg)."""
    task = mink.FrameTask("right_tcp", "site", position_cost=1.0, orientation_cost=1.0, lm_damping=1e-2)
    task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(R), p))
    posture = mink.PostureTask(model, cost=1e-3)
    posture.set_target_from_configuration(cfg)
    for _ in range(iters):
        err = task.compute_error(cfg)
        if np.linalg.norm(err[:3]) < 5e-4 and np.linalg.norm(err[3:]) < np.deg2rad(0.3):
            break
        vel = mink.solve_ik(cfg, [task, posture], 0.01, "daqp", damping=1e-3, limits=limits, constraints=[freeze])
        cfg.integrate_inplace(vel, 0.01)
    err = task.compute_error(cfg)
    return float(np.linalg.norm(err[:3])), float(np.degrees(np.linalg.norm(err[3:])))


def grip_home(model):
    """Jaws open: +q opens on this hand, so just inside the UPPER limit."""
    return float(model.jnt_range[model.joint("right_dex1_finger_joint_1").id][1]) - GRIP_HOME_INSIDE


def solve_home(model):
    """Search seeds x approach pitches. A candidate must reach the home pose and then the cube with the
    same orientation, stay a natural reach, and keep the hand (mount and camera included) off the
    table; keep the one with the largest joint-limit margin over both poses."""
    arm_dofs = {int(model.jnt_dofadr[model.joint(j).id]) for j in ARM}
    freeze = mink.DofFreezingTask(model, dof_indices=[i for i in range(model.nv) if i not in arm_dofs])
    limits = [mink.ConfigurationLimit(model)]
    hand = subtree_geoms(model, "right_elbow_link")
    table = model.geom("table").id
    adr = {j: model.jnt_qposadr[model.joint(j).id] for j in ARM}
    fromto = np.zeros(6)
    best = None
    for seed_id, seed in enumerate(SEEDS):
        for pitch in PITCHES_DEG:
            cfg = mink.Configuration(model)
            q = cfg.q.copy()
            for joint, value in {**seed, **LEFT_ARM_REST, **HEAD_HOME}.items():
                q[model.jnt_qposadr[model.joint(joint).id]] = value
            for side in ("left", "right"):
                for k in (1, 2):
                    q[model.jnt_qposadr[model.joint(f"{side}_dex1_finger_joint_{k}").id]] = grip_home(model)
            cfg.update(q)
            R = tcp_rotation(pitch)
            err_home = ik_to(model, cfg, R, CUBE_POS + [0, 0, HOME_ABOVE], freeze, limits)
            q_home = cfg.q.copy()
            m_home = arm_margins(model, q_home)
            err_grasp = ik_to(model, cfg, R, CUBE_POS + [0, 0, GRASP_ABOVE], freeze, limits)
            m_grasp = arm_margins(model, cfg.q)
            d_table = min(mujoco.mj_geomDistance(model, cfg.data, g, table, 1.0, fromto) for g in hand)
            margins = {j: min(m_home[j], m_grasp[j]) for j in ARM}
            worst = min(margins, key=margins.get)
            twist = max(abs(q_home[adr["right_shoulder_yaw_joint"]]), abs(q_home[adr["right_wrist_roll_joint"]]))
            reached = max(err_home[0], err_grasp[0]) < 1e-3 and max(err_home[1], err_grasp[1]) < 0.5
            ok = reached and d_table > 0.002 and twist < NATURAL_YAW
            why = "" if ok else ("  [not reached]" if not reached else "  [hand on the table]" if d_table <= 0.002
                                 else "  [elbow-out posture]")
            print(f"  seed {seed_id} pitch {pitch:2d}: err home {err_home[0]*1e3:4.1f} mm, at cube {err_grasp[0]*1e3:5.1f} mm "
                  f"{err_grasp[1]:4.1f} deg, table {d_table*1e3:5.1f} mm, min margin {np.degrees(margins[worst]):4.1f} deg "
                  f"({worst.replace('right_', '').replace('_joint', '')}){why}")
            if ok and (best is None or margins[worst] > best["margin"]):
                best = dict(margin=margins[worst], joint=worst, q=q_home, seed=seed_id, pitch=pitch,
                            err=err_home, table_at_cube=d_table)
    assert best is not None, "no candidate reaches both the home pose and the cube"
    return best


def in_camera(model, data, name, point):
    cid = model.camera(name).id
    T = np.eye(4)
    T[:3, :3] = data.cam_xmat[cid].reshape(3, 3) @ R_MJ2CV
    T[:3, 3] = data.cam_xpos[cid]
    p = (np.linalg.inv(T) @ np.r_[point, 1.0])[:3]
    f = (CAM_H / 2) / np.tan(np.deg2rad(CAM_FOVY) / 2)
    u, v = f * p[0] / p[2] + CAM_W / 2, f * p[1] / p[2] + CAM_H / 2
    return u, v, float(np.linalg.norm(p)), bool(0 <= u < CAM_W and 0 <= v < CAM_H and p[2] > 0)


def render_preview(model, data):
    def free_cam(lookat, distance, azimuth, elevation):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        return cam

    tcp = data.site("right_tcp").xpos.copy()
    mid = (tcp + data.body("cube").xpos) / 2
    views = [("overview", free_cam([0.30, -0.05, 1.05], 2.6, 140, -15)),
             ("right gripper above the cube", free_cam(mid, 0.80, 120, -20)),
             ("right gripper, side", free_cam(mid, 0.80, 90, -5)),
             ("head_cam (D435i)", "head_cam"),
             ("hand_cam (D405 on the mount)", "hand_cam"),
             ("from the front", free_cam([0.30, 0.0, 1.05], 2.6, 180, -10))]
    tiles = []
    with mujoco.Renderer(model, 480, 640) as r:
        for label, cam in views:
            r.update_scene(data, camera=cam)
            img = np.ascontiguousarray(r.render()[..., ::-1])
            cv2.rectangle(img, (0, 0), (640, 28), (0, 0, 0), -1)
            cv2.putText(img, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(img)
    RENDER.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(RENDER), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))


def main():
    if not urdf.OUT_URDF.exists():
        sys.exit(f"{urdf.OUT_URDF} is missing; run hv1v2/make_hv1v2_dex1_urdf.py first")
    spec, pelvis_z, head_tilt = build_spec()
    model = spec.compile()
    print("choosing the home pose:")
    best = solve_home(model)
    spec.add_key(name="home", qpos=best["q"].tolist())
    spec.compile()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(spec.to_xml())

    # verify the file round-trips from disk
    model = mujoco.MjModel.from_xml_path(str(OUT))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.mocap_pos[model.body("tcp_target").mocapid[0]] = data.site("right_tcp").xpos
    mujoco.mj_forward(model, data)

    print(f"wrote {OUT.relative_to(ROOT)}")
    print(f"  model: nq={model.nq} nv={model.nv} nbody={model.nbody} ngeom={model.ngeom} "
          f"| robot mass {model.body_subtreemass[model.body('pelvis').id]:.2f} kg | pelvis at {pelvis_z:.4f} m, "
          f"table top {TABLE_TOP:.2f} m")
    print(f"  home: seed {best['seed']}, approach {best['pitch']} deg below horizontal, camera on top, "
          f"TCP error {best['err'][0]*1e3:.2f} mm {best['err'][1]:.2f} deg")
    print(f"  min right-arm joint-limit margin over home and at-cube poses {np.degrees(best['margin']):.1f} deg "
          f"({best['joint']}); hand to table at the cube {best['table_at_cube']*1e3:.1f} mm")
    print("  home q (right arm, deg): " + ", ".join(
        f"{j.replace('right_', '').replace('_joint', '')} {np.degrees(data.qpos[model.jnt_qposadr[model.joint(j).id]]):+.1f}"
        for j in ARM))

    fromto = np.zeros(6)
    hand = subtree_geoms(model, "right_elbow_link")
    upper = body_geoms(model, ["right_shoulder_yaw_link"])
    robot = body_geoms(model, TORSO_BODIES + LEG_BODIES)
    d_table = min(mujoco.mj_geomDistance(model, data, g, model.geom("table").id, 1.0, fromto) for g in hand)
    print(f"  home: right forearm/hand to table {d_table*1000:.0f} mm ({len(hand)} collision shapes, mount and camera included)")
    for label, group in (("forearm/hand", hand), ("upper arm", upper)):
        d, o = min((mujoco.mj_geomDistance(model, data, h, o, 1.0, fromto), o) for h in group for o in robot)
        print(f"  home: right {label} to the body {d*1000:.0f} mm (nearest: {model.body(model.geom_bodyid[o]).name})")
    for cam in ("head_cam", "hand_cam"):
        u, v, rng, inside = in_camera(model, data, cam, data.body("cube").xpos)
        print(f"  home: cube in {cam} at ({u:.0f}, {v:.0f}) px of {CAM_W}x{CAM_H}, range {rng*100:.1f} cm "
              f"-> {'in view' if inside else 'NOT in view'}" + (f" (camera looks {head_tilt:.1f} deg down)" if cam == "head_cam" else ""))
    render_preview(model, data)
    print(f"  preview: {RENDER.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
