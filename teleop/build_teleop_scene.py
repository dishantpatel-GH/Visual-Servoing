#!/usr/bin/env python3
"""
Build the keyboard-teleop scene: G1 mode 15 body + Dex1-1 (dex1_1_service description) from
teleop/make_g1_dex1_urdf.py, a table and a 50 mm green cube.

Added on top of the URDF; the robot's kinematics are untouched:
    right_tcp, left_tcp   centre of the gripper pads. Its axes match wrist_yaw_link:
                          +x approach, jaws slide along +-y
    head_cam              D435i on the URDF's d435_link. The grippers carry no camera, same as the real robot
    table, cube           50 mm green cube on a table in front of the robot
    tcp_target            mocap marker showing the teleop target
    keyframe "home"       right TCP 15 cm above the cube, jaws along world y. The approach tilt and jaw
                          roll are chosen so that both this pose and the cube itself are reachable with
                          the most joint-limit margin (a straight-down approach puts G1's wrist pitch at
                          its limit)

    python teleop/make_g1_dex1_urdf.py && python teleop/build_teleop_scene.py        (tv env)
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path

import cv2
import mink
import mujoco
import numpy as np

from make_g1_dex1_urdf import OUT_URDF, Q_OPEN, TCP_IN_GRIPPER, TCP_QUAT_IN_GRIPPER, loadable_copy

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "sim" / "g1_dex1_teleop.xml"
RENDER = ROOT / "sim" / "renders" / "teleop_scene.png"

PELVIS_Z = 0.793
CAM_FOVY, CAM_W, CAM_H = 58.0, 848, 480
TABLE_TOP = 0.74
TABLE_CENTER = np.array([0.45, 0.0])
TABLE_HALF = np.array([0.22, 0.45, 0.02])
CUBE_HALF = 0.025
CUBE_POS = np.array([0.33, -0.14, TABLE_TOP + CUBE_HALF])
HOME_ABOVE = 0.15                                     # home TCP height above the cube centre
GRASP_ABOVE = 0.012                                   # reachability check: TCP just above the cube centre
PITCHES_DEG = (90, 70, 50, 30)                        # approach angle below horizontal
GRIP_HOME = Q_OPEN + 0.0005                           # just inside the joint limit

ARM = [f"right_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw",
                                    "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
SEEDS = [{"right_shoulder_pitch_joint": -0.5, "right_shoulder_roll_joint": -0.15, "right_elbow_joint": 1.2},
         {"right_shoulder_pitch_joint": -0.3, "right_shoulder_roll_joint": -0.30, "right_shoulder_yaw_joint": 0.3,
          "right_elbow_joint": 0.9, "right_wrist_pitch_joint": 0.5}]
LEFT_ARM_REST = {"left_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": 0.25, "left_elbow_joint": 1.1}
R_MJ2CV = np.diag([1.0, -1.0, -1.0])


def mat2quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


def tcp_rotation(pitch_deg, roll_deg):
    """TCP axes in world: +x approach, forward and pitch_deg below horizontal; +y jaws along world +-y."""
    th = np.deg2rad(pitch_deg)
    approach = np.array([np.cos(th), 0.0, -np.sin(th)])
    jaw = np.array([0.0, 1.0 if roll_deg == 0 else -1.0, 0.0])
    return np.column_stack([approach, jaw, np.cross(approach, jaw)])


def subtree_geoms(model, root_name):
    root = model.body(root_name).id
    out = []
    for g in range(model.ngeom):
        b = model.geom_bodyid[g]
        while b not in (0, root):
            b = model.body_parentid[b]
        if b == root:
            out.append(g)
    return out


def build_spec():
    spec = mujoco.MjSpec.from_file(str(loadable_copy(OUT_URDF)))
    spec.modelname = "g1_dex1_teleop"
    spec.body("pelvis").pos = [0, 0, PELVIS_Z]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    spec.visual.headlight.ambient = [0.25, 0.25, 0.25]
    spec.visual.headlight.diffuse = [0.35, 0.35, 0.35]

    wb = spec.worldbody
    wb.add_light(pos=[1.0, -0.8, 2.5], dir=[-0.3, 0.3, -1], diffuse=[0.6, 0.6, 0.6], castshadow=True)
    wb.add_light(pos=[-0.8, 0.8, 2.2], dir=[0.3, -0.3, -1], diffuse=[0.25, 0.25, 0.25])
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

    for side in ("right", "left"):
        spec.body(f"{side}_dex1_base_link").add_site(name=f"{side}_tcp", pos=list(TCP_IN_GRIPPER),
                                                     quat=list(TCP_QUAT_IN_GRIPPER), size=[0.006, 0, 0],
                                                     rgba=[0, 1, 1, 0.9])

    # URDF camera links are x-forward, z-up; a MuJoCo camera looks down -z with +y up.
    R_link_cam = np.column_stack([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]).astype(float)
    spec.body("d435_link").add_camera(name="head_cam", quat=mat2quat(R_link_cam).tolist(), fovy=CAM_FOVY,
                                      resolution=[CAM_W, CAM_H])
    return spec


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


def solve_home(model):
    """Search seeds x approach pitches x jaw rolls. A candidate must reach the home pose and then the
    cube with the same orientation, without the gripper touching the table; keep the one with the
    largest joint-limit margin over both poses."""
    arm_dofs = {int(model.jnt_dofadr[model.joint(j).id]) for j in ARM}
    freeze = mink.DofFreezingTask(model, dof_indices=[i for i in range(model.nv) if i not in arm_dofs])
    limits = [mink.ConfigurationLimit(model)]
    hand = [g for g in subtree_geoms(model, "right_elbow_link") if model.geom_contype[g] or model.geom_conaffinity[g]]
    table = model.geom("table").id
    fromto = np.zeros(6)
    best = None
    for seed_id, seed in enumerate(SEEDS):
        for pitch in PITCHES_DEG:
            for roll in (0, 180):
                cfg = mink.Configuration(model)
                q = cfg.q.copy()
                for joint, value in {**seed, **LEFT_ARM_REST}.items():
                    q[model.jnt_qposadr[model.joint(joint).id]] = value
                for side in ("left", "right"):
                    for k in (1, 2):
                        q[model.jnt_qposadr[model.joint(f"{side}_dex1_finger_joint_{k}").id]] = GRIP_HOME
                cfg.update(q)
                R = tcp_rotation(pitch, roll)
                err_home = ik_to(model, cfg, R, CUBE_POS + [0, 0, HOME_ABOVE], freeze, limits)
                q_home = cfg.q.copy()
                m_home = arm_margins(model, q_home)
                err_grasp = ik_to(model, cfg, R, CUBE_POS + [0, 0, GRASP_ABOVE], freeze, limits)
                m_grasp = arm_margins(model, cfg.q)
                d_table = min(mujoco.mj_geomDistance(model, cfg.data, g, table, 1.0, fromto) for g in hand)
                margins = {j: min(m_home[j], m_grasp[j]) for j in ARM}
                worst = min(margins, key=margins.get)
                ok = max(err_home[0], err_grasp[0]) < 1e-3 and max(err_home[1], err_grasp[1]) < 0.5 and d_table > 0.002
                print(f"  seed {seed_id} pitch {pitch:2d} roll {roll:3d}: err home {err_home[0]*1e3:4.1f} mm, "
                      f"at cube {err_grasp[0]*1e3:5.1f} mm {err_grasp[1]:4.1f} deg, table {d_table*1e3:5.1f} mm, "
                      f"min margin {margins[worst]:.3f} rad ({worst.replace('right_', '')}){'' if ok else '  [rejected]'}")
                if ok and (best is None or margins[worst] > best["margin"]):
                    best = dict(margin=margins[worst], joint=worst, q=q_home, seed=seed_id, pitch=pitch, roll=roll,
                                err=err_home, table_at_cube=d_table)
    assert best is not None, "no candidate reaches both the home pose and the cube"
    return best


def render_preview(model, data):
    def free_cam(lookat, distance, azimuth, elevation):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        return cam

    tcp = data.site("right_tcp").xpos.copy()
    views = [("overview", free_cam([0.25, -0.05, 0.90], 1.8, 140, -18)),
             ("right gripper above the cube", free_cam((tcp + data.body("cube").xpos) / 2, 0.55, 120, -20)),
             ("right gripper, side", free_cam((tcp + data.body("cube").xpos) / 2, 0.55, 90, -5)),
             ("head_cam (D435i)", "head_cam")]
    tiles = []
    with mujoco.Renderer(model, 480, 640) as r:
        for label, cam in views:
            r.update_scene(data, camera=cam)
            img = np.ascontiguousarray(r.render()[..., ::-1])
            cv2.rectangle(img, (0, 0), (640, 28), (0, 0, 0), -1)
            cv2.putText(img, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(img)
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    RENDER.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(RENDER), grid)


def main():
    spec = build_spec()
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

    print(f"wrote {OUT}")
    print(f"  model: nq={model.nq} nv={model.nv} nbody={model.nbody} ngeom={model.ngeom} "
          f"| robot mass {model.body_subtreemass[model.body('pelvis').id]:.2f} kg")
    print(f"  home: seed {best['seed']}, approach {best['pitch']} deg below horizontal, jaw roll {best['roll']} deg, "
          f"TCP error {best['err'][0]*1e3:.2f} mm {best['err'][1]:.2f} deg")
    print(f"  min right-arm joint-limit margin over home and at-cube poses {best['margin']:.3f} rad ({best['joint']}); "
          f"gripper to table at the cube {best['table_at_cube']*1e3:.1f} mm")
    print("  home q (right arm): " + ", ".join(f"{j.replace('right_', '').replace('_joint', '')} {data.qpos[model.jnt_qposadr[model.joint(j).id]]:+.3f}" for j in ARM))

    fromto = np.zeros(6)
    hand = [g for g in subtree_geoms(model, "right_elbow_link")
            if model.geom_contype[g] or model.geom_conaffinity[g]]
    d_table = min(mujoco.mj_geomDistance(model, data, g, model.geom("table").id, 1.0, fromto) for g in hand)
    print(f"  home: right forearm/gripper to table {d_table*1000:.0f} mm ({len(hand)} collision geoms)")

    cid = model.camera("head_cam").id
    T_wc = np.eye(4)
    T_wc[:3, :3] = data.cam_xmat[cid].reshape(3, 3) @ R_MJ2CV
    T_wc[:3, 3] = data.cam_xpos[cid]
    p = (np.linalg.inv(T_wc) @ np.r_[data.body("cube").xpos, 1.0])[:3]
    f = (CAM_H / 2) / np.tan(np.deg2rad(CAM_FOVY) / 2)
    u, v = f * p[0] / p[2] + CAM_W / 2, f * p[1] / p[2] + CAM_H / 2
    inside = 0 <= u < CAM_W and 0 <= v < CAM_H and p[2] > 0
    print(f"  home: cube in head camera at ({u:.0f}, {v:.0f}) px of {CAM_W}x{CAM_H}, range {np.linalg.norm(p)*100:.1f} cm "
          f"-> {'in view' if inside else 'NOT in view'}")
    render_preview(model, data)
    print(f"  preview: {RENDER}")


if __name__ == "__main__":
    main()
