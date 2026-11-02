#!/usr/bin/env python3
"""
Teach-by-showing: record the servo goal for one (object, grasp).

The goal is the desired object pose IN THE WRIST-CAMERA FRAME, T*_cam_obj.
Defining it there rather than in the world is the whole point: goal and
measurement then come from the same camera, so hand-eye error, arm kinematic
error and torso sway cancel out of the loop instead of biasing its fixed point.

Procedure: solve IK to put the TCP exactly on the object in a good grasp
orientation, then read off T_cam_obj. On hardware this is teleop plus one
FoundationPose reading, not IK -- but it produces the same artefact.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco
from pathlib import Path
from frames import Frames, CameraModel, make_T
from ik import dls_ik

ROOT = Path(__file__).parent.parent
XML  = ROOT/"sim/g1_vs_scene.xml"
OUT  = ROOT/"sim/grasps"; OUT.mkdir(parents=True, exist_ok=True)

TARGET = sys.argv[1] if len(sys.argv) > 1 else "block_red"
AZIM, FLIP = 30.0, +1          # same family the handoff search chose

ARM = [f"right_{j}_joint" for j in ("shoulder_pitch","shoulder_roll","shoulder_yaw",
                                    "elbow","wrist_roll","wrist_pitch","wrist_yaw")]
PRESHAPE = {"right_hand_thumb_0_joint":0.6283, "right_hand_thumb_1_joint":0.4346, "right_hand_thumb_2_joint":-1.0472, "right_hand_index_0_joint":0.9425, "right_hand_index_1_joint":1.0472, "right_hand_middle_0_joint":0.9425, "right_hand_middle_1_joint":1.0472}
CLOSED   = {"right_hand_thumb_0_joint":0.754, "right_hand_thumb_1_joint":0.5215, "right_hand_thumb_2_joint":-1.2566, "right_hand_index_0_joint":1.131, "right_hand_index_1_joint":1.2566, "right_hand_middle_0_joint":1.131, "right_hand_middle_1_joint":1.2566}

m = mujoco.MjModel.from_xml_path(str(XML)); d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
jid  = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
qadr = np.array([m.jnt_qposadr[jid(j)] for j in ARM])
dofs = np.array([m.jnt_dofadr[jid(j)] for j in ARM])
lo   = np.array([m.jnt_range[jid(j)][0] for j in ARM])
hi   = np.array([m.jnt_range[jid(j)][1] for j in ARM])
for k,v in PRESHAPE.items(): d.qpos[m.jnt_qposadr[jid(k)]] = v
mujoco.mj_forward(m, d)
q_seed = d.qpos[qadr].copy()

p_blk = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, TARGET)].copy()
tcp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_grasp_tcp")

def hand_table_contacts():
    """Contacts between any right-hand/wrist geom and the table."""
    n = 0
    for c in range(d.ncon):
        b = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
             for g in (d.contact[c].geom1, d.contact[c].geom2)]
        if any(x == "table" for x in b) and any(x.startswith("right_") for x in b):
            n += 1
    return n

def try_grasp(elev, lift):
    """Solve IK for a grasp at the block centre raised by `lift`, and report
    whether the hand ends up jammed into the table."""
    e, a = np.deg2rad(elev), np.deg2rad(AZIM)
    u = np.array([-np.cos(e)*np.cos(a), -np.cos(e)*np.sin(a), np.sin(e)])
    x_ax = -u
    y_ax = FLIP*np.cross(np.array([0.,0.,1.]), x_ax); y_ax /= np.linalg.norm(y_ax)
    R = np.column_stack([x_ax, y_ax, np.cross(x_ax, y_ax)])
    target = p_blk + np.array([0., 0., lift])
    mujoco.mj_resetDataKeyframe(m, d, 0)
    for k,v in PRESHAPE.items(): d.qpos[m.jnt_qposadr[jid(k)]] = v
    mujoco.mj_forward(m, d)
    ok, ep, er, it = dls_ik(m, d, tcp, make_T(R, target), qadr, dofs, lo, hi, q_seed)
    mujoco.mj_forward(m, d)
    return ok, ep, er, hand_table_contacts(), R, target

# The fingertips sit ~29 mm beyond the TCP along the hand's approach axis, so
# aiming the TCP at the centre of a 45 mm block resting on a table drives them
# through the surface. Search over approach elevation and a vertical lift and
# take the first grasp that is both reachable and clear of the table -- i.e.
# pinch the upper part of the block, which is what a person does too.
best = None
VERBOSE = os.environ.get("TEACH_VERBOSE")
if VERBOSE: print(f"{'elev':>5} {'lift mm':>8} {'IK':>4} {'err mm':>7} {'hand-table contacts':>20}")
for elev in (85, 75, 65, 55, 45):
    for lift in (0.000, 0.005, 0.010, 0.015, 0.020, 0.025):
        ok, ep, er, ncon, R, target = try_grasp(elev, lift)
        if VERBOSE: print(f"{elev:5d} {lift*1000:8.0f} {'ok' if ok else 'FAIL':>4} {ep*1000:7.2f} {ncon:20d}")
        if ok and ncon == 0 and best is None:
            best = (elev, lift, ep, er, R, target)
            if not VERBOSE: break
    if best and not VERBOSE: break
assert best, "no collision-free grasp found -- widen the search"
ELEV, LIFT, ep, er, R_des, target = best
try_grasp(ELEV, LIFT)          # leave d at the chosen solution
print(f"grasp: elevation {ELEV} deg, lift {LIFT*1000:.0f} mm above block centre")
print(f"IK: converged ({ep*1000:.2f} mm, {np.degrees(er):.2f} deg), 0 hand-table contacts")

F   = Frames(m, d)
cam = CameraModel.from_model(m, "wrist_cam_right")
T_star = F.T_cam_obj("wrist_cam_right", TARGET)
uv     = cam.project(T_star[:3,3])

print(f"\ngoal T*_cam_obj for {TARGET}:")
print(f"  translation  {np.round(T_star[:3,3],4)}   range {np.linalg.norm(T_star[:3,3])*100:.1f} cm")
print(f"  projects to  ({uv[0]:.0f}, {uv[1]:.0f}) px  of {cam.width}x{cam.height}"
      f"   ({'in view' if cam.in_view(uv,8)[0] else 'OUT OF VIEW'})")
print(f"  D405 range   {'OK' if 0.07 < np.linalg.norm(T_star[:3,3]) < 0.50 else 'OUT OF RANGE'}")

# a cube has 24 rotational symmetries; the servo must quotient by them or it
# chases a goal that flips discontinuously as the estimator changes branch
rec = dict(object=TARGET, camera="wrist_cam_right", frame="opencv_optical",
           T_cam_obj_desired=T_star.tolist(),
           q_arm_at_grasp=d.qpos[qadr].tolist(),
           preshape=PRESHAPE, closed=CLOSED,
           symmetry="cube24", approach=dict(elev=ELEV, azim=AZIM, flip=FLIP, lift=LIFT))
(OUT/f"{TARGET}.json").write_text(json.dumps(rec, indent=2))
print(f"\nwrote {OUT/(TARGET+'.json')}")
