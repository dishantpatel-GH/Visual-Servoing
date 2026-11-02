#!/usr/bin/env python3
"""
M2a gate: how often does the current controller actually lose the target?

Layers 0-2 of VISUAL_SERVOING.md §3.7 are only worth building if the plain
PBVS + minimum-norm DLS controller genuinely drops the object out of frame. This
measures that, over randomised handoffs, and reports it three ways:

  frames lost   fraction of vision steps with the target unusable
  trials lost   fraction of runs that lost it at least once
  t_first       how far into the run the first loss happens

"Lost" follows the doc: any guard point outside the frame margin, the centre
occluded by the robot's own hand, or the target outside the D405 depth window.

Measurement window is the APPROACH — from the handoff until the servo converges,
times out, or the hand first touches the table (§5.6 still blocks the grasp
itself, and jamming into the table would corrupt the statistic).

  python scripts/measure_target_loss.py --trials 30
  python scripts/measure_target_loss.py --trials 30 --spread 0.20
"""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco
from pathlib import Path
from frames import Frames, CameraModel, inv_T
from joint_pd import JointPD
from vs_servo import PBVSController

ROOT = Path(__file__).parent.parent
ARM  = [f"right_{j}_joint" for j in ("shoulder_pitch","shoulder_roll","shoulder_yaw",
                                     "elbow","wrist_roll","wrist_pitch","wrist_yaw")]
CAM, BODY, GEOM = "wrist_cam_right", "block_red", "block_red_geom"
MARGIN, ZMIN, ZMAX = 40, 0.07, 0.50

ap = argparse.ArgumentParser()
ap.add_argument("--trials", type=int, default=30)
ap.add_argument("--spread", type=float, default=0.12, help="handoff perturbation, rad")
ap.add_argument("--seconds", type=float, default=4.0)
ap.add_argument("--cbf", action="store_true", help="enable the §3.7 filter")
a = ap.parse_args()

m = mujoco.MjModel.from_xml_path(str(ROOT/"sim/g1_vs_scene.xml"))
T_star = np.array(json.loads((ROOT/"sim/grasps"/f"{BODY}.json").read_text())["T_cam_obj_desired"])
jid  = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
qadr = np.array([m.jnt_qposadr[jid(j)] for j in ARM])
dofs = np.array([m.jnt_dofadr[jid(j)] for j in ARM])
lo   = np.array([m.jnt_range[jid(j)][0] for j in ARM])
hi   = np.array([m.jnt_range[jid(j)][1] for j in ARM])
cam  = CameraModel.from_model(m, CAM); dt = m.opt.timestep
gid  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, GEOM)
HALF = float(m.geom_size[gid][0])
# guard points: the 8 corners of the object, in its own frame
CORNERS = HALF*np.array([[sx,sy,sz] for sx in (-1,1) for sy in (-1,1) for sz in (-1,1)], float)

def guard_uv(F):
    T = F.T_cam_obj(CAM, BODY)
    P = (T[:3,:3] @ CORNERS.T).T + T[:3,3]
    return cam.project(P), P[:,2], T

def table_contact(d):
    for c in range(d.ncon):
        b = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
             for g in (d.contact[c].geom1, d.contact[c].geom2)]
        if any(x == "table" for x in b) and any(x.startswith("right_") for x in b):
            return True
    return False

def trial(seed, renderer):
    d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0)
    rng = np.random.default_rng(seed)
    d.qpos[qadr] += rng.uniform(-a.spread, a.spread, len(qadr))
    mujoco.mj_forward(m, d)
    F, pd = Frames(m, d), JointPD(m)
    q_des = pd.q(d); act = np.array([list(pd.jids).index(jid(j)) for j in ARM])
    ctrl = PBVSController(cam, T_star)
    nseen = nlost = 0; t_first = None; reason = {}
    for k in range(int(a.seconds/dt)):
        if k % int(round(1/(30*dt))) == 0:                 # 30 Hz vision step
            uv, Z, T = guard_uv(F)
            why = None
            if not cam.in_view(uv, MARGIN).all():  why = "out of frame"
            elif Z.min() < ZMIN or Z.max() > ZMAX: why = "depth window"
            else:
                c = cam.project(T[:3,3])
                renderer.enable_segmentation_rendering()
                renderer.update_scene(d, camera=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, CAM))
                seg = renderer.render()[:,:,0]
                u, v = int(np.clip(c[0],0,cam.width-1)), int(np.clip(c[1],0,cam.height-1))
                if seg[v,u] != gid: why = "self-occluded"
            nseen += 1
            if why:
                nlost += 1; reason[why] = reason.get(why,0)+1
                if t_first is None: t_first = k*dt
        v_cam = ctrl.camera_twist(F.T_cam_obj(CAM, BODY))
        dq = PBVSController.twist_to_dq(v_cam, F.T_world_cam(CAM)[:3,:3],
                                        F.jac_site(f"{CAM}_site", dofs), ctrl.dls)
        q_des[act] = np.clip(q_des[act] + dq*dt, lo, hi)
        pd.step(d, q_des, tau_ff=d.qfrc_bias[pd.vadr]); mujoco.mj_step(m, d)
        e = ctrl.error(F.T_cam_obj(CAM, BODY))
        if np.linalg.norm(e[:3]) < 0.005: break            # converged
        if table_contact(d): break                          # §5.6 -- stop the clock
    return nseen, nlost, t_first, reason

print(f"target-loss rate, {a.trials} trials, handoff perturbed +/-{a.spread} rad")
print(f"  lost := any of 8 guard corners outside a {MARGIN} px margin,"
      f" centre self-occluded, or depth outside [{ZMIN*100:.0f},{ZMAX*100:.0f}] cm\n")
tot_s = tot_l = 0; lost_trials = []; firsts = []; why_all = {}
with mujoco.Renderer(m, height=cam.height, width=cam.width) as r:
    for s in range(a.trials):
        ns, nl, tf, why = trial(s, r)
        tot_s += ns; tot_l += nl
        if nl: lost_trials.append(s); firsts.append(tf if tf is not None else np.nan)
        for k_, v_ in why.items(): why_all[k_] = why_all.get(k_,0)+v_
print(f"  frames lost : {tot_l}/{tot_s}  ({100*tot_l/max(tot_s,1):.1f} %)")
print(f"  trials lost : {len(lost_trials)}/{a.trials}  ({100*len(lost_trials)/a.trials:.0f} %)")
if firsts: print(f"  t_first     : median {np.nanmedian(firsts):.2f} s   earliest {np.nanmin(firsts):.2f} s")
print(f"  causes      : " + (", ".join(f"{k} {v}" for k,v in sorted(why_all.items(), key=lambda x:-x[1])) or "none"))
