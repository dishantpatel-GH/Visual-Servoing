#!/usr/bin/env python3
"""
M1: run the visual servo in MuJoCo against simulated perception.

Deliberately NOT running the real perception stack yet. The controller is
debugged against ground truth plus injected noise, latency, dropouts, symmetry
flips and self-occlusion, because those are the properties that break servo
loops and they are far cheaper to isolate here than behind FoundationPose.

  python scripts/run_servo.py                 # nominal
  python scripts/run_servo.py --perfect       # no noise/latency, sanity check
  python scripts/run_servo.py --trials 20     # randomised handoff, report stats
"""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco
from pathlib import Path
from frames import Frames, CameraModel, make_T, inv_T, se3_error
from joint_pd import JointPD
from vs_perception import FakePoseEstimator, canonicalise
from vs_servo import PoseEKF, PBVSController

ROOT = Path(__file__).parent.parent
ARM  = [f"right_{j}_joint" for j in ("shoulder_pitch","shoulder_roll","shoulder_yaw",
                                     "elbow","wrist_roll","wrist_pitch","wrist_yaw")]
CAM, BODY, GEOM = "wrist_cam_right", "block_red", "block_red_geom"

ap = argparse.ArgumentParser()
ap.add_argument("--trials", type=int, default=1)
ap.add_argument("--perfect", action="store_true")
ap.add_argument("--seconds", type=float, default=6.0)
ap.add_argument("--quiet", action="store_true")
a = ap.parse_args()

m = mujoco.MjModel.from_xml_path(str(ROOT/"sim/g1_vs_scene.xml"))
grasp = json.loads((ROOT/"sim/grasps"/f"{BODY}.json").read_text())
T_star = np.array(grasp["T_cam_obj_desired"])
jid  = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
qadr = np.array([m.jnt_qposadr[jid(j)] for j in ARM])
dofs = np.array([m.jnt_dofadr[jid(j)] for j in ARM])
cam  = CameraModel.from_model(m, CAM)
dt   = m.opt.timestep
lo   = np.array([m.jnt_range[jid(j)][0] for j in ARM])
hi   = np.array([m.jnt_range[jid(j)][1] for j in ARM])


def trial(seed, log=False):
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    rng = np.random.default_rng(seed)
    if seed > 0:                       # randomise the handoff the planner delivers
        d.qpos[qadr] += rng.uniform(-0.06, 0.06, len(qadr))
    mujoco.mj_forward(m, d)

    F   = Frames(m, d)
    pd  = JointPD(m)
    q_des = pd.q(d)
    act = np.array([list(pd.jids).index(jid(j)) for j in ARM])   # arm slots in ctrl
    ctrl  = PBVSController(cam, T_star)
    ekf   = PoseEKF()
    percept = FakePoseEstimator(
        F, cam, CAM, BODY, GEOM, dt, seed=seed,
        rate_hz=30.0,
        latency_s = 0.0   if a.perfect else 0.070,
        sigma_t   = 0.0   if a.perfect else 0.0025,
        sigma_r_deg = 0.0 if a.perfect else 1.5,
        dropout_p = 0.0   if a.perfect else 0.02,
        symmetry  = not a.perfect,
        occlusion_check = not a.perfect)

    p_blk0 = F.T_world_body(BODY)[:3,3].copy()
    hist, renderer = [], None
    if not a.perfect:
        renderer = mujoco.Renderer(m, height=cam.height, width=cam.width)
    try:
        for k in range(int(a.seconds/dt)):
            meas = percept.step(m, d, renderer)
            if meas is not None:
                if ekf.ready: meas = canonicalise(meas, ekf.T)
                ekf.update(meas)
            if ekf.ready:
                ekf.predict(ctrl.last_v, dt)
                v_cam = ctrl.camera_twist(ekf.T, ekf.entropy)
                J  = F.jac_site(f"{CAM}_site", dofs)
                Rw = F.T_world_cam(CAM)[:3,:3]
                dq = PBVSController.twist_to_dq(v_cam, Rw, J, ctrl.dls)
                q_des[act] = np.clip(q_des[act] + dq*dt, lo, hi)
            pd.step(d, q_des, tau_ff=d.qfrc_bias[pd.vadr])
            mujoco.mj_step(m, d)
            if k % 25 == 0:
                e_true = ctrl.error(F.T_cam_obj(CAM, BODY))
                hist.append((k*dt, np.linalg.norm(e_true[:3]), np.linalg.norm(e_true[3:])))
    finally:
        if renderer is not None: renderer.close()

    F = Frames(m, d)
    e_true  = ctrl.error(F.T_cam_obj(CAM, BODY))
    p_tcp   = F.T_world_site("right_grasp_tcp")[:3,3]
    p_blk   = F.T_world_body(BODY)[:3,3]
    return dict(cam_pos_mm=np.linalg.norm(e_true[:3])*1000,
                cam_rot_deg=np.degrees(np.linalg.norm(e_true[3:])),
                tcp_to_block_mm=np.linalg.norm(p_tcp-p_blk)*1000,
                block_moved_mm=np.linalg.norm(p_blk-p_blk0)*1000,
                meas=percept.n_meas, drop=percept.n_drop, occ=percept.n_occ,
                hist=hist)


mode = "PERFECT perception" if a.perfect else \
       "30 Hz, 70 ms latency, 2.5 mm / 1.5 deg noise, 2% dropout, cube symmetry, self-occlusion"
print(f"M1 visual servo -- {mode}")
print(f"goal T*_cam_obj: object at ({cam.project(T_star[:3,3])[0]:.0f},"
      f"{cam.project(T_star[:3,3])[1]:.0f}) px, {np.linalg.norm(T_star[:3,3])*100:.1f} cm\n")

if a.trials == 1:
    r = trial(0, log=True)
    print(f"{'t [s]':>6} {'pos err [mm]':>13} {'rot err [deg]':>14}")
    for t, ep, er in r["hist"][::4]:
        print(f"{t:6.2f} {ep*1000:13.1f} {np.degrees(er):14.2f}")
    print(f"\nfinal camera-frame error : {r['cam_pos_mm']:.2f} mm, {r['cam_rot_deg']:.2f} deg")
    print(f"TCP to block centre      : {r['tcp_to_block_mm']:.2f} mm")
    print(f"perception               : {r['meas']} good, {r['drop']} lost "
          f"({r['occ']} to self-occlusion)")
else:
    rs = [trial(s) for s in range(a.trials)]
    P = np.array([r["cam_pos_mm"] for r in rs]); R = np.array([r["cam_rot_deg"] for r in rs])
    T = np.array([r["tcp_to_block_mm"] for r in rs])
    ok = (P < 5.0).mean()*100
    print(f"{a.trials} trials, randomised handoff (+/- 0.06 rad per arm joint)")
    print(f"  camera-frame pos err : median {np.median(P):6.2f} mm   90th {np.percentile(P,90):6.2f} mm   max {P.max():6.2f}")
    print(f"  camera-frame rot err : median {np.median(R):6.2f} deg  90th {np.percentile(R,90):6.2f} deg")
    print(f"  TCP to block centre  : median {np.median(T):6.2f} mm   max {T.max():6.2f} mm")
    print(f"  converged < 5 mm     : {ok:.0f} %   <- M1 gate")
