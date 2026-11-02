#!/usr/bin/env python3
"""
Latency budget for everything in the VS loop EXCEPT FoundationPose, on this host,
in the `tv` env (where the real controller and driver will run).

  per vision frame (30 Hz)  : decode RGB JPEG + depth PNG, symmetry canonicalise,
                              EKF update, PBVS law, CBF-sized QP, Jacobian, twist->q_dot
  per driver cycle (250 Hz) : EKF predict, integrate, SDK CRC on a LowCmd_

The QP is sized exactly as VISUAL_SERVOING.md §3.7: 6 twist variables, 8 guard
points x 6 barriers = 48 constraints, with and without per-constraint slack.
"""
import os, sys, time, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, cv2

def bench(fn, n=2000, warm=100):
    for _ in range(warm): fn()
    ts = np.empty(n)
    for i in range(n):
        t = time.perf_counter(); fn(); ts[i] = time.perf_counter() - t
    ts *= 1e6
    return ts.mean(), np.percentile(ts, 50), np.percentile(ts, 99)

rows = []
def row(name, stats, rate):
    rows.append((name, rate, *stats))

try:
    prof = subprocess.run(["system76-power", "profile"], capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
    prof = next((l for l in prof if "Profile" in l), "?")
except Exception:
    prof = "?"
print(f"power profile: {prof}")

# ---- image transport decode (per camera, per frame) -------------------------
D = ROOT / "data/fpose_bench/cube50_nominal"
rgb = cv2.imread(str(D / "rgb/000239.png")); dep = cv2.imread(str(D / "depth/000239.png"), -1)
jpg = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
png1 = cv2.imencode(".png", dep, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1]
png3 = cv2.imencode(".png", dep, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1]
print(f"frame sizes: RGB JPEG q90 {jpg.nbytes/1e3:.0f} kB | depth PNG-1 {png1.nbytes/1e3:.0f} kB, PNG-3 {png3.nbytes/1e3:.0f} kB "
      f"| raw depth {dep.nbytes/1e3:.0f} kB  -> at 30 Hz: {(jpg.nbytes+png1.nbytes)*30*8/1e6:.0f} Mbit/s per camera")
row("decode RGB JPEG 848x480", bench(lambda: cv2.imdecode(jpg, cv2.IMREAD_COLOR), 400), "30 Hz")
row("decode depth PNG-1 848x480", bench(lambda: cv2.imdecode(png1, cv2.IMREAD_UNCHANGED), 400), "30 Hz")
row("encode depth PNG-1 (PC2 side, x86 proxy)", bench(lambda: cv2.imencode(".png", dep, [cv2.IMWRITE_PNG_COMPRESSION, 1]), 200), "30 Hz")

# ---- controller maths from the sim code ------------------------------------
import mujoco
from frames import CameraModel, make_T
from vs_servo import PoseEKF, PBVSController
from vs_perception import canonicalise, CUBE_SYM
rng = np.random.default_rng(0)
cam = CameraModel(848, 480, 58.0)
T_star = make_T(np.eye(3), np.array([0, 0, 0.156]))
ekf = PoseEKF(); ekf.update(make_T(np.eye(3), np.array([0.02, -0.01, 0.22])))
ctrl = PBVSController(cam, T_star)
T_meas = make_T(CUBE_SYM[7], np.array([0.021, -0.012, 0.219]))
row("symmetry canonicalise (24)", bench(lambda: canonicalise(T_meas, ekf.T)), "30 Hz")
row("EKF update", bench(lambda: ekf.update(T_meas)), "30 Hz")
row("EKF predict", bench(lambda: ekf.predict(np.array([0.01, 0, 0.02, 0, 0.05, 0]), 0.004)), "250 Hz")
row("PBVS camera_twist (+ FOV projection)", bench(lambda: ctrl.camera_twist(ekf.T, ekf.entropy)), "30 Hz")
J = rng.normal(size=(6, 7)); Rwc = np.eye(3); v = np.array([0.01, 0, 0.02, 0, 0.05, 0])
row("twist -> q_dot (DLS 6x7)", bench(lambda: PBVSController.twist_to_dq(v, Rwc, J, 0.05)), "30 Hz")

# ---- CBF-sized QP on casadi -------------------------------------------------
import casadi as ca
nv, nc = 6, 48
A = rng.normal(size=(nc, nv)); b = -np.abs(rng.normal(size=nc)); b[:6] = 0.2      # a few active
v_nom = rng.normal(size=nv) * 0.05
for slack in (False, True):
    if slack:
        n = nv + nc
        Hq = np.diag(np.r_[np.ones(nv) * 2, np.ones(nc) * 2e4]); g = np.r_[-2 * v_nom, np.zeros(nc)]
        Aq = np.hstack([A, np.eye(nc)]); lbx = np.r_[-np.ones(nv) * 0.3, np.zeros(nc)]; ubx = np.r_[np.ones(nv) * 0.3, np.full(nc, np.inf)]
    else:
        n = nv; Hq = np.eye(nv) * 2; g = -2 * v_nom; Aq = A; lbx = -np.ones(nv) * 0.3; ubx = np.ones(nv) * 0.3
    for plugin, opts in (("osqp", {"osqp": {"verbose": False, "eps_abs": 1e-6, "eps_rel": 1e-6}, "error_on_fail": False}),
                         ("qpoases", {"printLevel": "none", "error_on_fail": False})):
        try:
            S = ca.conic("S", plugin, {"h": ca.Sparsity.dense(n, n), "a": ca.Sparsity.dense(nc, n)}, opts)
            args = dict(h=Hq, g=g, a=Aq, lba=b, uba=np.full(nc, np.inf), lbx=lbx, ubx=ubx)
            S(**args)
            row(f"CBF QP {plugin} ({'54 var, slack' if slack else '6 var, hard'})", bench(lambda: S(**args), 300, 20), "30 Hz")
        except Exception as e:
            print(f"  {plugin} slack={slack}: {type(e).__name__}: {str(e)[:80]}")

# ---- pinocchio on the Dex1 robot model --------------------------------------
try:
    import pinocchio as pin
    urdf = ROOT / "assets/_unitree_ros/robots/g1_description/g1_29dof_mode_15_with_dex1_1.urdf"
    model = pin.buildModelFromUrdf(str(urdf)); data = model.createData()
    fid = model.getFrameId("right_wrist_yaw_link"); q = pin.neutral(model)
    def jac():
        pin.computeJointJacobians(model, data, q); pin.updateFramePlacements(model, data)
        return pin.getFrameJacobian(model, data, fid, pin.LOCAL_WORLD_ALIGNED)
    row(f"pinocchio FK+frame Jacobian (nq={model.nq})", bench(jac), "30 Hz")
    row("pinocchio RNEA gravity FF", bench(lambda: pin.rnea(model, data, q, np.zeros(model.nv), np.zeros(model.nv))), "250 Hz")
except Exception as e:
    print(f"  pinocchio: {type(e).__name__}: {str(e)[:120]}")

# ---- driver-side per-cycle work --------------------------------------------
try:
    from unitree_sdk2py.utils.crc import CRC
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    crc, msg = CRC(), unitree_hg_msg_dds__LowCmd_()
    row("SDK CRC on hg LowCmd_ (35 motors)", bench(lambda: crc.Crc(msg), 2000), "250 Hz")
except Exception as e:
    print(f"  CRC: {type(e).__name__}: {str(e)[:120]}")

# ---- report + budget --------------------------------------------------------
print(f"\n{'stage':46s} {'rate':>7} {'mean µs':>9} {'p50 µs':>8} {'p99 µs':>8}")
for name, rate, mean, p50, p99 in rows:
    print(f"{name:46s} {rate:>7} {mean:9.1f} {p50:8.1f} {p99:8.1f}")
per30 = sum(m for n, r, m, _, _ in rows if r == "30 Hz" and "encode" not in n and "54 var" not in n and "qpoases" not in n)
per30_slack = per30 - next(m for n, r, m, _, _ in rows if "osqp (6 var" in n) + next(m for n, r, m, _, _ in rows if "osqp (54 var" in n)
per250 = sum(m for n, r, m, _, _ in rows if r == "250 Hz")
print(f"\nper vision frame (decode 1 camera + maths, osqp hard) : {per30/1e3:6.2f} ms of a 33.3 ms period")
print(f"per vision frame, osqp with slack                     : {per30_slack/1e3:6.2f} ms")
print(f"per driver cycle (EKF predict + RNEA + CRC)           : {per250/1e3:6.2f} ms of a 4.0 ms period")
