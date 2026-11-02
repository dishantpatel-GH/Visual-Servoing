#!/usr/bin/env python3
"""
Turn a teleop/VS trial log into a CSV, per-demo renders and an error report.

    ~/miniforge3/envs/tv/bin/python scripts/analyse_trials.py data/trials/trials_*.jsonl

Writes <log>_analysis/ next to the log:
    successful_demos.csv   one row per converged demo
    demo_NN.png            the robot at that demo's VS start pose, with the cube
    report.html            error charts + the render gallery, self-contained

Only converged demos go in the CSV and the charts; the failures are counted and
named in the report but never averaged into the numbers.

The log records the seven arm joints but not the waist, so the waist angles are
recovered by fitting all trials at once -- three unknowns against 6 DoF x N
observations. The fit residual is printed and embedded in the report; if it is
not sub-millimetre the renders are not trustworthy and the report says so.
"""

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "teleop"))
from config_vs import T_TCP_CAM                                    # noqa: E402

XML = ROOT / "sim" / "g1_dex1_teleop.xml"
ARM_J = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
         "wrist_roll", "wrist_pitch", "wrist_yaw")
WAIST_J = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")

# Validated categorical slots (dataviz reference palette), light / dark.
SERIES = [("#2a78d6", "#3987e5"), ("#eb6834", "#d95926"), ("#1baf7a", "#199e70")]


def rot_deg(A, B):
    return float(np.degrees(np.linalg.norm(R.from_matrix(A @ B.T).as_rotvec())))


class Scene:
    """The MuJoCo model, posed from a trial record."""

    def __init__(self, arm="right"):
        self.m = mujoco.MjModel.from_xml_path(str(XML))
        self.d = mujoco.MjData(self.m)
        mujoco.mj_resetDataKeyframe(self.m, self.d, self.m.key("home").id)
        self.q_home = self.d.qpos.copy()
        self.arm_adr = [self.m.jnt_qposadr[self.m.joint(f"{arm}_{j}_joint").id] for j in ARM_J]
        self.waist_adr = [self.m.jnt_qposadr[self.m.joint(j).id] for j in WAIST_J]
        self.cube_adr = self.m.jnt_qposadr[self.m.joint("cube_free").id]
        self.tcp = f"{arm}_tcp"
        self.table_bid = self.m.body("table").id
        self.table_half_z = float(self.m.geom("table").size[2])
        # the goal marker is a mocap prop from the teleop scene; it has no meaning here
        tgt = self.m.body("tcp_target").id
        self.m.geom_rgba[[g for g in range(self.m.ngeom)
                          if self.m.geom_bodyid[g] == tgt], 3] = 0.0

    def pose(self, q_waist, q_arm):
        self.d.qpos[:] = self.q_home
        self.d.qpos[self.waist_adr] = q_waist
        self.d.qpos[self.arm_adr] = q_arm
        mujoco.mj_kinematics(self.m, self.d)

    def frame(self, kind, name):
        o = self.d.body(name) if kind == "body" else self.d.site(name)
        T = np.eye(4)
        T[:3, :3] = np.asarray(o.xmat).reshape(3, 3)
        T[:3, 3] = o.xpos
        return T

    def tcp_in_pelvis(self):
        return np.linalg.inv(self.frame("body", "pelvis")) @ self.frame("site", self.tcp)

    def place_cube(self, T_cam_obj):
        """Cube in world = TCP -> camera -> cube, and drop the table under it."""
        T_w_cube = self.frame("site", self.tcp) @ T_TCP_CAM @ T_cam_obj
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, T_w_cube[:3, :3].flatten())
        self.d.qpos[self.cube_adr:self.cube_adr + 3] = T_w_cube[:3, 3]
        self.d.qpos[self.cube_adr + 3:self.cube_adr + 7] = q
        # the real table pose was never logged; derive it from the cube's own
        # bottom face so the floor in the picture is measured, not invented
        half = float(self.m.geom("cube").size[2])
        bottom = T_w_cube[:3, 3] - half * T_w_cube[:3, 2]
        self.m.body_pos[self.table_bid] = [T_w_cube[0, 3], T_w_cube[1, 3],
                                           bottom[2] - self.table_half_z]
        mujoco.mj_kinematics(self.m, self.d)
        return T_w_cube


def fit_waist(scene, starts):
    """Recover the waist angles the whole session was run at."""
    def resid(qw):
        out = []
        for r in starts:
            scene.pose(qw, r["arm_q_measured"])
            e, g = scene.tcp_in_pelvis(), np.array(r["hand_pelvis"]["T"])
            out += list((e[:3, 3] - g[:3, 3]) * 1000)
            out += list(np.degrees(R.from_matrix(e[:3, :3] @ g[:3, :3].T).as_rotvec()))
        return np.array(out)

    before = resid(scene.q_home[scene.waist_adr]).reshape(-1, 6)
    sol = least_squares(resid, scene.q_home[scene.waist_adr], xtol=1e-14, ftol=1e-14)
    after = resid(sol.x).reshape(-1, 6)
    return sol.x, {
        "pos_rms_before_mm": float(np.sqrt((before[:, :3] ** 2).sum(1).mean())),
        "pos_rms_mm": float(np.sqrt((after[:, :3] ** 2).sum(1).mean())),
        "pos_max_mm": float(np.sqrt((after[:, :3] ** 2).sum(1)).max()),
        "rot_rms_deg": float(np.sqrt((after[:, 3:] ** 2).sum(1).mean())),
        "waist_deg": np.degrees(sol.x).tolist(),
    }


def render(scene, q_waist, rec, size=(900, 700)):
    """The robot at this demo's VS start pose, with the cube where the tracker saw it."""
    T_cube = scene.place_cube(np.array(rec["cube_cam"]["T"]))
    T_tcp = scene.frame("site", scene.tcp)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = 0.5 * (T_cube[:3, 3] + T_tcp[:3, 3])
    cam.distance, cam.azimuth, cam.elevation = 0.78, 150, -18
    with mujoco.Renderer(scene.m, size[1], size[0]) as r:
        opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(opt)
        r.update_scene(scene.d, camera=cam, scene_option=opt)
        return r.render()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path)
    ap.add_argument("--arm", default="right")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--no-pdf", action="store_true", help="skip the PDF")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.log)]
    hdr = next(r for r in rows if r["event"] == "session")
    starts = {r["trial"]: r for r in rows if r["event"] == "trial_start"}
    ends = {r["trial"]: r for r in rows if r["event"] == "trial_end"}
    goal = np.array(hdr["goal_cam"]["T"])

    ok = [t for t in sorted(ends) if ends[t].get("converged")]
    bad = [t for t in sorted(ends) if not ends[t].get("converged")]
    unfinished = sorted(set(starts) - set(ends))
    print(f"{len(ends)} completed trials: {len(ok)} converged, {len(bad)} failed {bad or ''}"
          + (f"; {unfinished} started but never run" if unfinished else ""))

    out = args.log.parent / f"{args.log.stem}_analysis"
    out.mkdir(parents=True, exist_ok=True)

    scene = Scene(args.arm)
    q_waist, fit = fit_waist(scene, [starts[t] for t in sorted(starts)])
    print(f"waist recovered at {np.round(fit['waist_deg'], 2)} deg; FK residual "
          f"{fit['pos_rms_before_mm']:.1f} -> {fit['pos_rms_mm']:.2f} mm RMS "
          f"(worst {fit['pos_max_mm']:.2f} mm)")

    # ---- rows ----------------------------------------------------------
    T_CT = np.linalg.inv(T_TCP_CAM)
    recs = []
    for t in ok:
        s, e = starts[t], ends[t]
        # The SE(3) error the controller actually drove to zero: T_c_c*, the pose
        # the camera still has to reach. Its translation norm reproduces the number
        # printed on screen to 0.06 mm. Do NOT use (cube_pos - goal_pos): that mixes
        # the rotation error in through the ~98 mm camera-to-cube lever arm and
        # inflates a 1 mm error to 2.5 mm.
        Tf = np.array(e["cube_cam_filtered"]["T"])      # exactly the controller's input
        E_cam = Tf @ np.linalg.inv(goal)
        E_tcp = T_TCP_CAM @ E_cam @ T_CT                # same error, read at the gripper
        tc, rc = E_cam[:3, 3] * 1000, np.degrees(R.from_matrix(E_cam[:3, :3]).as_rotvec())
        tt, rt = E_tcp[:3, 3] * 1000, np.degrees(R.from_matrix(E_tcp[:3, :3]).as_rotvec())
        S = np.array(s["cube_cam"]["T"]) @ np.linalg.inv(goal)
        scene.pose(q_waist, s["arm_q_measured"])
        hp = scene.tcp_in_pelvis()
        recs.append(dict(
            trial=t,
            # camera frame, the frame the goal is defined in and the loop closed in
            err_tx_mm=tc[0], err_ty_mm=tc[1], err_tz_mm=tc[2],
            err_rx_deg=rc[0], err_ry_deg=rc[1], err_rz_deg=rc[2],
            err_pos_mm=float(np.linalg.norm(tc)), err_rot_deg=float(np.linalg.norm(rc)),
            # the same error read at the TCP: adds (I-R_err) x the 74 mm camera offset
            err_tcp_tx_mm=tt[0], err_tcp_ty_mm=tt[1], err_tcp_tz_mm=tt[2],
            err_tcp_rx_deg=rt[0], err_tcp_ry_deg=rt[1], err_tcp_rz_deg=rt[2],
            # where the demo began
            start_pos_mm=float(np.linalg.norm(S[:3, 3]) * 1000),
            start_rot_deg=rot_deg(np.array(s["cube_cam"]["T"])[:3, :3], goal[:3, :3]),
            start_lateral_mm=s["error_vs_grasp"]["lateral_mm"],
            start_along_mm=s["error_vs_grasp"]["along_mm"],
            start_hand_x_m=hp[0, 3], start_hand_y_m=hp[1, 3], start_hand_z_m=hp[2, 3],
            # final cube pose in the camera frame, as measured
            cube_cam_x_mm=np.array(e["cube_cam"]["T"])[0, 3] * 1000,
            cube_cam_y_mm=np.array(e["cube_cam"]["T"])[1, 3] * 1000,
            cube_cam_z_mm=np.array(e["cube_cam"]["T"])[2, 3] * 1000,
            cube_quat_x=e["cube_cam"]["quat_xyzw"][0], cube_quat_y=e["cube_cam"]["quat_xyzw"][1],
            cube_quat_z=e["cube_cam"]["quat_xyzw"][2], cube_quat_w=e["cube_cam"]["quat_xyzw"][3],
            snaps=e.get("snaps"), duration_s=e["timestamp"] - s["timestamp"],
        ))

    import csv
    csv_path = out / "successful_demos.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
        w.writeheader()
        for r in recs:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {csv_path}  ({len(recs)} rows)")

    # ---- renders -------------------------------------------------------
    shots = {}
    if not args.no_render:
        import cv2
        for t in ok:
            scene.pose(q_waist, starts[t]["arm_q_measured"])
            img = render(scene, q_waist, starts[t])
            p = out / f"demo_{t:02d}.png"
            cv2.imwrite(str(p), img[..., ::-1])          # MuJoCo gives RGB, cv2 wants BGR
            shots[t] = base64.b64encode(p.read_bytes()).decode()
        print(f"wrote {len(shots)} renders to {out}/demo_NN.png")

    (out / "fit.json").write_text(json.dumps(fit, indent=2))
    build_report(out, hdr, recs, ok, bad, unfinished, fit, shots, goal)
    print(f"wrote {out / 'report.html'}")
    if not args.no_pdf:
        write_pdf(out / "report.html", out / "report.pdf")


def write_pdf(html, pdf):
    """
    Print the report through headless Chrome. The page carries its own @media print
    rules -- light tokens whatever the screen theme is, no page breaks through a
    chart, and the 31-column table dropped in favour of pointing at the CSV.
    """
    import shutil
    import subprocess
    exe = next((shutil.which(b) for b in
                ("google-chrome", "chromium", "chromium-browser", "google-chrome-stable")
                if shutil.which(b)), None)
    if exe is None:
        print("no Chrome/Chromium found; skipping the PDF "
              "(open report.html and print to PDF, or pass --no-pdf)")
        return
    cmd = [exe, "--headless", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
           f"--print-to-pdf={pdf}", "--virtual-time-budget=8000", html.resolve().as_uri()]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if pdf.exists() and pdf.stat().st_size > 1000:
        print(f"wrote {pdf}  ({pdf.stat().st_size/2**20:.1f} MB)")
    else:
        print(f"PDF failed: {(r.stderr or r.stdout)[-300:]}")


def build_report(out, hdr, recs, ok, bad, unfinished, fit, shots, goal):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from report_template import render_html
    (out / "report.html").write_text(
        render_html(hdr, recs, ok, bad, unfinished, fit, shots, goal, SERIES))


if __name__ == "__main__":
    main()
