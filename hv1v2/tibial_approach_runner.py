#!/usr/bin/env python3
"""
tibial_approach_runner.py for the HV1V2 -- bring the right arm, by itself, to a
pose where the WRIST camera can see the tibial plate, around whatever the HEAD
camera sees in the way; then pick and place as before. MuJoCo with physics;
the real robot is not wired in yet.

    ~/miniforge3/envs/tv/bin/python hv1v2/tibial_approach_runner.py
    ~/miniforge3/envs/tv/bin/python hv1v2/tibial_approach_runner.py --selftest

    'c'  CAPTURE + PLAN  one look through the head camera, then cuRobo plans
    'g'  GO              replay the planned route on the arm ('t' stops it)
    'y'  PICK   'f'  PLACE   't'  stop   -- hv1v2/tibial_base_plate_pick_place_VS.py
    teleop keys as in hv1v2/keyboard_teleop.py

    --prop X Y HEIGHT   stand an 80 x 80 mm box of that height on the table at (X, Y), metres.
                        The planner is not told about it: it has to find it in the depth image.

It starts with the arm parked at the robot's READY pose: hand down beside the
hip, below the table and short of its edge, and the plate nowhere in the wrist
camera's view. 'c', then 'g', then 'y'.

This is teleop/tibial_approach_runner.py's sequence for the other robot, with
the simulation standing in for the hardware at three points:

  the head camera   a depth image rendered from the plant's head camera, with
                    range noise that grows with distance as a stereo camera's
                    does (--depth-noise-mm at 1 m). It contains whatever is in
                    front of the robot, the robot's own arm included.
  the plate's pose  where the plate really is, seen from the head camera, off
                    by --head-noise-mm / --head-noise-deg. On the robot this is
                    fp_headcam_tibial_plate.py; here it is the truth plus the
                    error that runner is expected to have.
  the arm           the physics plant of the servo file, so the route is
                    FOLLOWED rather than assumed: the joints lag their command,
                    the hand can touch things, and the push guard is live.

THE PLANNER SEES ONLY THE CAPTURE. hv1v2/curobo_approach.py runs in its own
process (the curobo env) and is handed one file: the depth image, the camera's
intrinsics and pose, the joint angles, and the plate's pose in that camera. It
never reads the simulation, so every obstacle it avoids is one the head camera
saw. It hands back a list of joint angles.

The route is replayed as the G1 runner does it: the COMMAND flows along the
waypoints at --replay-speed and the arm follows with whatever lag it has. It
is over when the command reaches the end, and the pick servo is what removes
the last error -- which is why the goal is "the wrist camera sees the plate"
and not a pose.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT / "teleop"), str(ROOT), str(HERE)):       # this folder first: teleop/ has files of the same names
    while p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import tibial_base_plate_pick_place_VS as HVS                # this robot's servo file: Session, Plant, the tracker
import build_tibial_scene as scene

KT, VS = HVS.KT, HVS.VS
RUN_DIR = ROOT / "data" / "hv1v2_approach"
PLANNER = HERE / "curobo_approach.py"
CUROBO_PYTHON = Path.home() / "miniforge3" / "envs" / "curobo" / "bin" / "python"
RENDER = HERE / "renders" / "approach_plan.png"

# The arm's READY pose on this robot (the SDK's ready_pose.yaml): where it is when nothing is asked of it.
REST_Q = np.array([0.2, -0.12, 0.0, 0.9, 0.0, 0.0, 0.0])
REPLAY_SPEED = 0.40               # rad/s along the route (the robot's own cap is 2, its default 1)
START_TOL_RAD = np.radians(1.0)   # the arm must still be where the plan started from
SETTLE_S = 1.0                    # after the command arrives, before calling it done

KEY_HELP = HVS.KEY_HELP + """    c        CAPTURE + PLAN: one head-camera look, then cuRobo plans a route to a wrist-camera view
    g        GO: replay the planned route ('t' stops it; the arm holds where it is)
"""


PROP_HALF = 0.040                 # --prop: half the box's side


def plant_with_prop(x, y, height):
    """The plant with a box standing on the table: written beside the run's other files, never over the scene."""
    spec = mujoco.MjSpec.from_file(str(scene.OUT_PLANT))
    body = spec.worldbody.add_body(name="prop", pos=[x, y, scene.TABLE_TOP + height / 2.0])
    body.add_geom(name="prop", type=mujoco.mjtGeom.mjGEOM_BOX, size=[PROP_HALF, PROP_HALF, height / 2.0],
                  rgba=[0.15, 0.35, 0.85, 1.0], contype=1, conaffinity=1)
    spec.compile()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    path = RUN_DIR / "plant_with_prop.xml"
    path.write_text(spec.to_xml())
    return path


def jitter(T, mm, deg, rng):
    out = T @ VS.se3_exp(np.r_[np.zeros(3), rng.normal(0.0, np.radians(deg), 3)])
    out[:3, 3] += rng.normal(0.0, mm / 1000.0, 3)
    return out


class ApproachSession(HVS.Session):
    """The servo file's session with one more mode in front of it: APPROACH."""

    def __init__(self, args, log=True, quiet=False):
        super().__init__(args, log=log, quiet=quiet)
        self.rng = np.random.default_rng(args.seed + 1)
        self.renderer = None
        self.proc, self.proc_log, self.plan_t0 = None, None, 0.0
        self.plan, self.plan_vis, self.capture_info = None, None, None
        self.route, self.route_i, self.settle_at = None, 0, None
        self.replay = {}                       # what the replay measured, for the status line and the test
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        self.capture_path, self.plan_path = RUN_DIR / "capture.npz", RUN_DIR / "plan.json"
        self.debug_path, self.log_file = RUN_DIR / "plan_debug.npz", RUN_DIR / "plan.log"
        m = self.plant.model
        self.table_geom = m.geom("table").id
        self.prop_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "prop")       # -1 when there is none
        self.arm_geoms = [g for g in range(m.ngeom) if m.geom_conaffinity[g] and not m.geom_contype[g]]
        self.park()

    # --- the start: arm parked --------------------------------------------------------
    def set_command(self, q_arm):
        """Put the COMMAND at these arm angles (the IK model is the command)."""
        qpos = self.core.cfg.q.copy()
        qpos[self.core.arm_qadr] = q_arm
        self.core.cfg.update(qpos)
        self.core.anchor()

    def park(self):
        """Both models to the READY pose, then let the physics settle there."""
        d = self.plant.data
        d.qpos[self.plant.arm_qadr] = REST_Q
        d.qvel[:] = 0.0
        mujoco.mj_forward(self.plant.model, d)
        self.set_command(REST_Q)
        self.core.reset_posture()
        for _ in range(int(0.5 / self.core.dt)):
            self.plant.command(self.core.arm_q(), self.grip_cmd)
            self.plant.step()

    # --- the head camera ------------------------------------------------------------------
    def capture(self):
        """One look: depth, where the camera is, the joint angles, and where it saw the plate."""
        a, m, d = self.args, self.plant.model, self.plant.data
        if self.renderer is None:
            self.renderer = mujoco.Renderer(m, scene.CAM_H, scene.CAM_W)
        r = self.renderer
        r.enable_depth_rendering()
        r.update_scene(d, camera="head_cam")
        depth = r.render().astype(np.float32).copy()
        r.disable_depth_rendering()
        r.update_scene(d, camera="head_cam")
        rgb = r.render().copy()
        if a.depth_noise_mm > 0:               # a stereo camera's range error grows with the square of the range
            depth = depth + self.rng.normal(0.0, a.depth_noise_mm / 1000.0, depth.shape).astype(np.float32) * depth ** 2
        cid = m.camera("head_cam").id
        T_world_cam = HVS.pose(d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3) @ KT.R_MJ2CV)
        f = (scene.CAM_H / 2) / np.tan(np.radians(m.cam_fovy[cid]) / 2)
        K = np.array([[f, 0, scene.CAM_W / 2], [0, f, scene.CAM_H / 2], [0, 0, 1.0]])
        T_true = np.linalg.inv(T_world_cam) @ self.plant.body_pose("tibial_plate")
        T_cam_plate = jitter(T_true, a.head_noise_mm, a.head_noise_deg, self.rng)
        # the joint angles the CONTROLLER has: the IK model's, with the arm and jaws as measured
        im = self.core.model
        qpos = self.core.cfg.q.copy()
        qpos[self.core.arm_qadr] = self.plant.arm_q()
        qpos[self.core.finger_qadr] = self.plant.grip_q()
        one_dof = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        names = [im.joint(j).name for j in range(im.njnt) if int(im.jnt_type[j]) in one_dof]
        q = [float(qpos[im.jnt_qposadr[im.joint(n).id]]) for n in names]
        np.savez(self.capture_path, depth=depth, K=K, T_world_cam=T_world_cam, T_cam_plate=T_cam_plate,
                 q_names=np.array(names), q=np.array(q), rgb=rgb)
        u, v = f * T_true[0, 3] / T_true[2, 3] + scene.CAM_W / 2, f * T_true[1, 3] / T_true[2, 3] + scene.CAM_H / 2
        off = np.linalg.norm(T_cam_plate[:3, 3] - T_true[:3, 3]) * 1000.0
        self.capture_info = dict(valid=float(((depth > 0.05) & (depth < 1.6)).mean()), plate_px=(float(u), float(v)),
                                 plate_range_mm=float(np.linalg.norm(T_true[:3, 3]) * 1000), pose_error_mm=float(off),
                                 in_image=bool(0 <= u < scene.CAM_W and 0 <= v < scene.CAM_H and T_true[2, 3] > 0))
        return self.capture_info

    # --- planning, in the other environment ---------------------------------------------
    def start_plan(self):
        if self.proc is not None:
            self.say("[APPROACH] the planner is still running.")
            return
        if self.mode != "TELEOP":
            self.say("[APPROACH] stop what is running first ('t'), then 'c'.")
            return
        info = self.capture()
        self.say(f"[APPROACH] head camera: {info['valid']*100:.0f}% of the depth image inside 1.6 m; the plate is at "
                 f"({info['plate_px'][0]:.0f}, {info['plate_px'][1]:.0f}) px, {info['plate_range_mm']:.0f} mm away, and "
                 f"its pose is handed to the planner {info['pose_error_mm']:.1f} mm off"
                 + ("" if info["in_image"] else "  -- NOT IN THE IMAGE: the head cannot see the plate from here"))
        for path in (self.plan_path, self.debug_path):
            path.unlink(missing_ok=True)
        cmd = [str(CUROBO_PYTHON), "-u", "-B", "-W", "ignore", str(PLANNER), "--capture", str(self.capture_path),
               "--out", str(self.plan_path), "--debug-out", str(self.debug_path), "--tries", str(int(self.args.tries))]
        if self.args.any_view:
            cmd.append("--any-view")
        self.proc_log = open(self.log_file, "w")
        self.proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=self.proc_log, stderr=subprocess.STDOUT)
        self.plan, self.plan_vis, self.plan_t0 = None, None, time.perf_counter()
        self.say("[APPROACH] planning with cuRobo in its own process (the arm is held; about half a minute) ...")

    def planner_lines(self):
        if not self.log_file.exists():
            return []
        return [ln.rstrip() for ln in self.log_file.read_text(errors="replace").splitlines()
                if ln.startswith(("[plate]", "[world]", "[table]", "[curobo]", "[start]", "[view]", "[plan]"))]

    def poll_plan(self, block=False):
        """Pick up the planner's answer when its process ends. Returns True once it has."""
        if self.proc is None:
            return False
        if block:
            self.proc.wait()
        elif self.proc.poll() is None:
            return False
        code, took = self.proc.returncode, time.perf_counter() - self.plan_t0
        self.proc_log.close()
        self.proc = None
        if not self.quiet:
            print("\n" + "\n".join("    " + ln for ln in self.planner_lines()))
        if code != 0 or not self.plan_path.exists():
            tail = self.log_file.read_text(errors="replace").strip().splitlines()[-3:]
            self.say(f"[APPROACH] NO PLAN (planner exit {code}, {took:.0f} s). Nothing will be replayed. "
                     + (" | ".join(t.strip()[:120] for t in tail) if code not in (0, 2) else ""))
            return True
        self.plan = json.loads(self.plan_path.read_text())
        self.plan_vis = self.make_plan_vis()
        k = self.plan["key"]
        self.say(f"[APPROACH] plan ready in {took:.0f} s: camera {k['range_mm']:.0f} mm from the plate, azimuth "
                 f"{k['azimuth_deg']:+.0f}, elevation {k['elevation_deg']:+.0f}, roll {k['roll_deg']:+.0f} deg "
                 f"({self.plan['searched']}); {self.plan['route_steps']} steps, joint margin "
                 f"{np.degrees(self.plan['margin_rad']):.0f} deg"
                 + ("" if self.plan.get("servo_turn_deg") is None else
                    f", {self.plan['servo_turn_deg']:.0f} deg of turning left for the pick") + ".  'g' replays it.")
        return True

    def make_plan_vis(self):
        """What to draw: the route of the hand and of the camera, and what the planner collided against."""
        im, d = self.core.model, mujoco.MjData(self.core.model)
        d.qpos[:] = self.core.cfg.q
        tcp, cam = [], []
        for q in np.asarray(self.plan["trajectory"], float):
            d.qpos[self.core.arm_qadr] = q
            mujoco.mj_kinematics(im, d)
            tcp.append(d.site("right_tcp").xpos.copy())
            cam.append(d.body("right_hand_cam_optical").xpos.copy())
        vis = dict(tcp=np.array(tcp), cam=np.array(cam), plate=np.asarray(self.plan["T_world_plate"])[:3, 3],
                   occupied=np.empty((0, 3)), slabs=[], slab_wxyz=np.array([1.0, 0, 0, 0]))
        if self.debug_path.exists():
            z = np.load(self.debug_path, allow_pickle=True)
            occ = np.asarray(z["occupied_world"], float)
            occ = occ[np.linalg.norm(occ[:, :2] - vis["plate"][:2], axis=1) < 0.75]      # near the work, not the far table
            keep = np.random.default_rng(0).choice(len(occ), size=min(len(occ), 700), replace=False)
            vis["occupied"], vis["slabs"] = occ[keep], json.loads(str(z["table_parts"]))
            vis["slab_wxyz"] = np.asarray(z["table_wxyz"], float)
        return vis

    # --- replaying the route ---------------------------------------------------------------
    def go(self):
        if self.plan is None:
            self.say("[APPROACH] there is no plan yet: 'c' first.")
            return
        if self.mode != "TELEOP":
            self.say("[APPROACH] stop what is running first ('t').")
            return
        start = np.asarray(self.plan["q_start"], float)
        moved = float(np.abs(self.plant.arm_q() - start).max())
        if moved > START_TOL_RAD:
            self.say(f"[APPROACH] the arm is {np.degrees(moved):.1f} deg from where this plan starts. A route is only "
                     f"clear from its own start: 'c' to plan again from here.")
            return
        self.route = np.asarray(self.plan["trajectory"], float)
        self.route_i, self.settle_at = 0, None
        self.replay = dict(t0=self.plant.time, worst_lag=0.0, min_table=np.inf, min_prop=np.inf, contacts=0, cycles=0)
        self.set_command(self.plant.arm_q() if moved > 1e-6 else start)
        self.mode = "APPROACH"
        self.say(f">>> APPROACH: replaying {len(self.route)} waypoints at {self.args.replay_speed:.2f} rad/s <<<")

    def end_approach(self, text):
        self.mode, self.route, self.settle_at = "TELEOP", None, None
        self.core.anchor()
        self.core.reset_posture()
        self.say(text)

    def step_other(self, msg):
        """APPROACH: the command walks along the route; the arm follows through its servos."""
        core, now_s = self.core, self.plant.time
        if self.settle_at is None:
            q, budget = core.arm_q(), self.args.replay_speed * core.dt
            while budget > 1e-12 and self.route_i < len(self.route):
                delta = self.route[self.route_i] - q
                far = float(np.abs(delta).max())
                if far <= budget:
                    q, budget, self.route_i = self.route[self.route_i].copy(), budget - far, self.route_i + 1
                else:
                    q, budget = q + delta * (budget / far), 0.0
            self.set_command(q)
            if self.route_i >= len(self.route):
                self.settle_at = now_s + SETTLE_S
        # what really happened, for the record: lag, room over the table, anything touched
        r = self.replay
        lag = float(np.abs(self.arm_error()).max())
        r["worst_lag"], r["cycles"] = max(r["worst_lag"], lag), r["cycles"] + 1
        d, m = self.plant.data, self.plant.model
        if r["cycles"] % 5 == 0:
            fromto = np.zeros(6)
            r["min_table"] = min(r["min_table"], min(mujoco.mj_geomDistance(m, d, g, self.table_geom, 0.5, fromto)
                                                     for g in self.arm_geoms))
            if self.prop_geom >= 0:
                r["min_prop"] = min(r["min_prop"], min(mujoco.mj_geomDistance(m, d, g, self.prop_geom, 0.5, fromto)
                                                       for g in self.arm_geoms))
        arm = set(self.arm_geoms)
        r["contacts"] += sum(1 for i in range(d.ncon) if d.contact[i].geom1 in arm or d.contact[i].geom2 in arm)
        self.status(f"[APPROACH] waypoint {min(self.route_i + 1, len(self.route)):3d}/{len(self.route)} | arm lag "
                    f"{np.degrees(lag):4.1f} deg | hand over the table {r['min_table']*1000:5.0f} mm | "
                    f"{'plate in the wrist camera' if (self.last_msg or {}).get('valid') else 'plate not in the wrist camera yet'}   ")
        if self.settle_at is not None and now_s >= self.settle_at:
            seen = bool((self.last_msg or {}).get("valid"))
            self.replay["seconds"], self.replay["final_lag"] = now_s - r["t0"], lag
            self.end_approach(
                f"[APPROACH] DONE in {now_s - r['t0']:.1f} s: the arm is {np.degrees(lag):.2f} deg from the end of the "
                f"route (worst lag on the way {np.degrees(r['worst_lag']):.2f} deg). "
                + ("The wrist camera SEES the plate -- 'y' picks it." if seen else
                   "The wrist camera does NOT see the plate: teleop it into view, or 'c' and 'g' again."))

    def on_push_stop(self, text):
        if self.mode == "APPROACH":
            self.end_approach(text + "\n      The approach is stopped; the arm is holding where it is.")
        else:
            self.say(text)

    # --- keys -------------------------------------------------------------------------
    def handle_key(self, c):
        if c == "c":
            self.start_plan()
        elif c == "g":
            self.go()
        elif self.mode == "APPROACH":
            if c == "t":
                self.end_approach(">>> APPROACH STOPPED BY OPERATOR: the arm holds where it is <<<")
            elif c in ("y", "f"):
                self.say("[APPROACH] the approach is still running -- 't' first.")
            elif c in ("[", "]", "p"):
                super().handle_key(c)
        else:
            super().handle_key(c)

    def step(self, taps=(), held=(), commands=()):
        self.poll_plan()
        super().step(taps, held, commands)

    def close(self):
        if self.proc is not None:
            self.proc.terminate()
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


# ==============================================================================
# DRAWING THE PLAN
# ==============================================================================
def draw_plan(scn, vis):
    """The planner's world and its route, as extra geoms in a scene (the viewer's, or a renderer's)."""
    def add(kind, size, pos, rgba, mat=None):
        if scn.ngeom >= scn.maxgeom:
            return None
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, kind, np.asarray(size, float), np.asarray(pos, float),
                            np.eye(3).flatten() if mat is None else np.asarray(mat, float).flatten(),
                            np.asarray(rgba, np.float32))
        scn.ngeom += 1
        return g

    def line(a, b, rgba, width=0.004):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                            np.asarray(rgba, np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(a, float), np.asarray(b, float))
        scn.ngeom += 1

    for a, b in zip(vis["cam"][:-1], vis["cam"][1:]):                    # the camera's path: yellow
        line(a, b, [1.0, 0.85, 0.1, 1.0])
    for a, b in zip(vis["tcp"][:-1], vis["tcp"][1:]):                    # the hand's path: cyan
        line(a, b, [0.1, 0.9, 0.9, 1.0])
    line(vis["cam"][-1], vis["plate"], [1.0, 0.85, 0.1, 0.5], 0.002)     # the final line of sight
    add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0], vis["cam"][-1], [1.0, 0.85, 0.1, 1.0])
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(vis["slab_wxyz"], float))
    for s in vis["slabs"]:                                               # the table continued: orange glass
        add(mujoco.mjtGeom.mjGEOM_BOX, np.asarray(s["dims"], float) / 2, s["centre"], [0.95, 0.6, 0.15, 0.18], R)
    for p in vis["occupied"]:                                            # what the depth image mapped: red specks
        add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.006, 0, 0], p, [0.9, 0.15, 0.15, 0.9])


def render_plan(session, path=RENDER):
    """A picture of the plan against the scene, and of what the head camera was given."""
    import cv2
    m, d = session.plant.model, session.plant.data
    vis, tiles = session.plan_vis, []
    cap = np.load(session.capture_path, allow_pickle=True)
    depth = cap["depth"]
    dvis = cv2.applyColorMap(np.clip(depth / 1.6 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    dvis[(depth > 1.6) | (depth < 0.05)] = 0
    for label, img in (("head camera: colour", cap["rgb"][..., ::-1]), ("head camera: depth, to 1.6 m", dvis)):
        img = np.ascontiguousarray(cv2.resize(img, (640, 362)))
        img = cv2.copyMakeBorder(img, 59, 59, 0, 0, cv2.BORDER_CONSTANT)
        tiles.append((label, img))
    views = [("the plan: camera path yellow, hand path cyan, mapped surfaces red", (vis["plate"] + [-0.10, 0.0, 0.05], 1.25, 125, -22)),
             ("from the robot's right", (vis["plate"] + [-0.15, 0.0, 0.0], 1.15, 90, -8))]
    with mujoco.Renderer(m, 480, 640) as r:
        for label, (lookat, dist, az, el) in views:
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = lookat, dist, az, el
            r.update_scene(d, camera=cam)
            draw_plan(r.scene, vis)
            tiles.append((label, np.ascontiguousarray(r.render()[..., ::-1])))
    out = []
    for label, img in tiles:
        cv2.rectangle(img, (0, 0), (640, 26), (0, 0, 0), -1)
        cv2.putText(img, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        out.append(img)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack([np.hstack(out[:2]), np.hstack(out[2:])]))
    return path


# ==============================================================================
# RUNNING IT
# ==============================================================================
def run_interactive(session, args):
    if not sys.stdin.isatty():
        sys.exit("this needs an interactive terminal for its keys; use --selftest for a headless run")
    import mujoco.viewer
    from sshkeyboard import stop_listening
    core, plant = session.core, session.plant
    keys = KT.TerminalKeys(core.hold_delay, args.release_delay)
    views = [KT.CameraView(plant.model, n) for n, on in (("head_cam", args.head_view), ("hand_cam", args.hand_view)) if on]
    print(KEY_HELP)
    print(f"HV1V2 in MuJoCo with physics | telemetry -> {session.log_path}\n"
          f"The arm is parked and the plate is NOT in the wrist camera.  'c' looks and plans, 'g' goes, 'y' picks.\n")
    keys.start()
    viewer = mujoco.viewer.launch_passive(plant.model, plant.data, show_left_ui=False, show_right_ui=False)
    viewer.cam.lookat[:] = scene.fixture_pose()[:3, 3] + [-0.15, 0.0, 0.0]
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.7, 125, -20
    drawn = None
    try:
        with viewer:
            wall0, sim0, cycle = time.perf_counter(), plant.time, 0
            draw_every = max(1, int(round(args.rate / 60.0)))
            while viewer.is_running() and not keys.finished:
                taps, held, commands = keys.poll()
                with viewer.lock():
                    session.step(taps, held, commands)
                    if session.plan_vis is not drawn:                 # a new plan, or none: redraw the overlay
                        drawn = session.plan_vis
                        viewer.user_scn.ngeom = 0
                        if drawn is not None:
                            draw_plan(viewer.user_scn, drawn)
                cycle += 1
                if cycle % draw_every == 0:
                    viewer.sync()
                    for view in views:
                        view.show(plant.data)
                lag = (plant.time - sim0) - (time.perf_counter() - wall0)
                if lag > 0:
                    time.sleep(lag)
                elif lag < -0.5:
                    wall0, sim0 = time.perf_counter(), plant.time
    finally:
        stop_listening()
        session.close()
        for view in views:
            view.close()
        if views:
            views[0].cv2.destroyAllWindows()
    print(f"\ntelemetry: {session.log_path}")


def run_selftest(session):
    """Park, look, plan, go, then the pick, the lift and the place -- each judged on the plant."""
    plant, core, tracker = session.plant, session.core, session.tracker
    T_fix = plant.body_pose("fixture")
    results, wall0 = [], time.perf_counter()

    def check(ok, text):
        results.append(bool(ok))
        print(f"  {'PASS' if ok else 'FAIL'}  {text}")

    def plate_in_fixture():
        rel = np.linalg.inv(T_fix) @ plant.body_pose("tibial_plate")
        return rel[2, 3] * 1000.0, float(np.hypot(rel[0, 3], rel[1, 3])) * 1000.0, float(
            np.degrees(np.arccos(np.clip(rel[2, 2], -1.0, 1.0))))

    def run_until(done, limit_s, **keys):
        t0 = plant.time
        while not done() and plant.time - t0 < limit_s:
            session.step(**keys)
        return plant.time - t0

    print("HV1V2 automatic approach, then pick and place; physics on")
    run_until(lambda: False, 0.5)
    z0 = plate_in_fixture()[0]
    tcp = plant.tcp_pose()[:3, 3]
    why = (session.last_msg or {}).get("reason", "")
    check(not (session.last_msg or {}).get("valid") and float(np.abs(plant.arm_q() - REST_Q).max()) < np.radians(0.5),
          f"start: arm parked at READY, hand at {np.round(tcp, 2)} m ({(scene.TABLE_TOP - tcp[2])*1000:.0f} mm below "
          f"the table top), and the wrist camera does not see the plate ({why})")

    # --- look and plan
    session.handle_key("c")
    info = session.capture_info
    check(info["in_image"], f"head camera: the plate is in its image at ({info['plate_px'][0]:.0f}, "
          f"{info['plate_px'][1]:.0f}) px, {info['plate_range_mm']:.0f} mm away; {info['valid']*100:.0f}% of the depth "
          f"image is inside 1.6 m; the plate's pose goes to the planner {info['pose_error_mm']:.1f} mm off")
    session.poll_plan(block=True)
    for ln in session.planner_lines():
        print("        " + ln)
    check(session.plan is not None, "cuRobo planned a route from that one capture" if session.plan is not None else
          f"cuRobo did NOT plan: {session.events[-1][1]}")
    if session.plan is None:
        print("\nSELFTEST FAILED")
        return False
    p = session.plan
    print(f"        the route: {p['route_steps']} steps to a camera pose {p['key']['range_mm']:.0f} mm from the plate; "
          f"{p['poses_reachable']} of {p['poses_solved']} candidate poses were reachable; planned in {p['seconds_total']:.0f} s")
    print(f"        picture: {render_plan(session).relative_to(ROOT)}")

    # --- go
    session.handle_key("g")
    run_until(lambda: session.mode == "TELEOP", 120.0)
    outcome, r = session.events[-1][1], session.replay
    prop = "" if session.prop_geom < 0 else f", to the box {r['min_prop']*1000:.0f} mm"
    check(outcome.startswith("[APPROACH] DONE") and r["contacts"] == 0,
          outcome.replace("\n", " ") + f" | closest the forearm or hand came to the table: {r['min_table']*1000:.0f} mm"
          f"{prop}; contacts on the way: {r['contacts']}")
    run_until(lambda: False, 0.4)
    msg = session.last_msg or {}
    cam = plant.cam_pose()
    seen = np.linalg.inv(cam) @ plant.body_pose("tibial_plate")
    check(msg.get("valid") and msg.get("fixture", {}).get("valid"),
          f"the wrist camera now sees the plate, {seen[2, 3]*1000:.0f} mm in front of it"
          + ("" if msg.get("valid") else f" -- NO: {msg.get('reason')}"))

    # --- and the rest of the job, unchanged
    session.step(commands=["y"])
    t = run_until(lambda: session.mode == "TELEOP", 120.0)
    check(session.events[-1][1].startswith("[SUCCESS]"), f"pick from where the approach left the hand ({t:.1f} s): "
          f"{session.events[-1][1]}")
    run_until(lambda: False, 2.5, held=["q"])
    run_until(lambda: False, 0.6)
    check(plate_in_fixture()[0] > 45.0, f"lift: the plate came out with the hand, {plate_in_fixture()[0]:.0f} mm above its seat")
    session.step(commands=["f"])
    t = run_until(lambda: session.mode == "TELEOP", 180.0)
    check(session.events[-1][1].startswith("[PLACE] DONE"), f"place ({t:.1f} s): {session.events[-1][1]}")
    run_until(lambda: False, 1.0)
    z, lat, tilt = plate_in_fixture()
    check(abs(z - z0) < 0.6 and lat < 0.8 and tilt < 1.5,
          f"the plate is back in its seat: {z:+.2f} mm from CAD (it started at {z0:+.2f}), {lat:.2f} mm sideways, "
          f"{tilt:.2f} deg tilted; {core.ik_failures} IK solves without a solution")
    print(f"  simulated {plant.time:.1f} s; {time.perf_counter() - wall0:.0f} s of wall clock including the planner")
    print("\nSELFTEST " + ("PASSED" if all(results) else "FAILED"))
    session.close()
    return all(results)


def main():
    ap = HVS.build_parser(description=__doc__, epilog=KEY_HELP)
    ap.add_argument("--replay-speed", type=float, default=REPLAY_SPEED, help="rad/s the command moves along the route")
    ap.add_argument("--tries", type=int, default=40, help="reachable camera poses the planner may try a route to")
    ap.add_argument("--any-view", action="store_true",
                    help="any pose that sees the plate at any roll, not just near the taught line of sight")
    ap.add_argument("--head-noise-mm", type=float, default=5.0, help="error on the plate's pose from the head camera")
    ap.add_argument("--head-noise-deg", type=float, default=1.5)
    ap.add_argument("--depth-noise-mm", type=float, default=2.0, help="head-camera range noise at 1 m (grows as range^2)")
    ap.add_argument("--prop", type=float, nargs=3, metavar=("X", "Y", "HEIGHT"), default=None,
                    help="stand an 80 x 80 mm box of this height on the table at (X, Y), metres; the planner is not told")
    args = ap.parse_args()
    for path in (scene.OUT_IK, scene.OUT_PLANT):
        if not path.exists():
            sys.exit(f"{path} is missing; run hv1v2/build_tibial_scene.py")
    if not CUROBO_PYTHON.exists():
        sys.exit(f"{CUROBO_PYTHON} is missing: the planner needs the curobo environment")
    args.plant_xml = plant_with_prop(*args.prop) if args.prop else None
    session = ApproachSession(args, log=not (args.selftest or args.no_log), quiet=args.selftest)
    if args.selftest:
        sys.exit(0 if run_selftest(session) else 1)
    run_interactive(session, args)


if __name__ == "__main__":
    main()
