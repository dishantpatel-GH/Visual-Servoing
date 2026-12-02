#!/usr/bin/env python3
"""
tibial_approach_runner.py -- drive the G1's right arm to a pose where the WRIST
camera can see the tibial plate, and stop there. No visual servoing.

One operator-paced sequence, each step gated on a keypress:

    1  connect, read rt/lowstate, pick a START pose clear of self-collision
    2  [key] move the arm there, slowly, with gravity feed-forward
    3  snapshot the head camera's depth; build the obstacle scene
    4  wait for YOU to run the plate pose finder in another terminal
    5  plan with cuRobo, in a subprocess, against that scene
    6  open viser so you can inspect the route
    7  [key] replay it on the real robot, slowly, abortable at any moment

    ~/miniforge3/envs/tv/bin/python teleop/tibial_approach_runner.py

    # in a second terminal, when step 4 asks for it:
    python third_party/FoundationPose/fp_headcam_tibial_plate.py

Why a START pose at all
-----------------------
Measured on this robot, the rest pose puts the right hand 40.3 mm from the
right hip (closest collision-sphere pair) and cuRobo will not plan out of it --
verified: 0 deg of shoulder roll gives no plan, 6 deg plans, 12 deg plans. So
the arm is first rolled outward by the smallest amount that puts the closest
pair past --start-clearance, and the plan starts from there.

Speeds
------
--move-speed and --replay-speed are joint-space rad/s and both default to
0.06 rad/s, about 3.4 deg/s. That is deliberately slower than anything useful,
so there is time to read what is happening and hit the abort key. The 250 Hz
publisher in g1_real additionally clamps at MAX_JOINT_SPEED.

ANY KEY ABORTS while the arm is moving. Abort freezes the command where it is
(it does not snap anywhere) and then ramps arm_sdk authority down.

Feed-forward torque
-------------------
Every command carries the gravity torque from teleop/payload_model.ArmGravity,
computed the same way teleop/tibial_base_plate_pick_place_VS.py computes it:
evaluated at the MEASURED joint angles rather than the commanded ones, scaled
by --ff-scale, ramped in over --ff-ramp seconds, clamped to +/-ff-max, and
slewed at FF_SLEW_NM_PER_S so a change in the model can never step the motors.
The plate is NOT in the model here: this runner never grips anything.
"""

import argparse
import json
import os
import select
import subprocess
import sys
import termios
import threading
import time
import tty

# BEFORE anything can import glfw. The visual servo opens a MuJoCo viewer in
# this process, and on Wayland that viewer segfaults on exit -- which here
# would kill the publisher thread and drop the arm, not merely crash a window.
os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DEF_JOINTS = os.path.join(ROOT, "data", "real_scene", "joint_state.json")
DEF_CAPTURE = os.path.join(ROOT, "data", "real_scene", "approach_scene")
DEF_PLATE = os.path.join(ROOT, "data", "poses", "tibial_plate_head.json")
DEF_PLAN = os.path.join(ROOT, "data", "real_scene", "approach_plan_live.json")

FF_SLEW_NM_PER_S = 2.0          # same as the VS runner, and for the same reason

#: Most one servo cycle may move any joint, rad. The IK's own 1.5 rad/s limit
#: is 0.0075 rad per 200 Hz cycle, so this sits far above normal operation and
#: exists only to stop a wild pose estimate becoming a lurch.
MAX_SERVO_STEP_RAD = 0.02
ARM = "right"

#: The live Body, so ctrl-c and any unhandled exception can still fade the
#: gains instead of killing the publisher thread and dropping the arm.
_BODY = None


# ---------------------------------------------------------------------------
# keyboard
# ---------------------------------------------------------------------------

class Keys:
    """
    Raw-mode stdin so a single keypress is seen without Enter.

    Without a terminal there is no abort key, and an un-abortable arm motion
    is not something to start by accident. So a non-tty stdin is refused
    outright unless `auto` is set, which only --dry-run does.
    """

    def __init__(self, auto=False):
        self.auto = auto
        self.tty = sys.stdin.isatty()
        if not self.tty and not auto:
            raise SystemExit(
                "stdin is not a terminal, so there would be no way to abort "
                "a moving arm. Run this from a real terminal, or pass "
                "--dry-run to rehearse without publishing.")

    def __enter__(self):
        if self.tty:
            self.fd = sys.stdin.fileno()
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        return self

    def __exit__(self, *exc):
        if self.tty:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def get(self):
        """The next key if one is waiting, else None. Never blocks."""
        if not self.tty:
            return None
        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1)
        return None

    def wait_for(self, accept, prompt):
        """Block until one of `accept` is pressed. Returns the key."""
        if prompt:
            print(prompt, flush=True)
        if not self.tty:
            print("    (no terminal: auto-accepting %r)" % accept[0])
            return accept[0]
        while True:
            k = self.get()
            if k is not None:
                if k in accept:
                    return k
                if k in ("\x03", "\x1b", "q"):
                    return k
            time.sleep(0.02)


def slew(applied, want, rate, dt):
    step = rate * dt
    return applied + np.clip(np.asarray(want) - applied, -step, step)


# ---------------------------------------------------------------------------
# the arm
# ---------------------------------------------------------------------------

# Per-motor gains, copied from teleop/tibial_base_plate_pick_place_VS.py so
# this runner drives the arm with exactly the stiffness that runner does.
MOTOR_KP = [150, 150, 150, 200, 40, 40, 150, 150, 150, 200, 40, 40, 250, 250,
            250, 100, 100, 40, 40, 20, 20, 20, 100, 100, 40, 40, 20, 20, 20]
MOTOR_KD = [2, 2, 2, 4, 2, 2, 2, 2, 2, 4, 2, 2, 5, 5, 5,
            5, 5, 2, 2, 2, 2, 2, 5, 5, 2, 2, 2, 2, 2]


def release_mode():
    """
    Hand low-level control back from the motion service.

    Copied from teleop/tibial_base_plate_pick_place_VS.py rather than imported
    from it: that module pulls in mink, cv2, zmq and the whole VS stack at
    import time, and this runner must not depend on -- or disturb -- the file
    the pick/place VS lives in.
    """
    try:
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
            MotionSwitcherClient)
        msc = MotionSwitcherClient()
        msc.SetTimeout(5.0)
        msc.Init()
        status, result = msc.CheckMode()
        tries = 0
        while result and result.get("name"):
            msc.ReleaseMode()
            status, result = msc.CheckMode()
            time.sleep(1.0)
            tries += 1
            if tries > 5:
                break
        print("    low-level control enabled (motion service released)")
    except Exception as exc:
        print("    motion switcher unreachable (%s); assuming already "
              "low-level" % exc)


class Body:
    """
    rt/lowstate reader and rt/lowcmd (or rt/arm_sdk) writer, publishing
    CONTINUOUSLY from a background thread.

    The continuous part is not an optimisation, it is the difference between
    working and not. In debug mode the motors hold position only while
    commands keep arriving; the moment publishing stops they go limp. A first
    version published only from inside the move loop, so the arm reached the
    start pose, the loop returned, and the arm promptly fell while the script
    sat waiting for the plate pose. The thread here starts before the first
    motion and keeps the last commanded pose alive through the camera
    snapshot, the pose finder, planning and the viser inspection -- every one
    of which takes tens of seconds.

    The topic follows the VS runner: an empty motion-service name means debug,
    which means rt/lowcmd and releasing the motion service first. All 29
    motors are written every cycle; only the right arm's seven are ever
    driven, the rest hold the values they were read at.
    """

    def __init__(self, mode="debug", rate=200.0):
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC
        from teleop.g1_real import ARM_MOTORS

        self.mode = mode
        self.rate = float(rate)
        self.idx = np.array(ARM_MOTORS[ARM])
        self.crc = CRC()
        self.pub = ChannelPublisher(
            "rt/lowcmd" if mode == "debug" else "rt/arm_sdk", LowCmd_)
        self.pub.Init()
        self._st = None
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self._cb, 10)
        self.cmd = unitree_hg_msg_dds__LowCmd_()
        self.cmd.mode_pr = 0
        for i in range(29):
            self.cmd.motor_cmd[i].mode = 1
            self.cmd.motor_cmd[i].kp = float(MOTOR_KP[i])
            self.cmd.motor_cmd[i].kd = float(MOTOR_KD[i])
            self.cmd.motor_cmd[i].dq = 0.0
            self.cmd.motor_cmd[i].tau = 0.0

        self._lock = threading.Lock()
        self._thread = None
        self._running = False
        self._gain = 1.0
        self._ff = None
        self.n_clamped = 0
        self.q_cmd = None
        self._target = None
        self._speed = 0.0

    def _cb(self, m):
        self._st = m

    def read(self, timeout=5.0):
        t0 = time.time()
        while self._st is None and time.time() - t0 < timeout:
            time.sleep(0.02)
        if self._st is None:
            return None, None
        q = np.array([self._st.motor_state[i].q for i in range(29)], float)
        return q, int(self._st.mode_machine)

    # -- the publish loop ----------------------------------------------------

    def start(self, ff):
        """Begin publishing, holding the pose the arm is in right now."""
        q, _ = self.read()
        if q is None:
            raise RuntimeError("no rt/lowstate")
        self.q_cmd = q.copy()
        self._target = q.copy()
        self._speed = 0.0
        self._ff = ff
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        time.sleep(0.1)

    def _loop(self):
        dt = 1.0 / self.rate
        last = time.time()
        while self._running:
            tick = time.time()
            step_dt = max(tick - last, 1e-4)
            last = tick
            q_meas, _ = self.read(timeout=0.0)
            with self._lock:
                if self._speed > 0.0 and self._target is not None:
                    d = np.clip(self._target[self.idx] - self.q_cmd[self.idx],
                                -self._speed * step_dt, self._speed * step_dt)
                    self.q_cmd[self.idx] += d
                q_send = self.q_cmd.copy()
                gain = self._gain
            # The gravity feed-forward runs on EVERY cycle of the whole
            # session -- the cuRobo move, the wait, the servo, the hold. It is
            # never bypassed and never restarted, so there is no ramp and no
            # sag when the servo takes over setting the targets.
            tau = (self._ff.tau29(q_meas, step_dt)
                   if (self._ff is not None and q_meas is not None) else None)
            self._write(q_send, tau, gain)
            time.sleep(max(0.0, dt - (time.time() - tick)))

    def _write(self, q29, tau29, gain):
        for i in range(29):
            self.cmd.motor_cmd[i].q = float(q29[i])
            self.cmd.motor_cmd[i].dq = 0.0
            self.cmd.motor_cmd[i].kp = float(MOTOR_KP[i]) * gain
            self.cmd.motor_cmd[i].kd = float(MOTOR_KD[i]) * gain
            self.cmd.motor_cmd[i].tau = ((float(tau29[i]) * gain)
                                         if tau29 is not None else 0.0)
        if self.mode == "motion":
            self.cmd.motor_cmd[29].q = 1.0
        self.cmd.crc = self.crc.Crc(self.cmd)
        self.pub.Write(self.cmd)

    # -- what the caller drives ---------------------------------------------

    def goto(self, q29, speed):
        from teleop.g1_real import MAX_JOINT_SPEED
        with self._lock:
            self._target = np.asarray(q29, float).copy()
            # Hard ceiling regardless of what was asked for on the command
            # line, matching the limit g1_real applies to its own commands.
            self._speed = float(min(speed, MAX_JOINT_SPEED))

    def write_arm(self, q7):
        """
        Set the seven arm joints directly -- what the servo calls each cycle.

        No slew: the servo's IK already limits joint velocity, and slewing on
        top of it would lag the loop it is closing. Everything else about the
        published command is unchanged, INCLUDING the gravity feed-forward,
        which keeps running. Zeroing the torque across a handover is what made
        the arm sag last time.
        """
        q7 = np.asarray(q7, float)
        with self._lock:
            jump = np.abs(q7 - self.q_cmd[self.idx])
            if jump.max() > MAX_SERVO_STEP_RAD:
                # A ceiling on ONE cycle, not on the servo. The IK already
                # limits joint velocity to 1.5 rad/s, which at 200 Hz is
                # 0.0075 rad a cycle -- well under this. So this never bites
                # in normal servoing, and only catches a step that could not
                # have come from a sane pose estimate. Clamped rather than
                # refused: a clamp keeps the arm moving smoothly while the
                # vision loop corrects itself, where stopping dead mid-reach
                # would be its own hazard.
                q7 = self.q_cmd[self.idx] + np.clip(
                    q7 - self.q_cmd[self.idx],
                    -MAX_SERVO_STEP_RAD, MAX_SERVO_STEP_RAD)
                self.n_clamped += 1
            self.q_cmd[self.idx] = q7
            self._speed = 0.0
            self._target = self.q_cmd.copy()

    def hold_here(self):
        """Freeze at the current command. Publishing and the ff continue."""
        with self._lock:
            self._speed = 0.0
            self._target = self.q_cmd.copy()

    def freeze(self):
        """Stop advancing: hold wherever the command has got to."""
        with self._lock:
            self._speed = 0.0
            self._target = self.q_cmd.copy()

    def commanded(self):
        with self._lock:
            return self.q_cmd.copy()

    def relax(self, seconds=3.0):
        """
        Fade the gains to zero so the arm sags instead of dropping.

        In debug mode nothing else holds the arm up: stop publishing and it
        falls from wherever it is. Ramping kp and kd (and the feed-forward
        with them) down over a few seconds turns that into a slow sag the
        operator can catch.
        """
        if self.mode == "motion":
            for w in np.linspace(1.0, 0.0, num=101):
                self.cmd.motor_cmd[29].q = float(w)
                self.cmd.crc = self.crc.Crc(self.cmd)
                self.pub.Write(self.cmd)
                time.sleep(seconds / 101.0)
        else:
            steps = max(int(seconds * self.rate), 1)
            for k in range(steps + 1):
                with self._lock:
                    self._gain = 1.0 - k / steps
                time.sleep(1.0 / self.rate)
        self.stop()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
class FeedForward:
    """
    Gravity torque for the seven right-arm joints, built like the VS runner's.

    Evaluated at the MEASURED joint angles, not the commanded ones -- the arm
    being several degrees behind its command is the whole reason this exists,
    so evaluating at the command computes the torque for a pose the arm is not
    in. Ramped in over `ramp` seconds, clamped, and slewed at FF_SLEW_NM_PER_S
    so a step in the model can never become a step at the motors.
    """

    def __init__(self, gravity, scale, clamp, ramp, arm_motors):
        self.g = gravity
        self.scale, self.clamp, self.ramp = scale, clamp, ramp
        self.idx = np.asarray(arm_motors)
        self.applied = np.zeros(7)
        self.t0 = None

    def tau29(self, q29, dt):
        if self.g is None:
            return None
        if self.t0 is None:
            self.t0 = time.perf_counter()
        r = min(1.0, (time.perf_counter() - self.t0) / max(self.ramp, 1e-6))
        want = np.clip(self.g.tau(q29) * self.scale * r, -self.clamp,
                       self.clamp)
        self.applied = slew(self.applied, want, FF_SLEW_NM_PER_S, dt)
        out = np.zeros(29)
        out[self.idx] = self.applied
        return out
# ---------------------------------------------------------------------------
# the start pose
# ---------------------------------------------------------------------------

def pick_start_pose(q29, want_clear, max_deg=30.0, step_deg=2.0):
    """
    Roll the right shoulder outward by the least that clears self-collision.

    Scored with the RAW config sphere radii, which is what cuRobo's
    self-collision actually sees: collision_sphere_buffer is +25 mm and
    self_collision_buffer is -25 mm on every link, so they cancel. Using the
    inflated radii instead reports 13 colliding pairs on a pose that is fine.
    """
    import mujoco
    from teleop import approach_scene as AS
    from teleop.g1_real import BODY_JOINTS
    from scripts.check_self_collision import (load_cfg, link_spheres,
                                              overlaps, world_spheres)

    kin = load_cfg()
    ignore = kin.get("self_collision_ignore") or {}
    sph = link_spheres(kin, use_world_buffer=False)
    model = mujoco.MjModel.from_xml_path(str(AS.BASE_XML))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)

    qd0 = {n: float(v) for n, v in zip(BODY_JOINTS, q29)}
    roll = "right_shoulder_roll_joint"
    lo, hi = model.jnt_range[model.joint(roll).id]

    def closest(qd):
        for n, v in qd.items():
            try:
                data.qpos[model.jnt_qposadr[model.joint(n).id]] = float(v)
            except (KeyError, ValueError):
                pass
        mujoco.mj_forward(model, data)
        top, _ = overlaps(world_spheres(model, data, mujoco, sph), ignore,
                          worst=1)
        return top[0]

    rows = []
    for deg in np.arange(0.0, max_deg + 1e-9, step_deg):
        qd = dict(qd0)
        v = qd0[roll] - np.radians(deg)
        if not (lo <= v <= hi):
            break
        qd[roll] = v
        m, a, b = closest(qd)
        rows.append((deg, m, a, b))
        if m >= want_clear:
            q_start = np.asarray(q29, float).copy()
            q_start[list(BODY_JOINTS).index(roll)] = v
            return q_start, deg, rows
    return None, None, rows


# ---------------------------------------------------------------------------
# steps
# ---------------------------------------------------------------------------

def drive(body, keys, waypoints, speed, settle_deg=2.0, max_lag_deg=10.0,
          final_settle_s=4.0, label="moving"):
    """
    Stream the command along `waypoints` at `speed` rad/s. The arm trails it.

    A waypoint is left behind as soon as the COMMAND reaches it, not when the
    arm does. That distinction is the whole of this function:

        the arm never reaches a waypoint exactly. Under PD control with a
        gravity model that covers about half the real droop, the steady-state
        error is most of a degree and it does not decay. Waiting for the arm
        to close that gap waits forever -- measured: replay stalled at
        waypoint 6 of 42 with the command exactly on target and the arm
        0.90 deg behind, for the full 40 s timeout, every time.

    So the command flows along the path at a fixed rate and the arm follows
    with whatever lag it has. The lag is shown continuously, and if it ever
    exceeds `max_lag_deg` the motion stops -- an arm that is falling badly
    behind is an arm that has hit something, or a joint that is not
    responding, and neither should be driven further.

    After the last waypoint the command holds while the arm catches up, for
    up to `final_settle_s`. Not reaching `settle_deg` there is reported, not
    treated as failure: the residual is the arm's droop, and the visual servo
    that runs afterwards is what removes it.

    Any key aborts, freezing the command and continuing to hold the arm.
    """
    idx = body.idx
    n = len(waypoints)
    worst_lag = 0.0
    for w, q_goal in enumerate(waypoints):
        target = np.asarray(q_goal, float)
        q_cmd0 = body.commanded()
        travel = float(np.abs(target[idx] - q_cmd0[idx]).max())
        budget = travel / max(speed, 1e-6) + 5.0      # expected time + slack
        body.goto(target, speed)
        t0 = time.time()
        while True:
            q_meas, _ = body.read()
            q_cmd = body.commanded()
            now = time.time()
            err_cmd = float(np.abs(q_cmd[idx] - target[idx]).max())
            lag = float(np.abs(q_meas[idx] - q_cmd[idx]).max())
            worst_lag = max(worst_lag, lag)
            print("\r    %s %3d/%d   cmd->goal %5.2f deg   arm lag %5.2f deg"
                  "   t %5.1f s   (any key = ABORT)"
                  % (label, w + 1, n, np.degrees(err_cmd), np.degrees(lag),
                     now - t0), end="", flush=True)

            if keys.get() is not None:
                body.freeze()
                print("\n    ABORT -- command frozen, arm still held here")
                return False
            if np.degrees(lag) > max_lag_deg:
                body.freeze()
                print("\n    STOPPED: the arm is %.1f deg behind the command "
                      "(limit %.1f)." % (np.degrees(lag), max_lag_deg))
                print("    Something is resisting it. The command is frozen "
                      "and the arm is still held.")
                return False
            if err_cmd < 1e-4:
                break                       # command arrived; next waypoint
            if now - t0 > budget:
                body.freeze()
                print("\n    waypoint %d/%d: the command did not advance "
                      "(%.1f s, budget %.1f s)" % (w + 1, n, now - t0, budget))
                return False
            time.sleep(0.02)

    # the command is there; give the arm a moment to close what it can
    print("\n    command at the goal; letting the arm settle "
          "(up to %.0f s) ..." % final_settle_s)
    t0 = time.time()
    target = np.asarray(waypoints[-1], float)
    while time.time() - t0 < final_settle_s:
        q_meas, _ = body.read()
        err_arm = float(np.abs(q_meas[idx] - target[idx]).max())
        print("\r      arm->goal %5.2f deg" % np.degrees(err_arm),
              end="", flush=True)
        if np.degrees(err_arm) < settle_deg:
            break
        time.sleep(0.05)
    q_meas, _ = body.read()
    err_arm = float(np.degrees(np.abs(q_meas[idx] - target[idx]).max()))
    body.freeze()
    print("\n    %s complete: arm %.2f deg from the goal "
          "(worst lag en route %.2f deg). The arm is being held here."
          % (label, err_arm, np.degrees(worst_lag)))
    if err_arm > settle_deg:
        print("    that residual is droop, not a failure -- the gravity model "
              "covers about half the real sag.")
    return True
#: Exactly how the untouched visual servo should be started. --debug because
#: this robot reports an 'ai' motion service while actually needing rt/lowcmd,
#: which is the same reason this runner needs it.
VS_FILE = "tibial_base_plate_pick_place_VS.py"
VS_CMD = "python teleop/%s --debug --gravity-comp" % VS_FILE


def _import_vs():
    """
    The servo module, imported for its logic only.

    It does `import config_vs`, which resolves only because running it as a
    script puts teleop/ on sys.path. Importing it as a module does not, so
    teleop/ goes on sys.path first. Nothing in the file is modified.
    """
    import importlib
    tdir = os.path.join(ROOT, "teleop")
    if tdir not in sys.path:
        sys.path.insert(0, tdir)
    return importlib.import_module("teleop.tibial_base_plate_pick_place_VS")


def run_pick_servo(body, keys, addr="tcp://127.0.0.1:5555", status_hz=5.0):
    """
    The PICK visual servo, inline: standoff -> insert -> close the jaws.

    Only the servo. No teleop, no key menu, no viewer, no 'y' -- it starts the
    moment it is called and ends when the jaws are shut on the plate.

    Everything that decides where the arm goes is imported from
    teleop/tibial_base_plate_pick_place_VS.py and used unchanged: its mink IK
    wrapper (TeleopCore), its PBVS law (compute_pbvs_twist), its servo step,
    its alignment measure, its taught goal and standoff, and every gate
    constant. What is NOT reused is that file's wire and its gravity model.

    Why not those two
    -----------------
    The arm is already being held by this process's publisher, with this
    process's gravity feed-forward, and both must continue without a break.
    The previous attempt ran that file's own main(), which meant its publisher
    and its own feed-forward ramping up from zero over 2 s -- during which the
    arm sagged, because this process had stopped supplying torque. So:

        joint targets       come from the servo, cycle by cycle
        the wire and the    stay exactly as they were through the cuRobo
        feed-forward        motion -- never interrupted, never zeroed

    Both gravity models are teleop/payload_model.ArmGravity with the same
    masses, so keeping ours running loses nothing.

    Returns True if the plate was grasped.
    """
    import zmq
    from teleop.g1_real import (ARM_MOTORS, DEX1_OPEN, Dex1Gripper,
                                dex1_motor_to_urdf)

    VS = _import_vs()
    np_ = np
    # Both are locals inside the servo file's main(), not module attributes:
    # dex1_motor_to_urdf it imports from g1_real, and T_CAM_TCP it computes.
    # Same source, same expression.
    T_CAM_TCP = np.linalg.inv(VS.T_TCP_CAM)

    # --- the taught goal and the standoff, from the servo's own files -------
    T_star = VS.load_goal()
    T_standoff = VS.standoff_goal(T_star, VS.STANDOFF_M)
    print("    goal: %s, standoff %.0f mm back along the plate's -Y"
          % (VS.OBJECT, 1000 * VS.STANDOFF_M))
    print("    gates: rotation <= %.1f deg and within %.0f mm of the standoff "
          "to insert;" % (VS.GATE_ROT_DEG, 1000 * VS.STANDOFF_TOL_M))
    print("           converged at < %.0f mm and < %.1f deg held for %.1f s;"
          % (1000 * VS.CONVERGENCE_POS_M, VS.CONVERGENCE_ROT_DEG,
             VS.CONVERGE_HOLD_S))
    print("           retreat above %.1f deg" % VS.RETREAT_ROT_DEG)

    # --- the pose feed -------------------------------------------------------
    ctx = zmq.Context()
    sock = ctx.socket(zmq.SUB)
    sock.connect(addr)
    sock.setsockopt_string(zmq.SUBSCRIBE, "")
    sock.setsockopt(zmq.CONFLATE, 1)
    print("    listening for the plate's pose on %s" % addr)

    # --- the IK, synced to where the arm actually is -------------------------
    core = VS.TeleopCore(arm=ARM)
    idx = np.array(ARM_MOTORS[ARM])
    # Seed the IK from what is being COMMANDED, not from what is measured.
    # The servo file seeds from measured because its arm is limp during its
    # own start-up; ours is being actively held, and the two differ by the
    # tracking lag (1-3 deg). Seeding from measured makes the servo's very
    # first output a step back to the drooped pose -- a visible sag, and the
    # one cycle that tripped the step clamp last run.
    q_cmd0 = body.commanded()
    core.set_body_joints(q_cmd0, include_arm=True)
    core.reset_posture()
    core.anchor()
    print("    IK seeded from the commanded pose (not the measured one, "
          "which lags it by %.2f deg)"
          % np.degrees(np.abs(body.read()[0][idx] - q_cmd0[idx]).max()))

    # --- open the jaws -------------------------------------------------------
    grip = Dex1Gripper(ARM)
    time.sleep(0.3)
    if grip.read() is None:
        print("    NO STATE from the dex1 gripper server -- start "
              "dex1_1_service on the robot.")
        sock.close()
        return False
    print("    opening the jaws fully before servoing (gap was %.1f mm)"
          % VS.jaw_gap_mm(dex1_motor_to_urdf(grip.read()[0])))
    grip.command(DEX1_OPEN)
    t_open = time.time()
    while time.time() - t_open < 4.0:
        st = grip.read()
        if st is not None and abs(st[0] - DEX1_OPEN) < 0.05:
            break
        time.sleep(0.05)
    gap_now = VS.jaw_gap_mm(dex1_motor_to_urdf(grip.read()[0]))
    print("    jaws at %.1f mm (the plate is 72.2 mm across them)" % gap_now)
    if gap_now < 80.0:
        print("    WARNING: the jaws did not reach full open. The last run "
              "servoed with them at 55 mm, narrower than the plate, and it "
              "could never have grasped it.")

    # --- the loop ------------------------------------------------------------
    T_filt = None
    phase, phase_since = "STANDOFF", time.time()
    converged_since = None
    next_status = 0.0
    grasped = False
    Ad = VS.adjoint_se3(VS.T_TCP_CAM)
    V_cam = np.zeros(6)          # held between poses, zeroed when stale
    last_valid = None
    last = dict(phase=phase, pos=0.0, lat=0.0, rot=0.0, v=0.0)
    n_pose = n_cycle = 0
    t_start = time.time()

    # Telemetry. The last run could not be diagnosed from logs because this
    # servo wrote none -- "was the arm limp before it started?" had no answer.
    log = None
    try:
        os.makedirs(os.path.join(ROOT, "data", "debug_vs"), exist_ok=True)
        logp = os.path.join(ROOT, "data", "debug_vs", "pick_servo_%s.jsonl"
                            % time.strftime("%Y%m%d_%H%M%S"))
        log = open(logp, "w")
        print("    telemetry -> %s" % os.path.relpath(logp, ROOT))
    except OSError as exc:
        print("    (no telemetry: %s)" % exc)

    print("\n    servoing at %.0f Hz. ANY KEY ABORTS (the arm stays held).\n"
          % (1.0 / core.dt))
    try:
        while True:
            now = time.time()
            if keys.get() is not None:
                print("\n    ABORT -- the arm stays held where it is.")
                break
            try:
                msg = sock.recv_json(flags=zmq.NOBLOCK)
            except zmq.Again:
                msg = None

            if msg is not None and msg.get("valid"):
                n_pose += 1
                T_raw = np_.array(msg["T_cam_obj"])
                if msg.get("snapped"):
                    T_filt = None
                    if phase == "INSERT":
                        phase, phase_since = "STANDOFF", now
                        print("\n    axes re-snapped mid-insertion -> backing "
                              "off to re-align")
                if T_filt is None:
                    T_filt = T_raw.copy()
                else:
                    a = VS.EMA_ALPHA
                    T_filt[:3, 3] = a * T_raw[:3, 3] + (1 - a) * T_filt[:3, 3]
                    qr = VS.R.from_matrix(T_raw[:3, :3]).as_quat()
                    qp = VS.R.from_matrix(T_filt[:3, :3]).as_quat()
                    if np_.dot(qr, qp) < 0:
                        qr = -qr
                    qs = (1 - a) * qp + a * qr
                    T_filt[:3, :3] = VS.R.from_quat(qs / np_.linalg.norm(qs)).as_matrix()

                lat, along, rot = VS.grasp_alignment(T_filt, T_star,
                                                     VS.T_TCP_CAM, T_CAM_TCP)
                _ls, _as_, _ = VS.grasp_alignment(T_filt, T_standoff,
                                                  VS.T_TCP_CAM, T_CAM_TCP)
                d_standoff = float(np_.hypot(_ls, _as_))
                aligned = rot <= VS.GATE_ROT_DEG

                if phase == "STANDOFF":
                    if aligned and d_standoff <= VS.STANDOFF_TOL_M:
                        phase, phase_since, converged_since = "INSERT", now, None
                        print("\n    at the standoff (%.1f mm from it, %.1f "
                              "deg) -> straight line in"
                              % (1000 * d_standoff, rot))
                    elif now - phase_since > VS.STANDOFF_TIMEOUT_S:
                        print("\n    could not reach the standoff within "
                              "%.0f s (along %.0f mm, %.1f deg). Holding."
                              % (VS.STANDOFF_TIMEOUT_S, 1000 * along, rot))
                        break
                elif rot > VS.RETREAT_ROT_DEG:
                    phase, phase_since = "STANDOFF", now
                    print("\n    rotation lost while inserting (%.1f deg) -> "
                          "backing off" % rot)

                pos_err = float(np_.hypot(lat, along))
                if pos_err < VS.CONVERGENCE_POS_M and rot < VS.CONVERGENCE_ROT_DEG:
                    if converged_since is None:
                        converged_since = now
                else:
                    converged_since = None

                if (phase == "INSERT" and converged_since is None
                        and now - phase_since > VS.INSERT_TIMEOUT_S):
                    print("\n    INSERT gave up after %.0f s: grasp %.1f mm "
                          "and %.1f deg off. Holding."
                          % (VS.INSERT_TIMEOUT_S, 1000 * pos_err, rot))
                    break

                if (phase == "INSERT" and converged_since is not None
                        and now - converged_since >= VS.CONVERGE_HOLD_S):
                    # Stop servoing BEFORE the jaws move: the fingers are about
                    # to cross the camera's view of the plate, and a pose
                    # estimate shifting under a live loop would move the hand
                    # at the worst possible moment. (The servo file's reason,
                    # and its behaviour.)
                    print("\n    pre-grasp reached: %.1f mm, %.1f deg off."
                          % (1000 * pos_err, rot))
                    print("    arm holding; closing the jaws to %.1f mm"
                          % VS.GRASP_GAP_MM)
                    grip.command(VS.gap_to_dex1_motor(VS.GRASP_GAP_MM))
                    t_close = time.time()
                    while time.time() - t_close < 5.0:
                        st = grip.read()
                        if st is not None:
                            g = VS.jaw_gap_mm(dex1_motor_to_urdf(st[0]))
                            print("\r    jaws %6.1f mm -> %.1f mm"
                                  % (g, VS.GRASP_GAP_MM), end="", flush=True)
                            if abs(g - VS.GRASP_GAP_MM) < 1.0:
                                break
                        time.sleep(0.05)
                    print("\n    GRASPED. Everything stops here.")
                    grasped = True
                    break

                # --- the twist, recomputed on each new pose ---------------
                goal = T_standoff if phase == "STANDOFF" else T_star
                V_cam, err_m, rot_deg, _t = VS.compute_pbvs_twist(T_filt, goal)
                if err_m <= VS.VS_NEAR_M:
                    V_cam = V_cam * VS.VS_NEAR_GAIN
                last_valid = now
                last = dict(phase=phase, pos=pos_err, lat=lat, rot=rot,
                            v=float(np_.linalg.norm(V_cam[:3])))

            # --- DRIVE, EVERY CYCLE ---------------------------------------
            # Zero-order hold on the last twist, exactly as the servo file
            # does it. servo_step integrates core.dt of motion per call, so
            # calling it only when a pose arrives runs the arm at the
            # TRACKER's rate instead of the loop's: against a ~25 Hz tracker
            # at a 200 Hz loop that is one eighth of the commanded velocity.
            # That is why the last run crawled and then timed out at the
            # standoff -- the control law was asking for 40 mm/s and getting
            # about 5.
            stale = np.inf if last_valid is None else now - last_valid
            if stale > VS.POSE_TIMEOUT:
                V_cam = np.zeros(6)
            VS.servo_step(core, Ad, V_cam)

            # The ONLY thing that leaves this loop: seven joint targets.
            # The publisher and its gravity torque are untouched.
            body.write_arm(core.arm_q())

            q_meas_now = body.read()[0]
            track = float(np.abs(q_meas_now[idx] - core.arm_q()).max())
            if track > VS.TRACK_ABORT:
                print("\n    STOPPED: the arm is %.2f rad (%.1f deg) away "
                      "from the command -- it is blocked, limp or fighting "
                      "something." % (track, np.degrees(track)))
                break

            if log is not None:
                log.write(json.dumps(dict(
                    t=now - t_start, phase=phase, stale_ms=1000 * min(stale, 9.9),
                    pos_err_mm=1000 * last["pos"], lat_mm=1000 * last["lat"],
                    rot_deg=last["rot"], v_mm_s=1000 * float(np.linalg.norm(V_cam[:3])),
                    track_deg=np.degrees(track), n_pose=n_pose, n_cycle=n_cycle,
                    q_cmd=list(np.asarray(core.arm_q(), float)),
                    q_meas=list(np.asarray(q_meas_now[idx], float)))) + "\n")
            n_cycle += 1

            if now >= next_status:
                next_status = now + 1.0 / status_hz
                print("\r    [%-8s] grasp %6.1f mm  lat %5.1f  rot %5.1f deg"
                      "  |v| %4.0f mm/s  track %4.1f deg  %4.0f Hz / pose "
                      "%3.0f Hz   "
                      % (last["phase"], 1000 * last["pos"], 1000 * last["lat"],
                         last["rot"], 1000 * float(np.linalg.norm(V_cam[:3])),
                         np.degrees(track), n_cycle / max(now - t_start, 1e-3),
                         n_pose / max(now - t_start, 1e-3)),
                      end="", flush=True)
            time.sleep(max(0.0, core.dt - (time.time() - now)))
    finally:
        sock.close()
        grip.stop()
        body.hold_here()
        if log is not None:
            log.close()
        dur = max(time.time() - t_start, 1e-3)
        print("    ran %.1f s: %d loop cycles (%.0f Hz), %d poses (%.0f Hz)"
              % (dur, n_cycle, n_cycle / dur, n_pose, n_pose / dur))
        if body.n_clamped:
            print("    NOTE: %d servo cycles asked for a joint step bigger "
                  "than %.1f deg and were clamped."
                  % (body.n_clamped, np.degrees(MAX_SERVO_STEP_RAD)))
    return grasped


def bail(body, args, message, keys=None):
    """
    Stop, but never by letting go.

    The arm KEEPS BEING HELD while this prints why it stopped, and the gains
    are only faded once the operator presses 'x'. Fading on the way out of an
    error would mean an unexpected failure is also an unexpected sag.
    """
    print("\n" + message)
    if args.dry_run or body is None or not body._running:
        sys.exit(1)
    print("    the arm is STILL BEING HELD where it is.")
    print("    press 'x' to fade the gains over %.0f s and exit -- "
          "SUPPORT THE ARM FIRST." % args.relax_seconds)
    if keys is not None:
        keys.wait_for(("x",), "")
    else:
        input("    press enter when ready to fade ...")
    body.relax(args.relax_seconds)
    sys.exit(1)


def capture_depth(addr, out_prefix, frames):
    """One snapshot from the head camera, saved for the planner to read."""
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "capture_head_cam.py"),
           "--addr", addr, "--frames", str(frames), "--out", out_prefix]
    print("    " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=ROOT)
    return r.returncode == 0


def take_plate_pose(path, keys, baseline_mtime, capture_mtime):
    """
    The operator says WHEN the plate pose is the current one.

    fp_headcam_tibial_plate.py leaves its json on disk between runs, so the
    file being present proves nothing: the pose in it may be an hour old and
    describe a different arrangement of the table. Watching the modification
    time is not enough either -- a run that fails its inlier gate deliberately
    does NOT rewrite the file, so the mtime can sit still while the operator
    reasonably believes a fresh pose was just taken.

    So this waits for a keypress, then reads the file and prints exactly what
    it got -- position, age, how many poses agreed -- and refuses a pose older
    than this session's depth snapshot, because a pose predating the picture
    of the scene cannot describe that scene. 'f' forces it anyway.
    """
    print("\n    Run the plate pose finder in ANOTHER terminal now:")
    print("        python third_party/FoundationPose/fp_headcam_tibial_plate.py")
    while True:
        k = keys.wait_for(("p",),
                          "    press 'p' once it has finished writing the "
                          "pose   ('q' to give up)")
        if k != "p":
            return False
        if not os.path.exists(path):
            print("    %s does not exist yet -- has the finder been run?"
                  % os.path.relpath(path, ROOT))
            continue
        m = os.path.getmtime(path)
        with open(path) as f:
            d = json.load(f)
        st = d.get("stats", {})
        print("    %s" % os.path.relpath(path, ROOT))
        print("      written  %s   (%.0f s ago)"
              % (d.get("created", "?"), time.time() - m))
        print("      plate at %s mm in the head camera frame"
              % d.get("position_mm"))
        print("      %s of %s poses agreed, spread %s mm, %s deg rms"
              % (st.get("inliers"), st.get("valid_poses"),
                 st.get("translation_std_mm"), st.get("rotation_rms_deg")))
        if baseline_mtime is not None and m <= baseline_mtime:
            print("      WARNING: this file has not changed since this runner "
                  "started.")
        if capture_mtime is not None and m <= capture_mtime:
            print("      REFUSING: this pose is OLDER than the depth snapshot")
            print("      taken in step 3, so it describes an earlier scene.")
            print("      Re-run the finder and press 'p' again, or 'f' to "
                  "force it.")
            if keys.wait_for(("f", "p"), "      'p' = re-check, 'f' = force") != "f":
                continue
            print("      forced.")
        return True


def plan_subprocess(joints, capture, plate, out, extra):
    """
    cuRobo in its own process, on purpose.

    The planner takes ~6.7 GB and holds CUDA graphs that deleting the object
    does not release, so planning and then opening viser in one process runs
    the 8 GB card out of memory. A subprocess gives the memory back on exit.
    """
    py = os.path.join(os.path.expanduser("~"), "miniforge3", "envs", "curobo",
                      "bin", "python")
    cmd = [py, "-u", os.path.join(ROOT, "teleop", "viser_real_approach.py"),
           "--plan-only", "--joints", joints, "--capture", capture,
           "--plate", plate, "--out", out] + list(extra)
    print("    " + " ".join(cmd[1:]))
    r = subprocess.run(cmd, cwd=ROOT)
    return r.returncode == 0 and os.path.exists(out)


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--iface", default="eno1")
    p.add_argument("--addr", default="tcp://192.168.123.164:5556")
    p.add_argument("--frames", type=int, default=10)
    p.add_argument("--capture", default=DEF_CAPTURE)
    p.add_argument("--plate", default=DEF_PLATE)
    p.add_argument("--joints", default=DEF_JOINTS)
    p.add_argument("--plan", default=DEF_PLAN)
    p.add_argument("--start-clearance", type=float, default=0.050,
                   help="metres the closest self-collision pair must have at "
                        "the start pose. 0 deg of roll measured 40.3 mm and "
                        "would not plan; 6 deg measured 50.8 mm and did")
    p.add_argument("--move-speed", type=float, default=0.20,
                   help="rad/s for the move to the start pose (11.5 deg/s)")
    p.add_argument("--replay-speed", type=float, default=0.20,
                   help="rad/s for replaying the planned route. 0.20 puts a "
                        "90 deg route at about 8 s. Abort is polled every "
                        "20 ms, so the arm travels ~6 deg in a half-second "
                        "human reaction; raise further only with that in "
                        "mind. Clamped to g1_real's MAX_JOINT_SPEED")
    p.add_argument("--settle-deg", type=float, default=2.0,
                   help="how close the ARM must get to the final goal before "
                        "it is called settled. It never reaches it exactly: "
                        "steady-state droop is most of a degree")
    p.add_argument("--max-lag-deg", type=float, default=10.0,
                   help="stop if the arm falls this far behind the command. "
                        "A growing lag means something is resisting it")
    p.add_argument("--pose-addr", default="tcp://127.0.0.1:5555",
                   help="where the wrist-camera FoundationPose runner "
                        "publishes the plate's pose")
    p.add_argument("--relax-seconds", type=float, default=3.0,
                   help="how long to fade the joint gains to zero on exit. "
                        "In debug mode nothing else holds the arm up, so this "
                        "turns a drop into a sag")
    p.add_argument("--debug", action="store_true",
                   help="force debug mode (publish to rt/lowcmd) even when a "
                        "motion service is reported")
    p.add_argument("--no-gravity", action="store_true",
                   help="send tau = 0 instead of the gravity feed-forward")
    p.add_argument("--ff-scale", type=float, default=1.0)
    p.add_argument("--ff-ramp", type=float, default=2.0)
    p.add_argument("--ff-max", type=float, default=8.0)
    p.add_argument("--half-y", type=float, default=1.2,
                   help="half width of the unseen-table wings, metres")
    p.add_argument("--x-far", type=float, default=1.5)
    p.add_argument("--obstacle-margin", type=float, default=0.015,
                   help="grow every mapped surface by this many metres, and "
                        "lift the table's top face and pull its near edge "
                        "toward the robot by the same. 0 is what grazed the "
                        "table")
    p.add_argument("--table-thickness", type=float, default=0.10)
    p.add_argument("--tries", type=int, default=40)
    p.add_argument("--viser-port", type=int, default=8080)
    p.add_argument("--dry-run", action="store_true",
                   help="do everything except publish to the robot")
    args = p.parse_args()

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    ChannelFactoryInitialize(0, args.iface)
    from teleop.g1_real import (ARM_MOTORS, BODY_JOINTS, FSM_NAMES,
                                FSM_REFUSE, query_robot_mode)

    print("=" * 72)
    print("TIBIAL APPROACH -- plan and replay only, no visual servoing")
    print("=" * 72)

    # ---- 1. connect, read, choose a start pose -----------------------------
    print("\n[1] reading rt/lowstate on %s" % args.iface)
    gravity = None
    if not args.no_gravity:
        from teleop.payload_model import ArmGravity, D405_MASS, MOUNT_MASS
        gravity = ArmGravity(None, arm=ARM)
        gravity.hold_plate(False)
        print("    gravity feed-forward ON: mount %.0f g + D405 %.0f g, "
              "scale %.2f, ramp %.1f s, clamp %.1f Nm, slew %.1f Nm/s"
              % (MOUNT_MASS * 1000, D405_MASS * 1000, args.ff_scale,
                 args.ff_ramp, args.ff_max, FF_SLEW_NM_PER_S))
        print("    the plate is NOT in the model: this runner grips nothing")
    else:
        print("    gravity feed-forward OFF (tau = 0)")

    # WHICH TOPIC. query_robot_mode() returns (service_name, fsm_id), and an
    # empty service name means the motion service is not running -- debug
    # mode -- in which case rt/arm_sdk is ignored and commands must go to
    # rt/lowcmd. Getting this wrong is silent: the publisher works, the CRC is
    # fine, and the arm simply never moves.
    service, fsm = "", None
    try:
        service, fsm = query_robot_mode()
    except Exception as exc:
        print("    (could not query the motion switcher: %s: %s -- assuming "
              "debug mode)" % (type(exc).__name__, exc))
    motion_mode = bool(service) and not args.debug
    if motion_mode:
        print("    MOTION MODE: motion service %r, fsm %s -> rt/arm_sdk"
              % (service, FSM_NAMES.get(fsm, fsm)))
        if fsm in FSM_REFUSE:
            sys.exit("    robot is in %s; stand it up first "
                     "(L2+B -> L2+UP held -> R1+X)" % FSM_NAMES[fsm])
    else:
        print("    DEBUG MODE: no motion service -> rt/lowcmd")
        if not args.dry_run:
            release_mode()

    global _BODY
    body = Body(mode="motion" if motion_mode else "debug")
    _BODY = body
    ff = FeedForward(gravity, args.ff_scale, args.ff_max, args.ff_ramp,
                     ARM_MOTORS[ARM])
    time.sleep(0.3)
    q_now, mode_machine = body.read()
    if q_now is None:
        sys.exit("    no rt/lowstate -- is the robot on and is --iface right?")
    body.cmd.mode_machine = mode_machine
    print("    lowstate ok, mode_machine %d" % mode_machine)

    q_start, deg, rows = pick_start_pose(q_now, args.start_clearance)
    print("\n    self-collision clearance vs shoulder-roll retract:")
    for d, m, a, b in rows[:9]:
        mark = "  <-- chosen" if (deg is not None and abs(d - deg) < 1e-6) else ""
        print("       %4.1f deg -> %+6.1f mm   %s / %s%s"
              % (d, 1000 * m, a, b, mark))
    if q_start is None:
        sys.exit("no shoulder-roll retract up to 30 deg reaches %.0f mm of "
                 "clearance; move the arm by hand and rerun"
                 % (1000 * args.start_clearance))
    print("    START pose = measured with shoulder_roll rolled out %.1f deg"
          % deg)

    os.makedirs(os.path.dirname(args.joints), exist_ok=True)
    with open(args.joints, "w") as f:
        json.dump({"q": {n: float(v) for n, v in zip(BODY_JOINTS, q_start)},
                   "q29": [float(v) for v in q_start],
                   "names": list(BODY_JOINTS),
                   "note": "START pose: measured, shoulder_roll out %.1f deg"
                           % deg}, f, indent=2)
    print("    wrote %s" % os.path.relpath(args.joints, ROOT))

    plate_baseline = (os.path.getmtime(args.plate)
                      if os.path.exists(args.plate) else None)

    with Keys(auto=args.dry_run) as keys:
        try:
            # ---- 2. move there ------------------------------------------------
            print("\n[2] move the arm to the START pose")
            print("    this MOVES THE REAL ROBOT at %.2f rad/s (%.1f deg/s)"
                  % (args.move_speed, np.degrees(args.move_speed)))
            k = keys.wait_for(("g",), "    press 'g' to go, 'q' to quit")
            if k != "g":
                sys.exit("    quit before moving")
            if args.dry_run:
                print("    --dry-run: not publishing")
            else:
                body.start(ff)
                print("    publishing at %.0f Hz; the arm is held from now on"
                      % body.rate)
                if not drive(body, keys, [q_start], args.move_speed,
                             settle_deg=args.settle_deg,
                             max_lag_deg=args.max_lag_deg,
                             label="moving to start"):
                    bail(body, args, "    the move to the start pose did not "
                                     "finish.", keys)

            # ---- 3. snapshot the scene ----------------------------------------
            print("\n[3] snapshot the head camera's depth")
            if not capture_depth(args.addr, args.capture, args.frames):
                bail(body, args, "    capture failed -- is head_cam_server.py "
                                 "running on the Jetson?", keys)

            # ---- 4. the plate pose --------------------------------------------
            print("\n[4] the plate's pose")
            cap_mtime = (os.path.getmtime(args.capture + ".npz")
                         if os.path.exists(args.capture + ".npz") else None)
            if not take_plate_pose(args.plate, keys, plate_baseline, cap_mtime):
                bail(body, args, "    gave up waiting for the plate pose", keys)

            # ---- 5. plan -------------------------------------------------------
            print("\n[5] planning with cuRobo (subprocess)")
            extra = ["--half-y", str(args.half_y), "--x-far", str(args.x_far),
                     "--table-thickness", str(args.table_thickness),
                     "--obstacle-margin", str(args.obstacle_margin),
                     "--tries", str(args.tries)]
            if not plan_subprocess(args.joints, args.capture, args.plate,
                                   args.plan, extra):
                bail(body, args, "    no plan -- nothing will be replayed", keys)
            with open(args.plan) as f:
                rec = json.load(f)
            traj_arm = np.asarray(rec["trajectory"], float)
            names = rec["joint_names"]
            print("    %d steps, goal %.0f mm az %+.0f el %+.0f"
                  % (len(traj_arm), rec["key"]["range_mm"],
                     rec["key"]["azimuth_deg"], rec["key"]["elevation_deg"]))

            # the plan moves 7 arm joints; everything else stays where it is
            idx = np.array(ARM_MOTORS[ARM])
            traj29 = np.tile(q_start, (len(traj_arm), 1))
            for i, n in enumerate(names):
                if n in BODY_JOINTS:
                    traj29[:, BODY_JOINTS.index(n)] = traj_arm[:, i]

            step = np.abs(np.diff(traj29[:, idx], axis=0)).max(axis=1)
            print("    largest single-step joint move %.2f deg; at %.2f rad/s the "
                  "replay takes about %.0f s"
                  % (np.degrees(step.max()), args.replay_speed,
                     np.abs(np.diff(traj29[:, idx], axis=0)).max(axis=1).sum()
                     / args.replay_speed))

            # ---- 6. inspect ----------------------------------------------------
            print("\n[6] opening viser to inspect the route")
            py = os.path.join(os.path.expanduser("~"), "miniforge3", "envs",
                              "curobo", "bin", "python")
            viser = subprocess.Popen(
                [py, "-u", os.path.join(ROOT, "teleop", "viser_real_collision.py"),
                 "--port", str(args.viser_port), "--joints", args.joints,
                 "--capture", args.capture, "--plate", args.plate,
                 "--plan", args.plan, "--voxel-stride", "2",
                 "--thickness", str(args.table_thickness),
                 "--obstacle-margin", str(args.obstacle_margin),
                 "--half-y", str(args.half_y), "--x-far", str(args.x_far)],
                cwd=ROOT)
            print("    http://localhost:%d  -- check the route against the "
                  "collision geometry" % args.viser_port)

            # ---- 7. replay -----------------------------------------------------
            print("\n[7] replay on the REAL ROBOT")
            print("    %.2f rad/s (%.1f deg/s). ANY KEY ABORTS mid-motion."
                  % (args.replay_speed, np.degrees(args.replay_speed)))
            k = keys.wait_for(("r",), "    press 'r' to replay, 'q' to quit")
            ok = False
            if k == "r":
                if args.dry_run:
                    print("    --dry-run: not publishing")
                else:
                    ok = drive(body, keys, traj29, args.replay_speed,
                               settle_deg=args.settle_deg,
                               max_lag_deg=args.max_lag_deg,
                               label="replay step")
            else:
                print("    quit without replaying")

            if not ok:
                print("\n    the approach did not complete, so the visual servo "
                      "is NOT offered.")
                print("    the arm is still held. press 'x' to fade the gains and "
                      "exit.")
                keys.wait_for(("x",), "")
                if not args.dry_run:
                    print("    fading gains over %.0f s -- SUPPORT THE ARM"
                          % args.relax_seconds)
                    body.relax(args.relax_seconds)
                viser.terminate()
                print("done (approach not completed)")
                return

            # ---- 8. the visual servo, in this process --------------------------
            print("\n[8] visual servoing -- the PICK")
            print("""
    The pick servo only: standoff -> insert -> close the jaws, and it stops
    there. No teleop, no key menu, no viewer, no second file to start and no
    'y' to press -- it begins the moment you say so.

    Where it goes is decided by teleop/tibial_base_plate_pick_place_VS.py's
    own code, imported and used unchanged: its mink IK, its PBVS law, its
    alignment measure, its taught goal and standoff, and every gate constant.
    What it does NOT bring is that file's publisher or its gravity model --
    this process keeps both, running without a break since the arm first
    moved, so there is no ramp and nothing to sag.

    It needs the wrist-camera pose runner publishing on 5555 (your docker
    one is fine). The jaws are opened fully at the start, by this servo.
""")
            k = keys.wait_for(("s", "x"),
                              "    press 's' to start the pick servo, "
                              "'x' to fade and exit instead")
            if k == "s":
                if args.dry_run:
                    print("    --dry-run: not starting the servo")
                else:
                    got = run_pick_servo(body, keys, addr=args.pose_addr)
                    print("\n    servo finished: %s. The arm is still held."
                          % ("PLATE GRASPED" if got else "no grasp"))

            # Only fade if THIS process is still the one holding the arm. After a
            # successful handover it is not -- the servo is -- and fading here
            # would be fading nothing while implying otherwise.
            if body._running and not args.dry_run:
                print("\n    the arm is STILL BEING HELD at its current pose.")
                print("    press 'x' to fade the gains out over %.0f s and exit."
                      % args.relax_seconds)
                print("    SUPPORT THE ARM FIRST: nothing else holds it up, so "
                      "once")
                print("    the gains reach zero it will sag under its own weight.")
                keys.wait_for(("x",), "")
                print("    fading gains to zero over %.0f s ..."
                      % args.relax_seconds)
                body.relax(args.relax_seconds)
            else:
                print("\n    this process is no longer holding the arm.")
            viser.terminate()
        except Exception:
            # NOTHING here may release the arm. A bug in this file is not a
            # reason for the robot to let go: the publisher thread is still
            # running and still holding, so report, keep holding, and wait
            # for the operator to ask for the fade. This exists because an
            # AttributeError on one line once dropped the arm mid-run.
            import traceback
            print("\n\n    !! THIS RUNNER HIT A BUG:")
            traceback.print_exc()
            if body is not None and body._running and not args.dry_run:
                print("\n    THE ARM IS STILL BEING HELD. "
                      "Nothing was released.")
                print("    press 'x' to fade the gains over %.0f s and "
                      "exit -- SUPPORT THE ARM FIRST."
                      % args.relax_seconds)
                keys.wait_for(("x",), "")
                print("    fading ...")
                body.relax(args.relax_seconds)
            try:
                viser.terminate()
            except Exception:
                pass
            return
    print("done (replay %s)" % ("completed" if ok else "not completed"))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\ninterrupted")
    finally:
        # Never leave the publisher thread to die with the process: in debug
        # mode that is the arm going limp at whatever height it is holding.
        if _BODY is not None and _BODY._running:
            print("fading the arm's gains to zero over 3 s -- SUPPORT THE ARM")
            try:
                _BODY.relax(3.0)
            except Exception as exc:
                print("  relax failed (%s); the arm will go limp" % exc)
