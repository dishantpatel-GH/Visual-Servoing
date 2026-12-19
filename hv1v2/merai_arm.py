#!/usr/bin/env python3
"""
One arm of the real HV1V2 through the merai SDK (merai_sdk2), for hv1v2/keyboard_teleop.py.

The SDK is used as it is: nothing in its folder is edited, and nothing is written into it (no
install, no byte-code). Only its public client is called: merai.Robot, and the joint table in
merai_manip.joints. It needs Python 3.12, so the real robot runs from ~/hv1v2-venv, not from the
tv environment the simulation uses.

Two ways to run the arm, the SDK's two modes:

  debug   The robot HUNG ON THE CRANE in DEBUG mode. No walking policy, nothing balances it, the
          legs are damped. This program holds the SDK's 17 upper-body joints (arms, head, waist
          yaw) with the robot's READY gains and moves one arm. Feed-forward torque can be sent, so
          this is the mode with gravity compensation. When the program ends the gains are ramped
          down to the robot's DAMPING values and the robot is put in DAMPING, as the SDK does.
  walk    The robot standing in WALK_TELEOP, balanced by its policy. The policy takes position
          targets only (no torque, its own gains), and brings the arms home by itself 0.25 s after
          the targets stop.

Why not merai_manip.UpperBody: it cannot carry a feed-forward torque, and it hides the full joint
state and the mode. This class follows it line for line where it matters (the checks before
taking the arm, the command authority, a 100 Hz sender thread that keeps sending the last command,
limits clipped, speed capped, the mode watched ten times a second).

This program NEVER asks for DEBUG or a walking mode. The person at the robot does that
(tools/mode.py debug, or the pad). The one mode change it makes is DEBUG -> DAMPING at the end.
"""
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# The copy with Dex1 support first; the earlier one (arms only) if that is not there.
SDK_DEFAULTS = ("/home/dishant/Music/merai_sdk2-main/merai_sdk2-main",
                "/home/dishant/Pictures/merai_sdk2-main/merai_sdk2-main")
CLIENT = "hv1v2_keyboard_teleop"
MODES = {"debug": "DEBUG", "walk": "WALK_TELEOP"}

RATE_HZ = 100.0               # the SDK's own send rate; joint state comes back at 50 Hz
IK_JOINT_VEL = 0.5            # rad/s the IK may ask of an arm joint on the real robot
LINK_SPEED = 0.6              # rad/s cap in the sender: above the IK's, so it never lags the IK
PARK_SPEED = 0.30             # rad/s peak on the moves to the READY pose
MIN_MOVE_S = 3.0
GAIN_RAMP_S = 1.5             # debug: gains up when the arm is taken
RELEASE_S = 2.0               # debug: gains down before DAMPING
STATE_MAX_AGE = 0.3           # s; older joint state than this counts as no state
HAND_CLEAR_M = 0.040          # forearm and hand to the body: the vendor teleop's own value
# Feed-forward clamp per arm joint, N.m: 30 as in the vendor teleop (gravity_max_nm), and never
# more than 70 % of the drive's limit (43, 43, 43, 43, 20, 10.5, 10.5 in hardware.yaml).
TAU_MAX = np.array([30.0, 30.0, 30.0, 30.0, 14.0, 7.0, 7.0])

# The robot's DAMPING gains for the 17 joints (merai_mode.yaml damping_kp / damping_kd): shoulders,
# elbows and waist are damped only, wrists and head are held. The release ramp ends on these, so
# entering DAMPING afterwards changes nothing.
_DAMP = {"shoulder": (0.0, 20.0), "elbow": (0.0, 20.0), "waist": (0.0, 30.0)}


def load_sdk(path=None):
    """Import the SDK from its folder without installing it or writing into it."""
    chosen = path or os.environ.get("MERAI_SDK")
    if not chosen:
        chosen = next((d for d in SDK_DEFAULTS if (Path(d) / "merai" / "robot.py").exists()), SDK_DEFAULTS[0])
    path = Path(chosen).expanduser()
    if not (path / "merai" / "robot.py").exists():
        sys.exit(f"no merai SDK at {path}; give its folder with --sdk or $MERAI_SDK")
    if sys.version_info < (3, 12):
        sys.exit("the merai SDK needs Python 3.12; run the real robot with ~/hv1v2-venv/bin/python")
    sys.dont_write_bytecode = True
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    import merai
    from merai_manip import joints
    try:
        from merai_manip import dex1                # the copies of the SDK from 2026-12 on
    except ImportError:
        dex1 = None
    return SimpleNamespace(merai=merai, joints=joints, dex1=dex1, path=path)


def network(interface=None, domain=None):
    """The network card and DDS domain, from the flags or the SDK's environment variables.

    Both must be given: left out, the SDK joins domain 0 on whatever card it finds."""
    interface = interface or os.environ.get("MERAI_INTERFACE")
    if domain is None and os.environ.get("MERAI_DOMAIN_ID"):
        domain = int(os.environ["MERAI_DOMAIN_ID"])
    if not interface or domain is None:
        sys.exit("the robot's network is not set. Give --interface and --domain, or export\n"
                 "    MERAI_INTERFACE=<your card on the robot's network, see: ip -br addr>\n"
                 "    MERAI_DOMAIN_ID=<the robot's DDS domain; the SDK's README says 33 for tahiti-d1-002>")
    return interface, int(domain)


def first(merai, read, what, timeout=3.0):
    """A value from a connection that has only just been made: its first message may not be in yet."""
    end = time.monotonic() + timeout
    while True:
        try:
            return read()
        except merai.StaleDataError:
            if time.monotonic() > end:
                raise RuntimeError(f"the robot is not publishing its {what}")
            time.sleep(0.05)


def look(sdk, interface, domain):
    """Read the robot once and disconnect: (mode name, {joint: rad} for all 31, pelvis tilt in rad).

    Takes no authority and sends nothing."""
    m = sdk.merai
    r = m.Robot(interface, domain_id=domain, low_rate=True)
    r.connect(timeout=5.0)
    try:
        mode = first(m, lambda: r.mode(max_age=1.0), "mode").name
        q = dict(zip(m.JOINT_NAMES, map(float, first(m, lambda: r.joint_state(max_age=0.5), "joint state").position)))
        try:
            tilt = float(r.imu(max_age=1.0).tilt_angle)
        except m.StaleDataError:
            tilt = None
        return mode, q, tilt
    finally:
        r.close()            # not `with`: the context manager sends a zero walking velocity on exit


class Gripper:
    """
    One Dex1-1 through the SDK's own client (merai_manip.Dex1), which talks to the robot's
    merai_dex1 service (unit dex1-1; `sudo dex1/setup.sh` on the board the gripper is plugged into).

    The client's rules stay as they are: a position is never sent further than torque / kp from
    where the jaws are, nothing is sent before the first command, and 1 s after the commands stop
    the robot switches the motor off -- a HELD PART IS LET GO WHEN THE PROGRAM ENDS.

    What is added here is the G1's units, because every jaw number in the servo is the G1's: the
    gap in mm is the G1 file's own mapping of this same gripper's motor angle
    (teleop/g1_real.py dex1_motor_to_urdf, then the gap of the G1's gripper model), so "73.4 mm",
    "stopped between 67 and 76 mm" and "wider than 80 mm" mean on this robot what they mean there.
    The speed is the G1's too (3 rad/s; the client's own default is 5).
    """
    OPEN_RAD = 5.32                       # the G1 file's DEX1_OPEN: this gripper's measured travel
    MM_AT_ZERO, MM_PER_RAD = 1.1, 2000.0 * 0.0445 / 5.32      # gap = 50.1 - 2000 * (0.0245 - 0.0445 * rad / 5.32)
    SPEED = 3.0                           # rad/s, the G1 file's DEX1_SPEED
    STALE_S = 0.5                         # the G1 file's GRIPPER_STALE_S

    def __init__(self, sdk, side, interface, domain, wait=2.0):
        if sdk.dex1 is None:
            raise RuntimeError(f"the SDK copy at {sdk.path} has no Dex1 support (no merai_manip/dex1.py)")
        self.mod, self.side = sdk.dex1, side
        try:
            self.dex1 = sdk.dex1.Dex1(interface, domain_id=domain, wait=wait)
        except TimeoutError as exc:
            raise RuntimeError("no Dex1 gripper is answering on the robot's DDS. Is the dex1-1 service running "
                               "(the robot's web page, Hands & audio; or dex1/setup.sh status on its board)?") from exc
        if side not in self.dex1.sides:
            fitted = ", ".join(self.dex1.sides)
            self.dex1.close()
            raise RuntimeError(f"a Dex1 gripper answers, but not the {side} one (fitted: {fitted})")
        self.last_gap = self.gap_mm() or 0.0
        self.torque = self.mod.TORQUE_MOVE

    def gap_mm(self):
        """The jaw gap in the G1's millimetres, or None while the gripper's state is older than STALE_S."""
        s = self.dex1.state()[self.side]
        if not s.get("connected") or s.get("age", 9.0) > self.STALE_S or "position" not in s:
            return None
        self.last_gap = self.MM_AT_ZERO + self.MM_PER_RAD * float(s["position"])
        return self.last_gap

    def to_gap(self, gap_mm, torque=None):
        """Send the jaws to a gap (G1 mm). Returns at once; the client slews it and limits the squeeze."""
        rad = float(np.clip((gap_mm - self.MM_AT_ZERO) / self.MM_PER_RAD, self.mod.CLOSED, self.OPEN_RAD))
        self.torque = self.mod.TORQUE_MOVE if torque is None else torque
        self.dex1.set_position(self.side, rad, speed=self.SPEED, torque=self.torque)

    def open(self):
        self.to_gap(self.MM_AT_ZERO + self.MM_PER_RAD * self.OPEN_RAD)

    def close(self):
        """Close until something stops the jaws, squeezing with the client's grasp torque (0.6 N.m)."""
        self.to_gap(self.MM_AT_ZERO, torque=self.mod.TORQUE_GRASP)

    def holding(self):
        try:
            return bool(self.dex1.holding(self.side))
        except RuntimeError:
            return False

    def check(self):
        self.dex1.check()

    def shutdown(self):
        """Stop sending. 1 s later the robot switches the motor off: whatever is held is let go."""
        self.dex1.close()


def _minjerk(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


class ArmLink:
    def __init__(self, sdk, mode, arm, interface, domain, rate_hz=RATE_HZ, max_speed=LINK_SPEED):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {list(MODES)}")
        J = sdk.joints
        self.merai, self.mode, self.want = sdk.merai, mode, MODES[mode]
        self.joints = list(J.JOINTS)                           # the 17 the SDK drives
        self.arm_joints = [f"{arm}_{p}_joint" for p in J.ARM_ORDER]
        self.idx = np.array([self.joints.index(n) for n in self.arm_joints])
        self.lo = np.array([J.LIMITS[n][0] for n in self.joints])
        self.hi = np.array([J.LIMITS[n][1] for n in self.joints])
        self.home = np.array([J.HOME[n] for n in self.joints])
        self.kp_full = np.array([J.KP[n] for n in self.joints])
        self.kd_full = np.array([J.KD[n] for n in self.joints])
        self.kp_damp, self.kd_damp = self.kp_full.copy(), self.kd_full.copy()
        for i, n in enumerate(self.joints):
            for key, (kp, kd) in _DAMP.items():
                if key in n:
                    self.kp_damp[i], self.kd_damp[i] = kp, kd
        self.speed = np.array([min(max_speed, J.SPEED.get(n, max_speed)) for n in self.joints])
        self.dt = 1.0 / rate_hz
        self.robot = self.merai.Robot(interface, domain_id=domain, low_rate=True)
        self._lock = threading.Lock()
        self._cmd = self._goal = None
        self._traj = None                                      # (t0, duration, start, goal)
        self._tau = np.zeros(len(self.joints))
        self._stiff, self._stiff_goal, self._ramp_s = 0.0, 1.0, GAIN_RAMP_S
        self._stop = threading.Event()
        self._thread = None
        self._released = False
        self.live = False             # commands are being sent (walk: the robot is in WALK_TELEOP)
        self.resyncs = 0              # times the command was put back on the measured pose
        self.error = None
        self.sent = 0
        self.clipped = 0
        self.torque = {}

    # ---- state ----------------------------------------------------------------------------
    def read(self, max_age=STATE_MAX_AGE):
        """Measured {joint: rad} for all 31 joints, or None when the newest state is too old."""
        try:
            js = self.robot.joint_state(max_age=max_age)
        except self.merai.StaleDataError:
            return None
        self.torque = dict(zip(self.merai.JOINT_NAMES, map(float, js.torque)))    # as measured by the drives, N.m
        return dict(zip(self.merai.JOINT_NAMES, map(float, js.position)))

    def mode_name(self):
        try:
            return self.robot.mode(max_age=1.0).name
        except self.merai.StaleDataError:
            return "?"

    def command(self):
        """The arm position being sent right now, 7 values."""
        with self._lock:
            return self._cmd[self.idx].copy()

    def feedforward(self):
        """The arm feed-forward torque being sent right now, N.m."""
        with self._lock:
            return self._stiff * self._tau[self.idx] if self.mode == "debug" else np.zeros(len(self.idx))

    def kp(self):
        """The arm position gains in force right now."""
        with self._lock:
            s = self._stiff if self.mode == "debug" else 1.0
        return (self.kp_damp + s * (self.kp_full - self.kp_damp))[self.idx]

    @property
    def stiff(self):
        """debug: the gain ramp has finished and the arm is held at the full gains."""
        with self._lock:
            return self.mode != "debug" or self._stiff >= 1.0

    @property
    def moving(self):
        with self._lock:
            return self._traj is not None

    def check(self):
        if self.error:
            raise RuntimeError(self.error)

    # ---- lifecycle ------------------------------------------------------------------------
    def start(self):
        """Take the arm: it holds the pose it is measured in. Refuses a robot in another mode."""
        r = self.robot
        r.connect(timeout=5.0)
        try:
            now = first(self.merai, lambda: r.mode(max_age=1.0), "mode").name
            if now != self.want:
                hint = ("hang the robot on the crane, then: python3 tools/mode.py debug" if self.mode == "debug"
                        else "on the pad: LB+B (READY), then LB + D-pad right")
                raise RuntimeError(f"the robot is in {now}; --real {self.mode} needs {self.want} ({hint})")
            js = first(self.merai, lambda: r.joint_state(max_age=0.5), "joint state")
            q = dict(zip(self.merai.JOINT_NAMES, map(float, js.position)))
            q17 = np.array([q[n] for n in self.joints])
            out = [n for n, v, lo, hi in zip(self.joints, q17, self.lo, self.hi) if not lo <= v <= hi]
            if out:
                raise RuntimeError("outside the limits the SDK accepts, so they cannot be held where they are: "
                                   + ", ".join(out) + ". Move them inside by hand first.")
            r.acquire_authority(CLIENT)
        except Exception:
            r.close()
            raise
        with self._lock:
            self._cmd, self._goal = q17.copy(), q17.copy()
            self._stiff, self._stiff_goal, self._ramp_s = 0.0, 1.0, GAIN_RAMP_S
        self.live = True
        self._thread = threading.Thread(target=self._loop, name="hv1v2_arm", daemon=True)
        self._thread.start()

    def release(self, ramp_s=RELEASE_S):
        """Stop sending and give the arm back.

        debug: the gains go down to the robot's DAMPING values over ramp_s, then the robot is put
        in DAMPING (shoulders and elbows damped, wrists held). walk: the stream just stops; the
        policy keeps or brings the arms home."""
        if self._released:
            return
        self._released = True
        r = self.robot
        try:
            alive = self._thread is not None and self._thread.is_alive() and self.error is None
            if alive and self.mode == "debug" and ramp_s > 0:
                with self._lock:
                    self._traj, self._goal = None, self._cmd.copy()
                    self._stiff_goal, self._ramp_s = 0.0, ramp_s
                end = time.monotonic() + ramp_s + 1.0
                while time.monotonic() < end and self.error is None:
                    with self._lock:
                        if self._stiff <= 0.0:
                            break
                    time.sleep(0.01)
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=2.0)
            if self.mode == "debug" and self.error is None and self._thread is not None:
                # DAMPING first, then the authority: the joints are never without an owner.
                try:
                    if r.mode(max_age=1.0).name == "DEBUG":
                        r.set_mode(self.merai.Mode.DAMPING)
                except Exception as exc:                       # still give the authority back
                    print(f"\n[arm] could not switch to DAMPING: {exc}", file=sys.stderr)
            try:
                if r.holds_authority:
                    r.release_authority()
            except Exception as exc:
                print(f"\n[arm] could not release the authority: {exc}", file=sys.stderr)
        finally:
            self.live = False
            time.sleep(0.05)
            r.close()

    # ---- commands -------------------------------------------------------------------------
    def set_target(self, q_arm):
        """Go to this arm pose now, at up to the speed cap. Ends a timed move."""
        q_arm = np.asarray(q_arm, float)
        q = np.clip(q_arm, self.lo[self.idx], self.hi[self.idx])
        if not np.all(np.isfinite(q_arm)):
            return
        if np.any(q != q_arm):
            self.clipped += 1
        with self._lock:
            self._traj = None
            self._goal[self.idx] = q

    def set_feedforward(self, tau_arm):
        """Feed-forward torque for the arm, N.m, clamped. Sent in debug mode only."""
        tau = np.asarray(tau_arm, float)
        if not np.all(np.isfinite(tau)):
            return
        with self._lock:
            self._tau[self.idx] = np.clip(tau, -TAU_MAX, TAU_MAX)

    def move_to(self, q_arm, peak_speed=PARK_SPEED):
        """Smooth timed move of the arm (minimum jerk); returns the time it will take."""
        with self._lock:
            start, goal = self._cmd.copy(), self._cmd.copy()
            goal[self.idx] = np.clip(np.asarray(q_arm, float), self.lo[self.idx], self.hi[self.idx])
            # minimum jerk peaks at 1.875 x the average speed
            duration = max(MIN_MOVE_S, 1.875 * float(np.abs(goal - start).max()) / peak_speed)
            self._traj, self._goal = (time.monotonic(), duration, start, goal), goal
        return duration

    def halt(self):
        """Stop where the command is."""
        with self._lock:
            self._traj, self._goal = None, self._cmd.copy()

    # ---- the sender thread ----------------------------------------------------------------
    def _resync(self):
        q = self.read(max_age=0.5)
        if q is None:
            raise RuntimeError("no fresh joint state from the robot")
        q17 = np.array([q[n] for n in self.joints])
        with self._lock:
            self._cmd, self._goal, self._traj = q17.copy(), q17.copy(), None
        self.resyncs += 1

    def _step(self):
        with self._lock:
            if self._traj is not None:
                t0, duration, start, goal = self._traj
                s = _minjerk((time.monotonic() - t0) / duration)
                self._cmd = start + s * (goal - start)
                if s >= 1.0:
                    self._traj = None
            else:
                step = self.speed * self.dt
                self._cmd = self._cmd + np.clip(self._goal - self._cmd, -step, step)
            d = self.dt / max(self._ramp_s, self.dt)
            self._stiff = min(1.0, max(0.0, self._stiff + min(d, max(-d, self._stiff_goal - self._stiff))))
            cmd, s = np.clip(self._cmd, self.lo, self.hi), self._stiff
            tau = s * self._tau
        pos = {n: float(v) for n, v in zip(self.joints, cmd)}
        if self.mode == "walk":
            try:
                self.robot.send_upper_body(pos)
            except self.merai.WrongModeError:
                self.live = False                              # the mode just changed; the next check says how
                return
        else:
            kp = self.kp_damp + s * (self.kp_full - self.kp_damp)
            kd = self.kd_damp + s * (self.kd_full - self.kd_damp)
            self.robot.send_joint_command(
                pos, torques={n: float(v) for n, v in zip(self.joints, tau)},
                kp={n: float(v) for n, v in zip(self.joints, kp)},
                kd={n: float(v) for n, v in zip(self.joints, kd)}, weight=1.0)
        self.sent += 1

    def _loop(self):
        tick, next_t = 0, time.perf_counter()
        try:
            while not self._stop.is_set():
                if tick % 10 == 0:
                    now = self.robot.mode(max_age=1.0).name
                    if now != self.want:
                        if self.mode == "debug" or now != "WALK_DECOUPLED":
                            raise RuntimeError(f"the robot left {self.want} (now {now}); stopped sending")
                        self.live = False                      # paused: the policy holds the arms home
                    elif not self.live:
                        self._resync()                         # the policy moved the arms meanwhile
                        self.live = True
                    if not self.robot.holds_authority:
                        raise RuntimeError("command authority lost; stopped sending")
                if self.live:
                    self._step()
                tick += 1
                next_t += self.dt
                delay = next_t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_t = time.perf_counter()
        except Exception as exc:                               # surfaced through check()
            self.live = False
            self.error = f"{type(exc).__name__}: {exc}" if not isinstance(exc, RuntimeError) else str(exc)
