#!/usr/bin/env python3
"""
Teleop + visual servoing for the HV1V2 -- TIBIAL BASE PLATE, PICK *AND* PLACE,
in MuJoCo WITH PHYSICS, or on the real robot.
-----------------------------------------------------------------------------
    ~/miniforge3/envs/tv/bin/python hv1v2/tibial_base_plate_pick_place_VS.py
    ~/miniforge3/envs/tv/bin/python hv1v2/tibial_base_plate_pick_place_VS.py --hand-view
    ~/miniforge3/envs/tv/bin/python hv1v2/tibial_base_plate_pick_place_VS.py --selftest

THE REAL ROBOT (merai SDK; Python 3.12, hence the other interpreter)
    export MERAI_DOMAIN_ID=33  MERAI_INTERFACE=wlp0s20f3
    ~/hv1v2-venv/bin/python hv1v2/tibial_base_plate_pick_place_VS.py --real debug --check-real
    ~/hv1v2-venv/bin/python hv1v2/tibial_base_plate_pick_place_VS.py --real debug

  the robot    taken and given back exactly as hv1v2/keyboard_teleop.py --real does
               (its RealRobot: look, ask, hold, READY ... READY, release). RealPlant
               below puts that arm behind the calls this loop makes on the simulated
               one, so the pick, the place and the push guard are the same code.
  the poses    third_party/FoundationPose/fp_realsense_tibial_plate_fixture.py, on
               the wrist D405 plugged into this machine, ZMQ port 5555 (FixtureTracker
               below). A different runner on that port is refused, not servoed on.
  gravity      debug mode: the arm's weight with the Dex1, the mount and the D405,
               from this model, as feed-forward. walk mode takes positions only.
  the jaws     the Dex1 through the SDK's own client (merai_manip.Dex1), in the
               G1's units: closed to the G1's 73.4 mm, "gripped" judged by the G1's
               test. It needs the robot's dex1-1 service (sudo dex1/setup.sh on the
               board the gripper is plugged into); without it 'y' stops at the
               pre-grasp and 'f' cannot let go. What the jaws hold is let go 1 s
               after this program ends: the robot switches the motor off.
               hv1v2/check_real_vs.py runs the real path against the SDK's fake
               robot, its fake gripper and a stand-in tracker.

    'y'  PICK   -> the taught pre-grasp, then close on the plate
    'f'  PLACE  -> the stem into the fixture's hole, then release
    't'  stops whichever is running and hands the arm back to teleop
    teleop keys as in hv1v2/keyboard_teleop.py (w/s a/d q/e, z/x i/k j/l, v/b)

The scene is built by hv1v2/build_tibial_scene.py: the plate seated in its
fixture on a table. A run is: 'y' (pick it out of the fixture's grip), hold
'q' to lift the stem clear, 'f' (put it back in the hole).

THE SERVO IS THE G1's, NOT A COPY OF IT
teleop/tibial_base_plate_pick_place_VS.py is imported and its own functions and
constants are used: the PBVS law, the standoff and its gates, the place's
hover / descend / mouth / release phases, the damping at the stem tip, the
phase clocks, the grip test, the end-stop test. The taught goal is the G1's
too (data/teach/pregrasp_goal_tibial_plate.json): it is the plate's pose IN
THE CAMERA at the grasp, and this hand carries the same gripper, the same
mount and the same camera, so it means the same thing here. What this file
adds is the loop around them for this robot, and the three things a
simulation has to supply:

  THE ROBOT    hv1v2/sim/hv1v2_tibial_plant.xml, stepped by MuJoCo. The arm's
               joints follow the IK's command through joint servos, so the arm
               is never exactly where it was told to be; the hand, the plate,
               the fixture and the table touch through real contact.
  THE COMMAND  hv1v2/sim/hv1v2_tibial_ik.xml, the model mink solves on -- the
               same split the G1 has between what was commanded and what the
               arm reads. The servo and the push guard live on that difference.
  THE TRACKER  SimTracker stands in for fp_realsense_tibial_plate_fixture.py.
               It publishes the same message (the plate, its stem tip and the
               fixture's hole, all in the camera frame) computed from where
               the parts really are, at the tracker's rate, late by its
               latency and with noise -- because the G1's gains are damped FOR
               that delay, and a perfect tracker would be testing another
               loop. --perfect removes all three.

WHAT IS DIFFERENT FROM THE G1 FILE, AND WHY
  time         everything is timed on SIMULATED time, so a headless run that
               finishes in a third of the wall-clock time behaves identically.
  the jaws     close to --grasp-gap 60 mm, not 73.4. The plate is 72.0 mm
               across; the G1's 73.4 is in its own gripper model's units,
               where the real jaws stop at 75. Here 73.4 would not touch it.
               "Gripped" is still the G1's test: stopped, inside 67-76 mm.
  gravity      the arm's own weight is cancelled in the plant (what
               --gravity-comp does on the G1). The plate's 150 g is added to
               the feed-forward once the jaws are HOLDING it -- stopped, at a
               plate's width, for 0.3 s: the G1's test -- at the pose the
               tracker saw it gripped in, slewed in at 2 Nm/s, and taken out
               again when the jaws open. Without it the hand sags 5 mm under
               the plate; --no-plate-mass shows that. --no-gravity-comp drops
               both and shows the arm on its servos alone.
  left out     the reach estimate and the trial log. Neither moves the arm.

--selftest runs the whole cycle with no window and no keyboard and says, in
millimetres, how each step went and where the plate ended up.
"""
import argparse
import collections
import datetime
import importlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")      # the MuJoCo viewer segfaults on Wayland
os.environ.setdefault("MUJOCO_GL", "egl")                   # camera windows render off-screen

import mujoco
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# This folder FIRST: teleop/ has a keyboard_teleop.py and a build_teleop_scene.py of its own (the G1's),
# and the G1 servo below needs teleop/ on the path for its own imports.
for p in (str(ROOT / "third_party" / "FoundationPose"), str(ROOT / "teleop"), str(ROOT), str(HERE)):
    while p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import keyboard_teleop as KT                                 # this robot's teleop core and keys
import build_tibial_scene as scene
from teleop import goals
from teleop import hand_cam_mount as mount
try:
    import unitree_sdk2py  # noqa: F401
except ImportError:
    # The G1 file imports Unitree's SDK at its top, for its own robot. Nothing taken from it here
    # touches that SDK, and the Python 3.12 environment the merai SDK needs does not have it: stand
    # in for the one name it imports, with something that says so if it is ever used.
    import types

    class _NotOnThisRobot:
        def __init__(self, *a, **k):
            raise RuntimeError("Unitree's SDK is not used on the HV1V2")
    _name = "unitree_sdk2py.comm.motion_switcher.motion_switcher_client"
    for _i in range(1, len(_name.split(".")) + 1):
        sys.modules.setdefault(".".join(_name.split(".")[:_i]), types.ModuleType(".".join(_name.split(".")[:_i])))
    sys.modules[_name].MotionSwitcherClient = _NotOnThisRobot
VS = importlib.import_module("teleop.tibial_base_plate_pick_place_VS")   # the G1's servo

PLATE_PLY = ROOT / "perception" / "assets" / "tibial_plate_6.ply"
POCKET_NPZ = ROOT / "perception" / "assets" / "tibial_fixture_pocket.npz"
DEBUG_DIR = ROOT / "data" / "debug_vs"

T_TCP_CAM = mount.T_tcp_cam()            # exact here: this model's TCP is the one the mount is measured from
GRASP_GAP_MM = 60.0                      # the SIMULATION's jaws, see "the jaws" above; the robot uses the G1's 73.4
SPEED_SIM, SPEED_REAL = 0.03, 0.02       # held-key speed, m/s: this file's in simulation, the G1 file's on the robot
PUSH_ARM_S = 1.0                         # the push guard waits this long after the start, as on the G1
CAM_RANGE_M = (0.070, 0.600)             # the D405 gives no pose nearer or further than this
CAM_EDGE_PX = 20                         # ...or with the part's origin this close to the image edge
TRACKER_HZ, TRACKER_LATENCY_S = 20.0, 0.080      # the merged runner on the charger: 19-22 fps, 80 ms
TRACKER_NOISE_MM, TRACKER_NOISE_DEG = 0.15, 0.10
TRACKER_ADDRESS = "tcp://127.0.0.1:5555"         # where fp_realsense_tibial_plate_fixture.py publishes
STATE_LOST_S = 0.3                               # real robot: joint state older than this stops a servo

KEY_HELP = KT.KEY_HELP + """    y        PICK: servo to the taught pre-grasp and close on the plate
    f        PLACE: servo the held plate's stem into the fixture's hole, release
    t        stop the servo that is running; teleop is live again
"""

# The servo's own numbers, each one the G1 file's. Exposed as flags of the same name.
PARAMS = [
    ("standoff", VS.STANDOFF_M, "m the gripper waits behind the grasp"),
    ("standoff-up", VS.STANDOFF_UP_M, "m the standoff is raised above the grasp"),
    ("standoff-tol", VS.STANDOFF_TOL_M, "m from the standoff that counts as there"),
    ("gate-rot", VS.GATE_ROT_DEG, "deg of rotation error allowed into the insertion"),
    ("retreat-rot", VS.RETREAT_ROT_DEG, "deg of rotation error that abandons it"),
    ("standoff-timeout", VS.STANDOFF_TIMEOUT_S, "s of servoing without progress before giving up on the standoff"),
    ("insert-timeout", VS.INSERT_TIMEOUT_S, "s, the same for the insertion"),
    ("converge-pos", VS.CONVERGENCE_POS_M, "m from the grasp that counts as arrived"),
    ("near-dist", VS.VS_NEAR_M, "m from the goal inside which the twist is scaled"),
    ("near-gain", VS.VS_NEAR_GAIN, "...by this"),
    ("grasp-gap", None, f"mm the jaws are sent to on arriving: {GRASP_GAP_MM:g} in the simulation, "
                        f"{VS.GRASP_GAP_MM:g} on the robot (the G1's)"),
    ("hover", VS.HOVER_M, "m the stem tip waits above the hole's mouth"),
    ("insert-depth", VS.INSERT_DEPTH_M, "m into the hole before letting go (seated is 17 mm)"),
    ("descend-vel", VS.DESCEND_VEL, "m/s the depth goal walks down the hole's axis"),
    ("descend-v-max", VS.DESCEND_V_MAX, "m/s cap on the twist while descending"),
    ("descend-lead", VS.DESCEND_LEAD_M, "m the depth goal may run ahead of the stem"),
    ("place-gate-lat", VS.PLACE_GATE_LAT_M, "m off the hole's axis allowed at the hover"),
    ("place-gate-rot", VS.PLACE_GATE_ROT_DEG, "deg between the axes allowed at the hover"),
    ("place-gate-axial", VS.PLACE_GATE_AXIAL_M, "m from the hover height that counts as there"),
    ("place-retreat-lat", VS.PLACE_RETREAT_LAT_M, "m off-axis that sends a descent back to the hover"),
    ("place-retreat-rot", VS.PLACE_RETREAT_ROT_DEG, "deg, the same"),
    ("descend-lat-gain", VS.DESCEND_LAT_GAIN, "sideways authority at the stem tip while descending"),
    ("descend-rot-gain", VS.DESCEND_ROT_GAIN, "rotational authority while descending"),
    ("engage-margin", VS.ENGAGE_MARGIN_M, "m above the mouth from which the stem counts as engaged"),
    ("engage-lat-gain", VS.ENGAGE_LAT_GAIN, "sideways authority once engaged"),
    ("engage-rot-gain", VS.ENGAGE_ROT_GAIN, "rotational authority once engaged"),
    ("mouth-depth", VS.MOUTH_DEPTH_M, "m above the mouth where the descent stops to settle (0 = no stop)"),
    ("mouth-gate-lat", VS.MOUTH_GATE_LAT_M, "m off-axis allowed through the mouth"),
    ("mouth-gate-tilt", VS.MOUTH_GATE_TILT_DEG, "deg of tilt allowed through the mouth"),
    ("settle", VS.SETTLE_S, "s the mouth gate must hold"),
    ("settle-timeout", VS.SETTLE_TIMEOUT_S, "s at the mouth before re-aiming or going in"),
    ("jam-timeout", VS.JAM_TIMEOUT_S, "s without the stem advancing that counts as a jam"),
    ("jam-retries", VS.JAM_RETRIES, "lifts back to the mouth before giving up"),
    ("retry-nudge", VS.RETRY_NUDGE_M, "m of sideways nudge on each retry"),
    ("min-release-depth", VS.MIN_RELEASE_DEPTH_M, "m in from which a stalled stem counts as placed"),
    ("release-wait", VS.RELEASE_WAIT_S, "s for the jaws to open before backing off"),
    ("place-retreat", VS.PLACE_RETREAT_M, "m the hand backs off after releasing"),
    ("retreat-vel", VS.RETREAT_VEL, "m/s of that"),
    ("place-timeout", VS.PLACE_TIMEOUT_S, "s of hovering without progress before giving up"),
    ("stem-slip", VS.STEM_SLIP_MM, "mm the held plate may shift in the jaws during a place"),
    ("stem-alpha", VS.STEM_ALPHA, "EMA weight on the stem tip (it should not be moving)"),
]


def settle_defaults(args):
    """The two numbers that differ between the simulation and the robot, where no flag set them."""
    real = bool(getattr(args, "real", None))
    if args.grasp_gap is None:
        args.grasp_gap = VS.GRASP_GAP_MM if real else GRASP_GAP_MM
    if args.speed is None:
        args.speed = SPEED_REAL if real else SPEED_SIM
    return args


def pose(pos, mat):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(mat, float).reshape(3, 3), pos
    return T


# ==============================================================================
# THE ROBOT
# ==============================================================================
class Plant:
    """The physical robot and its world: MuJoCo, stepped. Read joints and poses from it, send joint targets to it."""

    has_gripper = True

    def trouble(self):
        """(what is wrong with the robot, did the arm move without us). Never, in a simulation."""
        return "", False

    def grip_event(self):
        """The loop has just issued a jaw command. Nothing to do here: ctrl follows grip_cmd every cycle."""

    def __init__(self, xml, control_dt, gravity_comp=True):
        m = self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, self.data, m.key("home").id)
        mujoco.mj_forward(m, self.data)
        self.substeps = int(round(control_dt / m.opt.timestep))
        if abs(self.substeps * m.opt.timestep - control_dt) > 1e-9 or self.substeps < 1:
            sys.exit(f"the control period ({control_dt*1000:.2f} ms) must be a whole number of physics steps "
                     f"({m.opt.timestep*1000:.2f} ms); change --rate")
        self.arm_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in scene.ARM])
        self.arm_dofadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in scene.ARM])
        self.arm_act = np.array([m.actuator(j.replace("right_", "").replace("_joint", "")).id for j in scene.ARM])
        self.finger_qadr = [m.jnt_qposadr[m.joint(j).id] for j in scene.FINGERS]
        self.finger_act = [m.actuator(f"finger_{k}").id for k in (1, 2)]
        self.cam = m.camera("hand_cam").id
        self.target_mocap = m.body("tcp_target").mocapid[0]
        if not gravity_comp:
            m.body_gravcomp[:] = 0.0

    @property
    def time(self):
        return float(self.data.time)

    def arm_q(self):
        return self.data.qpos[self.arm_qadr].copy()

    def arm_torque(self):
        return self.data.actuator_force[self.arm_act].copy()

    def grip_q(self):
        return float(self.data.qpos[self.finger_qadr[0]])

    def body_pose(self, name):
        b = self.data.body(name)
        return pose(b.xpos, b.xmat)

    def tcp_pose(self):
        s = self.data.site("right_tcp")
        return pose(s.xpos, s.xmat)

    def cam_pose(self):
        """The hand camera's optical frame (OpenCV) in the world."""
        return pose(self.data.cam_xpos[self.cam], self.data.cam_xmat[self.cam].reshape(3, 3) @ KT.R_MJ2CV)

    def command(self, q_arm, q_grip, tau_arm=None):
        """Joint targets for the servos, and a feed-forward torque added at the arm's joints (the
        tau term of a motor command; here it is only ever the held plate's weight, under 1 Nm)."""
        self.data.ctrl[self.arm_act] = q_arm
        self.data.ctrl[self.finger_act] = q_grip
        self.data.qfrc_applied[self.arm_dofadr] = 0.0 if tau_arm is None else tau_arm

    def step(self):
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)


class RealPlant:
    """
    The real arm, behind the same calls the loop makes on Plant. It rides on a KT.RealRobot that
    already holds the arm (hv1v2/keyboard_teleop.py: look, ask, take, READY), so taking the robot
    and giving it back are that file's, not written again here.

      time      the wall clock. Every timer in the servo runs on plant.time, so on the robot they
                run in real seconds.
      state     50 Hz from the robot, read once a cycle in step().
      command   the arm target goes to the sender thread, which sends it at 100 Hz whether or not
                this loop keeps up. The feed-forward is the arm's own weight (the Dex1, the mount
                and the D405 included) plus whatever the loop adds for a held plate; debug mode only.
      jaws      the Dex1 through robot.gripper (merai_arm.Gripper: the SDK's client, the G1's
                units), when its service runs on the robot. A jaw command is forwarded when the
                loop ISSUES one (grip_event), never every cycle: nothing may reach the gripper
                before the operator or a servo asks for it. Without a gripper grip_q() is the
                model's value, so nothing ever reads as "holding the plate".
    """

    @property
    def has_gripper(self):
        return self.robot.gripper is not None

    def grip_event(self):
        self._grip_pending = True

    def __init__(self, robot):
        self.robot, self.core, self.link = robot, robot.core, robot.link
        self.model, self.data, self.target_mocap = self.core.model, self.core.data, self.core.target_mocap
        self.t0 = self.next_tick = time.perf_counter()
        self.tau_plate = np.zeros(7)
        self._grip_pending = False
        self.resyncs = self.link.resyncs
        self.loop_hz, self._loop_n, self._loop_mark = 1.0 / self.core.dt, 0, self.t0

    @property
    def time(self):
        return time.perf_counter() - self.t0

    def arm_q(self):
        return self.robot.arm_q()

    def arm_torque(self):
        return np.array([self.link.torque.get(j, 0.0) for j in self.core.arm_joints])

    def grip_q(self):
        q = self.robot.jaw_q()
        return self.core.grip_q if q is None else q

    def tcp_pose(self):
        return self.core.measured(self.robot.q)[1]

    def command(self, q_arm, q_grip, tau_arm=None):
        if self.link.live:
            self.link.set_target(q_arm)
        self.tau_plate = np.zeros(7) if tau_arm is None else np.asarray(tau_arm, float)
        if self._grip_pending and self.robot.gripper is not None:
            self._grip_pending = False
            gripper, core = self.robot.gripper, self.core
            if q_grip <= core.grip_closed + 1e-6:
                gripper.close()                                # 'b': until something stops the jaws
            else:
                gripper.to_gap(core.jaw_gap_mm(q_grip))        # a gap in the G1's mm; past fully open is clipped

    def step(self):
        """Wait out the rest of the cycle, then read the robot and refresh the feed-forward."""
        self.next_tick += self.core.dt
        delay = self.next_tick - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            self.next_tick = time.perf_counter()
        self.robot.service(extra_tau=self.tau_plate)          # raises if the sender has stopped
        self.robot.draw()
        self._loop_n += 1                                     # the loop's real rate, once a second
        now = time.perf_counter()
        if now - self._loop_mark >= 1.0:
            self.loop_hz, self._loop_n, self._loop_mark = self._loop_n / (now - self._loop_mark), 0, now

    def trouble(self):
        robot, link = self.robot, self.link
        if robot.stale_since is not None and time.perf_counter() - robot.stale_since > STATE_LOST_S:
            return f"no joint state from the robot for {time.perf_counter() - robot.stale_since:.1f} s", False
        if not link.live:
            return f"the robot is in {link.mode_name()}: paused, its policy holds the arms", True
        if link.resyncs != self.resyncs:
            self.resyncs = link.resyncs
            return "", True                                   # back in WALK_TELEOP: carry on from where the arm is
        return "", False


# ==============================================================================
# THE HELD PLATE'S WEIGHT
# ==============================================================================
class PlateFeedForward:
    """
    The joint torque that carries the plate, for the controller to add once the jaws hold it.

    It is the CONTROLLER's estimate, so it is worked out on the IK model, not read from the plant:
    the plate's mass at its centre of mass, where the tracker saw the plate sitting in the jaws at
    the moment they closed (teleop/payload_model.py's rule on the G1 -- where the plate ends up is
    only known after the pick), carried by the arm at its MEASURED joint angles. For a weight w at
    a point p rigid with the hand, the torque is J_p(q)^T (-w).
    """

    def __init__(self, core, mass, com_plate):
        self.core, self.mass, self.com = core, float(mass), np.r_[np.asarray(com_plate, float), 1.0]
        self.data = mujoco.MjData(core.model)
        self.body = core.model.body("right_dex1_base_link").id
        self.dofadr = np.array([core.model.jnt_dofadr[core.model.joint(j).id] for j in core.arm_joints])
        self.T_dex1_cam = mount.hand_cam_T_dex1()           # this model's Dex1 frame is the one it is measured in
        self.T_dex1_plate = self.T_dex1_cam @ goals.load_goal(VS.OBJECT)   # until a grip says otherwise
        self.held = False

    def set_plate_pose(self, T_cam_obj):
        """Latch where the plate actually ended up in the jaws."""
        self.T_dex1_plate = self.T_dex1_cam @ np.asarray(T_cam_obj, float)

    def tau(self, q_arm_measured):
        """Nm for the seven arm joints; zero while nothing is held."""
        if not self.held:
            return np.zeros(7)
        m, d = self.core.model, self.data
        d.qpos[:] = self.core.cfg.q
        d.qpos[self.core.arm_qadr] = q_arm_measured
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        point = (pose(d.xpos[self.body], d.xmat[self.body]) @ self.T_dex1_plate @ self.com)[:3]
        jacp = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jacp, None, point, self.body)
        return jacp[:, self.dofadr].T @ (-self.mass * np.asarray(m.opt.gravity, float))


# ==============================================================================
# THE TRACKER
# ==============================================================================
class SimTracker:
    """
    What fp_realsense_tibial_plate_fixture.py publishes, from the plant's truth:

        msg["T_cam_obj"]             the plate (the frame the goal was taught in)
        msg["T_cam_stem_tip"]        the tip of its stem
        msg["fixture"]["T_cam_obj"]  the fixture's hole

    A message is a look taken `latency` ago and delivered now, `hz` times a
    second, each pose jittered by the noise. A part is valid while its origin
    is inside the image and the camera's range; there is no occlusion model.
    """

    def __init__(self, plant, hz, latency, noise_mm, noise_deg, seed=0):
        self.plant, self.period, self.latency = plant, 1.0 / hz, latency
        self.noise_m, self.noise_rad = noise_mm / 1000.0, np.radians(noise_deg)
        self.rng = np.random.default_rng(seed)
        self.history = collections.deque()
        self.next_s, self.seq = 0.0, 0
        import fp_realsense_tibial_plate as PL            # the tracker's own definition of the stem tip
        self.T_plate_stem, _ = PL.stem_tip_frame(trimesh.load(str(PLATE_PLY), force="mesh"))
        self.T_fix_hole = np.asarray(np.load(POCKET_NPZ)["T_hole"], float)
        m = plant.model
        self.f = (scene.CAM_H / 2) / np.tan(np.radians(m.cam_fovy[plant.cam]) / 2)

    def _seen(self, T_cam_obj):
        p = T_cam_obj[:3, 3]
        if not CAM_RANGE_M[0] <= p[2] <= CAM_RANGE_M[1]:
            return f"{p[2]*1000:.0f} mm from the camera, outside {CAM_RANGE_M[0]*1000:.0f}-{CAM_RANGE_M[1]*1000:.0f}"
        u, v = self.f * p[0] / p[2] + scene.CAM_W / 2, self.f * p[1] / p[2] + scene.CAM_H / 2
        if not (CAM_EDGE_PX <= u < scene.CAM_W - CAM_EDGE_PX and CAM_EDGE_PX <= v < scene.CAM_H - CAM_EDGE_PX):
            return f"out of the image (at {u:.0f}, {v:.0f} px)"
        return ""

    def _jitter(self, T):
        if self.noise_m == 0.0 and self.noise_rad == 0.0:
            return T
        out = T @ VS.se3_exp(np.r_[np.zeros(3), self.rng.normal(0.0, self.noise_rad, 3)])
        out[:3, 3] += self.rng.normal(0.0, self.noise_m, 3)
        return out

    def poll(self):
        """Call once per control cycle. Returns a new message, or None between frames."""
        now = self.plant.time
        self.history.append((now, self.plant.cam_pose(), self.plant.body_pose("tibial_plate"),
                             self.plant.body_pose("fixture")))
        while len(self.history) > 1 and self.history[1][0] <= now - self.latency:
            self.history.popleft()
        if now < self.next_s or self.history[0][0] > now - self.latency + 1e-9:
            return None
        self.next_s = now + self.period
        self.seq += 1
        t, T_w_cam, T_w_plate, T_w_fix = self.history[0]
        T_cam_w = np.linalg.inv(T_w_cam)
        T_plate = self._jitter(T_cam_w @ T_w_plate)
        T_hole = self._jitter(T_cam_w @ T_w_fix @ self.T_fix_hole)
        why_p, why_h = self._seen(T_plate), self._seen(T_hole)
        return {"seq": self.seq, "t_capture": t, "snapped": False, "quality": 1.0,
                "valid": not why_p, "reason": "plate " + why_p if why_p else "",
                "T_cam_obj": T_plate.tolist(), "T_cam_stem_tip": (T_plate @ self.T_plate_stem).tolist(),
                "fixture": {"valid": not why_h, "reason": "hole " + why_h if why_h else "",
                            "T_cam_obj": T_hole.tolist()}}


class FixtureTracker:
    """
    third_party/FoundationPose/fp_realsense_tibial_plate_fixture.py, live: the wrist D405, the
    plate, its stem tip and the fixture's hole in one message per frame, ZMQ PUB on port 5555.

    Only the newest message is kept (the G1 file's rule). A publisher on that port that is NOT that
    runner -- the cube's, the plate-only one -- is refused rather than servoed on: its message is
    turned into "nothing valid", with the reason, so 'y' and 'f' wait instead of chasing the wrong
    part. That runner is known by what it alone sends: target "tibial_plate" together with a
    "fixture" block whose frame is "hole".
    """

    def __init__(self, address=TRACKER_ADDRESS):
        import zmq
        self.zmq, self.address = zmq, address
        self.sock = zmq.Context.instance().socket(zmq.SUB)
        self.sock.setsockopt(zmq.CONFLATE, 1)                 # before connect, or it has no effect
        self.sock.setsockopt_string(zmq.SUBSCRIBE, "")
        self.sock.connect(address)
        self.count, self.lag_s, self.last_wall, self.wrong = 0, None, None, ""

    def poll(self):
        msg = None
        while True:
            try:
                msg = self.sock.recv_json(flags=self.zmq.NOBLOCK)
            except self.zmq.Again:
                break
        if msg is None:
            return None
        self.count += 1
        self.last_wall = time.time()
        fx = msg.get("fixture")
        if msg.get("target") != "tibial_plate" or not isinstance(fx, dict) or fx.get("frame") != "hole":
            self.wrong = (f"the publisher on {self.address} is not fp_realsense_tibial_plate_fixture.py "
                          f"(target {msg.get('target')!r}, {'no' if not isinstance(fx, dict) else 'a'} fixture block)")
            return {"seq": msg.get("seq"), "t_capture": msg.get("t_capture"), "valid": False, "reason": self.wrong,
                    "fixture": {"valid": False, "reason": self.wrong}}
        self.wrong = ""
        if msg.get("t_capture") is not None:
            self.lag_s = time.time() - float(msg["t_capture"])
        return msg

    def listen(self, seconds=1.5):
        """Before the arm is taken: is the runner publishing, and what does it see?"""
        end, last = time.time() + seconds, None
        while time.time() < end:
            last = self.poll() or last
            time.sleep(0.02)
        if last is None:
            return (f"NOTHING is being published on {self.address}. Teleop will work; 'y' and 'f' will wait.\n"
                    "  Start third_party/FoundationPose/fp_realsense_tibial_plate_fixture.py (the wrist D405 is on this machine).")
        if self.wrong:
            return self.wrong + ". 'y' and 'f' will wait."
        fx = last["fixture"]
        return (f"fp_realsense_tibial_plate_fixture.py on {self.address}: "
                f"plate {'in view' if last.get('valid') else 'NOT in view (' + str(last.get('reason'))[:50] + ')'}, "
                f"hole {'in view' if fx.get('valid') else 'NOT in view (' + str(fx.get('reason'))[:50] + ')'}"
                + ("" if self.lag_s is None else f", {self.lag_s*1000:.0f} ms from capture to here"))


# ==============================================================================
# THE LOOP
# ==============================================================================
class Session:
    """One control cycle at a time: step(taps, held, commands). The interactive loop and --selftest both drive it."""

    def __init__(self, args, log=True, quiet=False, robot=None, tracker=None):
        self.args, self.quiet = settle_defaults(args), quiet
        self.real = robot is not None
        if self.real:
            # The real robot: a KT.RealRobot that already holds the arm, and the live tracker.
            self.core, self.plant, self.tracker = robot.core, RealPlant(robot), tracker
        else:
            self.core = KT.TeleopCore(xml=scene.OUT_IK, arm="right", rate_hz=args.rate, lin_speed=args.speed,
                                      upper_arm_clear=args.upper_arm_clear, avoid_table=False)
            # plant_xml: a variant of the plant with something added to the world (the approach runner's --prop)
            self.plant = Plant(getattr(args, "plant_xml", None) or scene.OUT_PLANT, self.core.dt,
                               gravity_comp=not args.no_gravity_comp)
            if args.perfect:
                hz, latency, n_mm, n_deg = args.rate, 0.0, 0.0, 0.0
            else:
                hz, latency, n_mm, n_deg = args.tracker_hz, args.tracker_latency, args.tracker_noise_mm, args.tracker_noise_deg
            self.tracker = SimTracker(self.plant, hz, latency, n_mm, n_deg, seed=args.seed)
        self.trouble_said, self.grip_note, self.slow_said_s = "", True, -np.inf

        self.T_cam_obj_star = goals.load_goal(VS.OBJECT)
        self.Ad_tcp_cam = VS.adjoint_se3(T_TCP_CAM)
        self.T_CAM_TCP = np.linalg.inv(T_TCP_CAM)
        self.T_goal_standoff = VS.offset_goal(VS.standoff_goal(self.T_cam_obj_star, args.standoff),
                                              -args.standoff_up, 2)
        self.push_limit = np.radians(args.push_limit if args.push_limit is not None else
                                     (VS.PUSH_LIMIT_NO_FF_DEG if args.no_gravity_comp else VS.PUSH_LIMIT_DEG))

        # the plate's weight, in the feed-forward while the jaws hold it
        self.ff = None
        if not (args.no_gravity_comp or args.no_plate_mass):
            self.ff = PlateFeedForward(self.core, scene.PLATE_MASS, scene.plate_inertia()[0])
        self.tau_applied = np.zeros(7)
        self.grip_state_since, self.grip_state_seen, self.grip_gap_ref = 0.0, False, 0.0
        self.last_msg_s = None

        self.mode = "TELEOP"
        self.grip_cmd = self.core.grip_open
        self.V_cam_cmd = np.zeros(6)
        self.last_msg = None
        self.events = []                       # (sim time, text): every line a servo printed about itself
        self.next_status = 0.0
        self.push_since = None
        self.n_recorded = 0
        # pick
        self.vs_phase, self.phase_since = "STANDOFF", 0.0
        self.T_filtered, self.last_valid_s, self.converged_since = None, None, None
        self.vs_clock, self.hover_clock = VS.PhaseClock(), VS.PhaseClock()
        self.grasp_ref_mm, self.grasp_since = 0.0, None
        self.vs_reason = ""
        self.pick = {}                          # the last pick's error at the grasp, for the status line and the test
        # place
        self.place_phase, self.place_since = "HOVER", 0.0
        self.T_stem_f = self.T_stem_latch = self.T_hole_f = None
        self.last_hole_s, self.depth_cmd, self.place_geo = None, 0.0, None
        self.depth_best, self.depth_stall_s, self.stem_slip_mm = -np.inf, 0.0, 0.0
        self.mouth_done, self.settle_since = False, 0.0
        self.jam_tries, self.nudge = 0, np.zeros(2)
        self.retreat_since, self.release_at = None, 0.0
        self.z_hole_retreat, self.T_tcp_retreat0 = None, None
        self.place_reason = ""

        self.log_path = None
        if log:
            DEBUG_DIR.mkdir(parents=True, exist_ok=True)
            self.log_path = DEBUG_DIR / (f"hv1v2_{'real_' if self.real else ''}vs_telemetry_"
                                         f"{datetime.datetime.now():%Y%m%d_%H%M%S}.jsonl")

    # --- output -----------------------------------------------------------------
    def say(self, text):
        self.events.append((self.plant.time, text))
        if not self.quiet:
            print(f"\n{text}")

    def status(self, line):
        if not self.quiet and self.plant.time >= self.next_status:
            self.next_status = self.plant.time + 0.2
            print("\r" + line, end="", flush=True)

    def log(self, rec):
        if self.log_path is not None:
            rec = {"timestamp": time.time(), "sim_time": self.plant.time, **rec}
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

    def jaw_gap_mm(self):
        return self.core.jaw_gap_mm(self.plant.grip_q())

    def arm_error(self):
        """Measured minus commanded, per arm joint (rad)."""
        return self.plant.arm_q() - self.core.arm_q()

    def common_log(self):
        err = self.arm_error()
        ik_mm, ik_deg = self.core.tracking_error()
        return {"ik_failures": int(self.core.ik_failures), "ik_track_mm": ik_mm * 1000.0, "ik_track_deg": ik_deg,
                "arm_cmd_err_rad": float(np.abs(err).max()), "arm_cmd_err_each": err.tolist(),
                "arm_margin_rad": self.core.arm_limit_margin(), "arm_q_measured": self.plant.arm_q().tolist(),
                "arm_q_cmd": self.core.arm_q().tolist(), "arm_torque_nm": self.plant.arm_torque().tolist(),
                "jaw_gap_mm": self.jaw_gap_mm(), "ff_plate_held": None if self.ff is None else bool(self.ff.held),
                "ff_tau_applied": self.tau_applied.tolist()}

    # --- the gripper --------------------------------------------------------------
    def set_grip(self, q):
        """Every jaw command goes through here, so the real gripper hears of it once, when it is issued."""
        self.grip_cmd = float(q)
        self.plant.grip_event()

    def grip_to_gap(self, gap_mm):
        self.set_grip(np.clip((gap_mm - self.core.gap0_mm) / self.core.gap_per_q,
                              self.core.grip_closed, self.core.grip_open))

    def grip_closed_on_plate(self, gap_mm):
        """Put the plate's weight into the feed-forward, at the pose it actually ended up in."""
        if self.ff is None:
            return
        m = self.last_msg
        fresh = (m is not None and m.get("valid") and self.last_msg_s is not None
                 and self.plant.time - self.last_msg_s < VS.POSE_TIMEOUT)
        if fresh:
            self.ff.set_plate_pose(np.array(m["T_cam_obj"]))
            self.say(f"[ff] plate mass added at the pose it was gripped in, jaws {gap_mm:.0f} mm "
                     f"(tracker seq {m.get('seq')})")
        else:
            self.say("[ff] plate mass added, but NO live pose to place it at -- using wherever it was last put. "
                     "Re-grip in view of the tracker for the right lever arm.")
        self.ff.held = True

    def grip_opened(self):
        if self.ff is not None and self.ff.held:
            self.ff.held = False
            self.say("[ff] plate mass removed")

    def follow_grip(self):
        """
        Keep "holding the plate" tied to what the JAWS read, not to which key was last pressed: in
        the band where they can only be on something plate-sized, AND stopped, for GRIP_DEBOUNCE_S.
        Jaws travelling shut pass through that width in a fraction of a second; jaws holding sit there.
        """
        if self.ff is None:
            return
        now_s, gap = self.plant.time, self.jaw_gap_mm()
        seen, self.grip_gap_ref = VS.jaws_on_plate(gap, self.grip_gap_ref)
        if seen != self.grip_state_seen:
            self.grip_state_seen, self.grip_state_since = seen, now_s
        if now_s - self.grip_state_since < VS.GRIP_DEBOUNCE_S or seen == self.ff.held:
            return
        if seen:
            self.grip_closed_on_plate(gap)
        else:
            self.grip_opened()

    # --- handing the arm back to teleop -------------------------------------------
    def finish_vs(self, text):
        self.log({"mode": "pick", "event": "end", "outcome": text, "phase_at_exit": self.vs_phase, **self.pick,
                  **self.common_log()})
        self.mode, self.V_cam_cmd = "TELEOP", np.zeros(6)
        self.vs_phase, self.T_filtered, self.last_valid_s, self.converged_since = "STANDOFF", None, None, None
        self.core.anchor()            # teleop target <- where the command is now
        self.core.reset_posture()     # and stop the IK pulling back to an old posture
        self.say(text)
        if not self.quiet:
            print("      TELEOP is live again: 'q' lifts the plate out, then 'f' places it.  'y' pick   't' stop")

    def finish_place(self, text):
        geo = self.place_geo or {}
        self.log({"mode": "place", "event": "end", "outcome": text, "phase_at_exit": self.place_phase,
                  "depth_mm": None if not geo else geo["depth_m"] * 1000.0,
                  "lateral_mm": None if not geo else geo["lateral_m"] * 1000.0,
                  "tilt_deg": geo.get("tilt_deg"), "stem_slip_mm": self.stem_slip_mm, **self.common_log()})
        self.mode, self.V_cam_cmd = "TELEOP", np.zeros(6)
        self.place_phase = "HOVER"
        self.core.anchor()
        self.core.reset_posture()
        self.say(text)
        if not self.quiet:
            print("      TELEOP is live again.  'y' pick   'f' place   't' stop")

    def resync_arm(self):
        """Move the COMMAND onto the arm, so that what is sent next holds it where it is."""
        qpos = self.core.cfg.q.copy()
        qpos[self.core.arm_qadr] = self.plant.arm_q()
        self.core.cfg.update(qpos)
        self.core.anchor()
        self.core.reset_posture()

    # --- keys ---------------------------------------------------------------------
    def start_pick(self):
        now_s = self.plant.time
        self.say(">>> ACTIVATING VISUAL SERVOING: pick <<<")
        self.mode = "VS"
        self.T_filtered, self.last_valid_s = None, None
        self.V_cam_cmd = np.zeros(6)
        self.vs_phase, self.phase_since = "STANDOFF", now_s     # always re-enter through the standoff
        self.vs_clock.start(now_s)
        self.converged_since, self.pick = None, {}

    def start_place(self):
        a, now_s = self.args, self.plant.time
        self.say(">>> ACTIVATING PLACE (stem -> fixture hole) <<<")
        self.mode, self.place_phase, self.place_since = "PLACE", "HOVER", now_s
        self.T_stem_f = self.T_stem_latch = self.T_hole_f = None
        self.last_hole_s, self.depth_cmd, self.place_geo = None, 0.0, None
        self.depth_best, self.stem_slip_mm = -np.inf, 0.0
        self.mouth_done = a.mouth_depth <= 0.0
        self.settle_since, self.jam_tries, self.nudge = 0.0, 0, np.zeros(2)
        self.retreat_since = None
        self.V_cam_cmd = np.zeros(6)
        self.hover_clock.start(now_s)
        gap = self.jaw_gap_mm()
        if not self.plant.has_gripper:
            self.say("[PLACE] no Dex1 is connected: the jaws can neither be read nor opened. "
                     "Everything below assumes the plate is rigid in them, and the release at the end does nothing.")
        elif gap > VS.PLACE_OPEN_WARN_MM:
            self.say(f"[PLACE] the jaws read {gap:.0f} mm open -- is the plate actually held? Everything below "
                     f"assumes it is rigid in the gripper.")

    def handle_key(self, c):
        if c == "[":
            self.core.change_speed(0.5)
        elif c == "]":
            self.core.change_speed(2.0)
        elif c in ("v", "b") and not self.plant.has_gripper:
            if self.grip_note:
                self.grip_note = False
                self.say("no Dex1 is connected (see the line printed at the start); v / b do nothing")
        elif c == "v":
            self.set_grip(self.core.grip_open)
            self.grip_opened()
        elif c == "b":
            self.set_grip(self.core.grip_closed)
        elif c == "h":
            self.core.anchor()
        elif c == "p":
            print("\n" + np.array2string(np.linalg.inv(self.core.pelvis_pose()) @ self.core.tcp_pose(),
                                         precision=4, suppress_small=True))
        elif c == "r":
            self.record()
        elif c == "y":
            if self.mode == "PLACE":
                self.say("[VS] the place is still running -- 't' first.")
            elif self.mode != "VS":
                self.start_pick()
        elif c == "f":
            if self.mode == "VS":
                self.say("[PLACE] the pick is still running -- 't' first, grip, then 'f'.")
            elif self.mode != "PLACE":
                self.start_place()
        elif c == "t":
            if self.mode == "VS":
                self.finish_vs(">>> VISUAL SERVOING STOPPED BY OPERATOR <<<")
            elif self.mode == "PLACE":
                self.finish_place(">>> PLACE STOPPED BY OPERATOR <<<")

    def record(self):
        kind = f"real-{self.args.real}" if self.real else "sim"
        path = KT.TEACH_DIR / f"hv1v2_tibial_{'real' if self.real else 'sim'}_{datetime.date.today():%Y%m%d}.jsonl"
        m = self.last_msg or {}
        rec = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "robot": "HV1V2", "mode": kind,
               "T_pelvis_tcp_cmd": (np.linalg.inv(self.core.pelvis_pose()) @ self.core.tcp_pose()).tolist(),
               "T_world_tcp_measured": self.plant.tcp_pose().tolist(), "arm_q_measured": self.plant.arm_q().tolist(),
               "gripper_gap_mm": self.jaw_gap_mm(), "plate_valid": bool(m.get("valid")),
               "T_cam_obj": m.get("T_cam_obj") if m.get("valid") else None}
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        self.n_recorded += 1
        print(f"\n[recorded #{self.n_recorded}] -> {path}")

    # --- PICK ---------------------------------------------------------------------
    def step_pick(self, msg):
        a, now_s, core = self.args, self.plant.time, self.core
        if self.vs_phase == "GRASP":
            # No vision, no twist: the arm is parked and the only thing left is to watch the jaws arrive.
            self.V_cam_cmd = np.zeros(6)
            gap = self.jaw_gap_mm()
            on_plate, self.grasp_ref_mm = VS.jaws_on_plate(gap, self.grasp_ref_mm)
            if not on_plate:
                self.grasp_since = None
            elif self.grasp_since is None:
                self.grasp_since = now_s
            if self.grasp_since is not None and now_s - self.grasp_since >= VS.GRIP_DEBOUNCE_S:
                self.finish_vs(f"[SUCCESS] Pre-grasp reached and gripped: jaws stopped at {gap:.1f} mm on a "
                               f"72.0 mm plate.")
            elif now_s - self.phase_since > VS.GRASP_TIMEOUT_S:
                self.finish_vs(f"[VS] closed for {VS.GRASP_TIMEOUT_S:.0f} s and the jaws read {gap:.1f} mm, which "
                               f"is not stopped on the plate ({VS.PLATE_GRIP_GAP_MM[0]:.0f}-"
                               f"{VS.PLATE_GRIP_GAP_MM[1]:.0f} mm and still). Arm is holding.")
            else:
                self.status(f"[VS GRASP   ] jaws {gap:6.1f} mm -> {a.grasp_gap:.1f} mm   ")
        elif msg is not None:
            self.vs_reason = msg.get("reason", "")
            if msg.get("valid"):
                T_raw = np.array(msg["T_cam_obj"])
                # How long the PREVIOUS pose was actually served for: what the phase limits count.
                live_dt = 0.0 if self.last_valid_s is None else min(now_s - self.last_valid_s, VS.POSE_TIMEOUT)
                self.T_filtered = (T_raw.copy() if self.T_filtered is None else
                                   VS.se3_ema(self.T_filtered, T_raw, VS.EMA_ALPHA))
                # Alignment is always judged against the GRASP pose; arrival, against the standoff itself.
                lat_m, along_m, rot_gate = VS.grasp_alignment(self.T_filtered, self.T_cam_obj_star,
                                                              T_TCP_CAM, self.T_CAM_TCP)
                aligned = rot_gate <= a.gate_rot
                lat_so, along_so, _ = VS.grasp_alignment(self.T_filtered, self.T_goal_standoff,
                                                         T_TCP_CAM, self.T_CAM_TCP)
                d_standoff = float(np.hypot(lat_so, along_so))
                at_standoff = aligned and d_standoff <= a.standoff_tol
                pos_err = float(np.hypot(lat_m, along_m))
                self.pick = {"grasp_lateral_mm": lat_m * 1000.0, "grasp_along_mm": along_m * 1000.0,
                             "grasp_rot_deg": rot_gate}
                self.vs_clock.tick(live_dt, (d_standoff if self.vs_phase == "STANDOFF" else pos_err)
                                   + VS.PROGRESS_ROT_M_PER_RAD * np.radians(rot_gate))

                if self.vs_phase == "STANDOFF":
                    if at_standoff:
                        # Gated on ARRIVING, not merely on being aimed.
                        self.vs_phase, self.phase_since = "INSERT", now_s
                        self.vs_clock.start(now_s)
                        self.converged_since = None
                        self.say(f"[VS] at the standoff ({d_standoff*1000:.1f} mm from it, {rot_gate:.1f} deg; "
                                 f"lateral {lat_m*1000:.1f} mm, not gated) -> straight line in")
                    elif self.vs_clock.expired(now_s, a.standoff_timeout):
                        self.finish_vs(f"[VS] could not reach the standoff: {self.vs_clock.why(now_s)} "
                                       f"({d_standoff*1000:.0f} mm from it; along {along_m*1000:.0f} mm, lateral "
                                       f"{lat_m*1000:.1f} mm, {rot_gate:.1f} deg).")
                elif rot_gate > a.retreat_rot:
                    self.vs_phase, self.phase_since = "STANDOFF", now_s
                    self.vs_clock.start(now_s)
                    self.say(f"[VS] rotation lost while inserting ({rot_gate:.1f} deg; lateral "
                             f"{lat_m*1000:.1f} mm, not gated) -> backing off")

                if self.mode == "VS":
                    goal = self.T_goal_standoff if self.vs_phase == "STANDOFF" else self.T_cam_obj_star
                    self.V_cam_cmd, err_m, rot_deg, t_err = VS.compute_pbvs_twist(self.T_filtered, goal)
                    if err_m <= a.near_dist:          # damp the endgame: the loop is delayed
                        self.V_cam_cmd = self.V_cam_cmd * a.near_gain
                    self.last_valid_s = now_s
                    self.pick.update(err_norm_mm=err_m * 1000.0, rot_err_deg=rot_deg)
                    self.log({"mode": "pick", "t_capture": msg.get("t_capture"), "seq": msg.get("seq"),
                              "phase": self.vs_phase, "T_cam_obj_filtered": self.T_filtered.tolist(),
                              "T_goal_active": goal.tolist(), "V_cam_cmd": self.V_cam_cmd.tolist(),
                              "phase_live_s": self.vs_clock.live_s, "phase_stalled_s": self.vs_clock.stalled_s(),
                              **self.pick, **self.common_log()})

                    # Only the insertion can converge, and it must hold, not pass through.
                    if pos_err < a.converge_pos and rot_gate < VS.CONVERGENCE_ROT_DEG:
                        if self.converged_since is None:
                            self.converged_since = now_s
                    else:
                        self.converged_since = None
                    if (self.vs_phase == "INSERT" and self.converged_since is None
                            and self.vs_clock.expired(now_s, a.insert_timeout)):
                        self.finish_vs(f"[VS] INSERT gave up after {self.vs_clock.why(now_s)}: grasp is "
                                       f"{pos_err*1000:.1f} mm and {rot_gate:.1f} deg off, needs "
                                       f"{a.converge_pos*1000:.0f} mm and {VS.CONVERGENCE_ROT_DEG:.0f} deg. "
                                       f"The arm is holding where it is.")
                    elif (self.vs_phase == "INSERT" and self.converged_since is not None
                            and now_s - self.converged_since >= VS.CONVERGE_HOLD_S and not self.plant.has_gripper):
                        # The real robot without its Dex1 wired: this is as far as a pick can go.
                        self.finish_vs(f"[SUCCESS] Pre-grasp reached: grasp {pos_err*1000:.1f} mm, {rot_gate:.1f} deg "
                                       f"off. The jaws were NOT closed: no Dex1 is connected (see the line printed "
                                       f"at the start). The arm is holding.")
                    elif (self.vs_phase == "INSERT" and self.converged_since is not None
                            and now_s - self.converged_since >= VS.CONVERGE_HOLD_S):
                        # Hold the arm and close. Servoing stops here deliberately.
                        self.vs_phase, self.phase_since = "GRASP", now_s
                        self.V_cam_cmd = np.zeros(6)
                        self.grasp_ref_mm, self.grasp_since = self.jaw_gap_mm(), None
                        self.grip_to_gap(a.grasp_gap)
                        self.say(f"[VS] pre-grasp reached: grasp {pos_err*1000:.1f} mm, {rot_gate:.1f} deg off "
                                 f"-- closing to {a.grasp_gap:.1f} mm and holding the arm")

        # Zero-order hold on the last twist, then a hard stop once the pose goes stale.
        stale_s = np.inf if self.last_valid_s is None else now_s - self.last_valid_s
        if stale_s > VS.POSE_TIMEOUT:
            self.V_cam_cmd = np.zeros(6)
        if self.mode == "VS" and self.vs_phase != "GRASP":
            if self.last_valid_s is None:
                self.status(f"[VS] waiting for a valid pose | {(self.vs_reason or 'no message from the tracker')[:60]:60s}")
            else:
                p = self.pick
                held = "" if stale_s <= VS.POSE_TIMEOUT else f" | STALE {stale_s*1000:4.0f} ms -> HOLDING"
                self.status(f"[VS {self.vs_phase:8s}] goal err {p.get('err_norm_mm', 0):5.1f} mm "
                            f"{p.get('rot_err_deg', 0):5.1f} deg | vs grasp: lat {p['grasp_lateral_mm']:5.1f} mm  "
                            f"along {p['grasp_along_mm']:+6.1f} mm  rot {p['grasp_rot_deg']:5.1f} deg"
                            f" | |v| {np.linalg.norm(self.V_cam_cmd[:3])*1000:4.0f} mm/s{held}   ")
        VS.servo_step(core, self.Ad_tcp_cam, self.V_cam_cmd, track_posture=True)

    # --- PLACE --------------------------------------------------------------------
    def step_place(self, msg):
        a, now_s, core = self.args, self.plant.time, self.core
        place_live_dt = 0.0
        if msg is not None:
            if msg.get("valid") and msg.get("T_cam_stem_tip") is not None:
                T_s = np.array(msg["T_cam_stem_tip"])
                self.T_stem_f = T_s.copy() if self.T_stem_f is None else VS.se3_ema(self.T_stem_f, T_s, a.stem_alpha)
                if self.T_stem_latch is None:
                    self.T_stem_latch = self.T_stem_f.copy()
                self.stem_slip_mm = 1000.0 * float(np.linalg.norm(self.T_stem_f[:3, 3] - self.T_stem_latch[:3, 3]))
            fx = msg.get("fixture") or {}
            if fx.get("valid") and fx.get("T_cam_obj") is not None:
                T_h = np.array(fx["T_cam_obj"])
                self.T_hole_f = T_h.copy() if self.T_hole_f is None else VS.se3_ema(self.T_hole_f, T_h, VS.EMA_ALPHA)
                place_live_dt = 0.0 if self.last_hole_s is None else min(now_s - self.last_hole_s, VS.POSE_TIMEOUT)
                self.last_hole_s = now_s

        # Only the HOLE's age can stop the servo: the stem tip is rigid with the camera while held.
        hole_stale = np.inf if self.last_hole_s is None else now_s - self.last_hole_s
        ready = self.T_stem_f is not None and self.T_hole_f is not None and hole_stale <= VS.POSE_TIMEOUT

        if self.place_phase in VS.PLACE_ACTIVE:
            if not ready:
                self.V_cam_cmd = np.zeros(6)
                m = self.last_msg or {}
                if self.T_stem_f is None:
                    self.place_reason = "no plate pose: " + m.get("reason", "?")
                elif self.T_hole_f is None:
                    self.place_reason = "no fixture pose: " + (m.get("fixture") or {}).get("reason", "?")
                else:
                    self.place_reason = f"hole stale by {hole_stale*1000:.0f} ms"
            else:
                geo = self.place_geo = VS.stem_vs_hole(self.T_stem_f, self.T_hole_f)
                engaged = geo["depth_m"] > -a.engage_margin
                if self.stem_slip_mm > a.stem_slip:
                    self.finish_place(f"[PLACE] ABORTED: the stem tip moved {self.stem_slip_mm:.1f} mm in the camera "
                                      f"since place started (limit {a.stem_slip:.0f} mm). That is the plate "
                                      f"shifting in the jaws, and the goal is built from where it is held. "
                                      f"Re-grip, then 'f' again.")
                elif self.place_phase == "HOVER":
                    aligned = geo["lateral_m"] <= a.place_gate_lat and geo["rot_deg"] <= a.place_gate_rot
                    at_height = abs(geo["depth_m"] + a.hover) <= a.place_gate_axial
                    self.hover_clock.tick(place_live_dt, float(np.hypot(geo["lateral_m"], geo["depth_m"] + a.hover))
                                          + VS.PROGRESS_ROT_M_PER_RAD * np.radians(geo["rot_deg"]))
                    if aligned and at_height:
                        self.place_phase, self.place_since = "DESCEND", now_s
                        self.depth_cmd = geo["depth_m"]
                        self.depth_best, self.depth_stall_s = geo["depth_m"], now_s
                        self.mouth_done = a.mouth_depth <= 0.0
                        self.say(f"[PLACE] lined up {-geo['depth_m']*1000:.0f} mm above the mouth (lat "
                                 f"{geo['lateral_m']*1000:.2f} mm, tilt {geo['tilt_deg']:.2f} deg, spin "
                                 f"{geo['spin_deg']:+.2f} deg) -> descending {a.descend_vel*1000:.0f} mm/s, stopping "
                                 f"{a.mouth_depth*1000:.0f} mm above the mouth to settle")
                    elif self.hover_clock.expired(now_s, a.place_timeout):
                        self.finish_place(f"[PLACE] could not line up: {self.hover_clock.why(now_s)} (depth "
                                          f"{geo['depth_m']*1000:+.1f} mm, lat {geo['lateral_m']*1000:.2f} mm, rot "
                                          f"{geo['rot_deg']:.2f} deg).")
                elif self.place_phase == "MOUTH":
                    self.retreat_since = None
                    settled = geo["lateral_m"] <= a.mouth_gate_lat and geo["tilt_deg"] <= a.mouth_gate_tilt
                    if not settled:
                        self.settle_since = now_s
                    if settled and now_s - self.settle_since >= a.settle:
                        self.place_phase, self.place_since, self.mouth_done = "DESCEND", now_s, True
                        self.depth_best, self.depth_stall_s = geo["depth_m"], now_s
                        self.say(f"[PLACE] settled at the mouth: lat {geo['lateral_m']*1000:.2f} mm, tilt "
                                 f"{geo['tilt_deg']:.2f} deg held for {a.settle:.1f} s -> going in")
                    elif now_s - self.place_since > a.settle_timeout:
                        # Only climb back if the alignment is genuinely bad: the hover's gate is the looser one.
                        if geo["lateral_m"] <= a.place_gate_lat:
                            self.place_phase, self.place_since, self.mouth_done = "DESCEND", now_s, True
                            self.depth_best, self.depth_stall_s = geo["depth_m"], now_s
                            self.say(f"[PLACE] did not reach {a.mouth_gate_lat*1000:.1f} mm in "
                                     f"{a.settle_timeout:.0f} s, but {geo['lateral_m']*1000:.2f} mm is inside "
                                     f"--place-gate-lat ({a.place_gate_lat*1000:.1f} mm) and the hover cannot do "
                                     f"better -> going in")
                        else:
                            self.place_phase, self.place_since, self.mouth_done = "HOVER", now_s, False
                            self.hover_clock.start(now_s)
                            self.say(f"[PLACE] would not settle at the mouth in {a.settle_timeout:.0f} s (lat "
                                     f"{geo['lateral_m']*1000:.2f} mm, tilt {geo['tilt_deg']:.2f} deg) -> back up "
                                     f"to the hover to re-aim")
                else:                                               # DESCEND
                    if geo["lateral_m"] <= a.place_retreat_lat and geo["rot_deg"] <= a.place_retreat_rot:
                        self.retreat_since = None
                    if geo["depth_m"] > self.depth_best + VS.JAM_PROGRESS_M:
                        self.depth_best, self.depth_stall_s = geo["depth_m"], now_s
                    reached = geo["depth_m"] >= a.insert_depth - VS.INSERT_REACHED_M
                    stalled = now_s - self.depth_stall_s > a.jam_timeout
                    deep_enough = geo["depth_m"] >= a.min_release_depth
                    if not self.mouth_done and geo["depth_m"] >= -a.mouth_depth:
                        self.place_phase, self.place_since, self.settle_since = "MOUTH", now_s, now_s
                        self.say(f"[PLACE] at the lip ({geo['depth_m']*1000:+.1f} mm) -- holding for lat <= "
                                 f"{a.mouth_gate_lat*1000:.1f} mm and tilt <= {a.mouth_gate_tilt:.1f} deg, steady "
                                 f"for {a.settle:.1f} s")
                    elif stalled and not deep_enough and self.jam_tries < a.jam_retries:
                        self.jam_tries += 1
                        ang = np.radians(120.0 * self.jam_tries)
                        self.nudge = a.retry_nudge * np.array([np.cos(ang), np.sin(ang)])
                        self.place_phase, self.place_since = "MOUTH", now_s
                        self.settle_since, self.mouth_done = now_s, False
                        self.depth_best, self.depth_stall_s = -np.inf, now_s
                        self.say(f"[PLACE] stuck on the lip at {geo['depth_m']*1000:.1f} mm (lat "
                                 f"{geo['lateral_m']*1000:.2f} mm) -- lifting to the mouth, nudging "
                                 f"({self.nudge[0]*1000:+.2f}, {self.nudge[1]*1000:+.2f}) mm, retry "
                                 f"{self.jam_tries}/{int(a.jam_retries)}")
                    elif reached or (stalled and deep_enough):
                        self.place_phase, self.place_since = "RELEASE", now_s
                        self.release_at = now_s + a.release_wait
                        # Latched now, while the hole is still tracked and the plate still held.
                        self.z_hole_retreat = self.T_hole_f[:3, 2].copy()
                        self.V_cam_cmd = np.zeros(6)
                        self.set_grip(core.grip_open)
                        self.grip_opened()
                        why = "" if reached else (f" -- it stopped going in {a.jam_timeout:.0f} s ago, but that is "
                                                  f"past --min-release-depth, so this counts as placed")
                        self.say(f"[PLACE] {geo['depth_m']*1000:.1f} mm in of the {VS.SEATED_DEPTH_M*1000:.0f} mm "
                                 f"seated depth (lat {geo['lateral_m']*1000:.2f} mm, tilt {geo['tilt_deg']:.2f} "
                                 f"deg) -- opening the jaws{why}")
                    elif not engaged and (geo["lateral_m"] > a.place_retreat_lat
                                          or geo["rot_deg"] > a.place_retreat_rot):
                        if self.retreat_since is None:
                            self.retreat_since = now_s
                        elif now_s - self.retreat_since >= VS.RETREAT_DWELL_S:
                            self.place_phase, self.place_since = "HOVER", now_s
                            self.hover_clock.start(now_s)
                            self.retreat_since = None
                            self.say(f"[PLACE] alignment lost before the stem engaged, and stayed lost for "
                                     f"{VS.RETREAT_DWELL_S:.1f} s (lat {geo['lateral_m']*1000:.2f} mm, rot "
                                     f"{geo['rot_deg']:.2f} deg) -> back to the hover")
                    elif stalled:
                        self.finish_place(f"[PLACE] JAMMED on the lip after {self.jam_tries} retries: the stem "
                                          f"stopped at {geo['depth_m']*1000:.1f} mm for {a.jam_timeout:.0f} s, short "
                                          f"of the {a.min_release_depth*1000:.0f} mm that would count as placed "
                                          f"(lat {geo['lateral_m']*1000:.2f} mm, tilt {geo['tilt_deg']:.2f} deg). "
                                          f"The arm is holding and STILL GRIPPING the plate; teleop it back up "
                                          f"and out.")

                if self.mode == "PLACE" and self.place_phase in VS.PLACE_ACTIVE:
                    if self.place_phase == "HOVER":
                        self.depth_cmd = -a.hover
                    elif self.place_phase == "MOUTH":
                        self.depth_cmd = -a.mouth_depth
                    else:
                        # The ramp sets the descent speed, and clamping it to the real stem is the safety:
                        # a stem that stops going in stops the goal too.
                        self.depth_cmd = min(self.depth_cmd + a.descend_vel * core.dt,
                                             geo["depth_m"] + a.descend_lead, a.insert_depth)
                    goal_hole = VS.hole_goal_for_depth(self.T_stem_f, self.depth_cmd, self.nudge)
                    self.V_cam_cmd, err_m, rot_deg, t_err = VS.compute_pbvs_twist(self.T_hole_f, goal_hole)
                    if self.place_phase != "HOVER":         # full authority only at the hover
                        self.V_cam_cmd = VS.shape_descent(
                            self.V_cam_cmd, self.T_stem_f, self.T_hole_f[:3, 2],
                            a.engage_lat_gain if engaged else a.descend_lat_gain,
                            a.engage_rot_gain if engaged else a.descend_rot_gain)
                        self.V_cam_cmd = VS.clamp_twist(self.V_cam_cmd, a.descend_v_max, VS.W_MAX)
                    self.log({"mode": "place", "t_capture": (msg or {}).get("t_capture"),
                              "seq": (msg or {}).get("seq"), "phase": self.place_phase, "engaged": bool(engaged),
                              "mouth_done": bool(self.mouth_done), "jam_tries": self.jam_tries,
                              "depth_mm": geo["depth_m"] * 1000.0, "depth_cmd_mm": self.depth_cmd * 1000.0,
                              "lateral_mm": geo["lateral_m"] * 1000.0, "tilt_deg": geo["tilt_deg"],
                              "spin_deg": geo["spin_deg"], "rot_deg": geo["rot_deg"],
                              "stem_slip_mm": self.stem_slip_mm, "V_cam_cmd": self.V_cam_cmd.tolist(),
                              "err_norm_mm": float(err_m * 1000.0), "hover_live_s": self.hover_clock.live_s,
                              "hover_stalled_s": self.hover_clock.stalled_s(), **self.common_log()})

        elif self.place_phase == "RELEASE":
            self.V_cam_cmd = np.zeros(6)
            if now_s >= self.release_at:
                self.place_phase, self.place_since = "RETREAT", now_s
                self.T_tcp_retreat0 = core.tcp_pose()
                self.say(f"[PLACE] jaws open -> backing off {a.place_retreat*1000:.0f} mm along the hole's axis")

        else:                                                       # RETREAT
            gone = float(np.linalg.norm(core.tcp_pose()[:3, 3] - self.T_tcp_retreat0[:3, 3]))
            self.V_cam_cmd = np.zeros(6)
            pg = self.place_geo
            if gone >= a.place_retreat:
                self.finish_place(f"[PLACE] DONE: released {pg['depth_m']*1000:.1f} mm into the hole (lat "
                                  f"{pg['lateral_m']*1000:.2f} mm, tilt {pg['tilt_deg']:.2f} deg), hand backed off "
                                  f"{gone*1000:.0f} mm.")
            elif now_s - self.place_since > VS.RETREAT_TIMEOUT_S:
                self.finish_place(f"[PLACE] released, but the retreat only made {gone*1000:.0f} of "
                                  f"{a.place_retreat*1000:.0f} mm in {VS.RETREAT_TIMEOUT_S:.0f} s -- stopped. Check "
                                  f"the arm is not against a limit and teleop it clear.")
            else:
                # Open loop along the latched axis: the plate is out of the jaws and the hand is over the hole.
                self.V_cam_cmd[:3] = a.retreat_vel * self.z_hole_retreat

        if self.mode == "PLACE":
            if self.place_geo is None:
                self.status(f"[PLACE {self.place_phase:7s}] waiting | {self.place_reason[:60]:60s}")
            else:
                pg = self.place_geo
                note = ("" if hole_stale <= VS.POSE_TIMEOUT or self.place_phase in ("RELEASE", "RETREAT") else
                        f" | HOLE STALE {hole_stale*1000:4.0f} ms -> HOLDING")
                self.status(f"[PLACE {self.place_phase:7s}] depth {pg['depth_m']*1000:+6.1f} (cmd "
                            f"{self.depth_cmd*1000:+6.1f}) mm | lat {pg['lateral_m']*1000:5.2f} mm | tilt "
                            f"{pg['tilt_deg']:4.1f} spin {pg['spin_deg']:+6.1f} deg | |v| "
                            f"{np.linalg.norm(self.V_cam_cmd[:3])*1000:4.0f} mm/s | slip {self.stem_slip_mm:4.1f} mm"
                            f"{note}   ")
        VS.servo_step(core, self.Ad_tcp_cam, self.V_cam_cmd, track_posture=True)

    # --- for a subclass that adds a mode of its own (hv1v2/tibial_approach_runner.py) ---
    def step_other(self, msg):
        raise RuntimeError(f"no handler for mode {self.mode!r}")

    def on_push_stop(self, text):
        """The push guard fired outside a pick or a place."""
        self.say(text)

    # --- the push guard -------------------------------------------------------------
    def push_guard(self):
        """
        A joint held away from its command is the arm pressing on something or out of travel. The G1's
        rule: beyond the limit for PUSH_HOLD_S, or beyond TRACK_ABORT at once, stops the servo and moves
        the command onto the arm. It runs in teleop as well.
        """
        now_s, core = self.plant.time, self.core
        err7 = self.arm_error()
        worst = int(np.argmax(np.abs(err7)))
        off = float(abs(err7[worst]))
        if off <= self.push_limit or now_s < PUSH_ARM_S:
            self.push_since = None
        elif self.push_since is None:
            self.push_since = now_s
        if not (off > VS.TRACK_ABORT or (self.push_since is not None and now_s - self.push_since >= VS.PUSH_HOLD_S)):
            return
        joint = core.arm_joints[worst].replace("right_", "").replace("_joint", "").replace("_", " ")
        q_meas_j, q_cmd_j = float(self.plant.arm_q()[worst]), float(core.arm_q()[worst])
        push_nm = float(abs(self.plant.arm_torque()[worst]))
        stopped, limit_j = VS.at_end_stop(q_meas_j, q_cmd_j, *core.arm_range[worst])
        was = self.mode
        held = 0.0 if self.push_since is None else now_s - self.push_since
        self.log({"mode": {"VS": "pick", "PLACE": "place"}.get(was, "teleop"), "event": "push_stop", "joint": joint,
                  "end_stop": stopped, "q_meas_deg": float(np.degrees(q_meas_j)),
                  "q_cmd_deg": float(np.degrees(q_cmd_j)), "limit_deg": float(np.degrees(limit_j)),
                  "err_deg": float(np.degrees(err7[worst])), "push_nm": push_nm, "held_s": held,
                  **self.common_log()})
        if off > VS.TRACK_ABORT:
            text = (f"[PUSH] STOPPED: the {joint} joint is suddenly {abs(np.degrees(err7[worst])):.1f} deg from its "
                    f"command (the limit is {np.degrees(VS.TRACK_ABORT):.0f}). The command has been moved onto the "
                    f"arm so nothing snaps back.")
        elif stopped:
            text = (f"[PUSH] STOPPED: the {joint} joint is at the END OF ITS TRAVEL. It reads "
                    f"{np.degrees(q_meas_j):+.1f} deg and has been {abs(np.degrees(err7[worst])):.1f} deg short of "
                    f"its command ({np.degrees(q_cmd_j):+.1f}) for {held:.1f} s; the limit is "
                    f"{np.degrees(limit_j):+.1f}.\n      Nothing is being touched. This pose needs more {joint} "
                    f"than the arm has in this posture: re-pose the arm, or turn or move the part.")
        else:
            text = (f"[PUSH] STOPPED: the {joint} joint has been {abs(np.degrees(err7[worst])):.1f} deg from its "
                    f"command for {held:.1f} s -- {push_nm:.0f} Nm against whatever it is touching.\n"
                    f"      The arm is pressing on something. The command has been moved back onto the arm, so it "
                    f"is holding where it is and no longer pushing. Teleop it clear before 'y' or 'f'.")
        if was == "VS":
            self.finish_vs(text)
        elif was == "PLACE":
            self.finish_place(text)
        else:
            self.on_push_stop(text)
        self.resync_arm()
        self.push_since = None

    # --- one control cycle ----------------------------------------------------------
    def step(self, taps=(), held=(), commands=()):
        core, plant = self.core, self.plant
        core.set_gripper(plant.grip_q())             # the IK's jaws are where the real ones read
        msg = self.tracker.poll()
        if msg is not None:
            self.last_msg, self.last_msg_s = msg, plant.time
        self.follow_grip()
        for c in commands:
            self.handle_key(c)

        # The real robot only: its state has stopped arriving, or it was taken out of the mode.
        why, moved = plant.trouble()
        if why:
            taps, held = (), ()
            if self.mode == "VS":
                self.finish_vs(f"[ROBOT] {why}. Pick stopped.")
            elif self.mode == "PLACE":
                self.finish_place(f"[ROBOT] {why}. Place stopped.")
            elif why.split(" for ")[0] != self.trouble_said:
                self.say(f"[ROBOT] {why}; the keys wait")
        elif self.trouble_said:
            self.say("[ROBOT] back; continuing from where the arm is")
        self.trouble_said = why.split(" for ")[0]
        if moved:
            self.resync_arm()
        # The G1's warning: a loop well under its rate moves the hand slower than commanded, unevenly.
        if (self.real and plant.loop_hz < VS.LOOP_WARN_FRACTION / core.dt and plant.time > 3.0
                and plant.time - self.slow_said_s > 10.0):
            self.slow_said_s = plant.time
            self.say(f"[LOOP] running at {plant.loop_hz:.0f} cycles/s, not {1.0 / core.dt:.0f}"
                     + (" -- THE LAPTOP IS ON BATTERY" if VS.on_battery() else ""))

        if self.mode == "TELEOP":
            core.apply(core.dt, list(held), list(taps))
            track = float(np.abs(self.arm_error()).max())
            warn = "  TRACKING!" if track > VS.TRACK_WARN else ""
            fresh = self.last_msg_s is not None and plant.time - self.last_msg_s < 1.0
            seen = ("NO TRACKER" if not fresh else
                    "plate in view" if self.last_msg.get("valid") else "plate NOT in view")
            self.status(core.status(self.n_recorded, f" | real-vs-cmd {np.degrees(track):.1f}°{warn} | {seen}",
                                    table=not self.real))
        elif self.mode == "VS":
            self.step_pick(msg)
        elif self.mode == "PLACE":
            self.step_place(msg)
        else:
            self.step_other(msg)

        self.push_guard()
        # SLEW, never step: the plate's weight appears the instant the jaws are judged to hold it,
        # and handing that to the motors in one cycle would lift the arm.
        want = np.zeros(7) if self.ff is None else self.ff.tau(plant.arm_q())
        self.tau_applied = VS.slew(self.tau_applied, want, VS.FF_SLEW_NM_PER_S, core.dt)
        plant.command(core.arm_q(), self.grip_cmd, self.tau_applied)
        plant.data.mocap_pos[plant.target_mocap] = core.p_t
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, core.R_t.flatten())
        plant.data.mocap_quat[plant.target_mocap] = quat
        plant.step()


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
    print(f"HV1V2 in MuJoCo with physics | tracker: {session.tracker.period**-1:.0f} Hz, "
          f"{session.tracker.latency*1000:.0f} ms late | telemetry -> {session.log_path}\n"
          f"The plate is seated in its fixture and in the camera's view.  'y' picks it.\n")
    keys.start()
    viewer = mujoco.viewer.launch_passive(plant.model, plant.data, show_left_ui=False, show_right_ui=False)
    viewer.cam.lookat[:] = plant.tcp_pose()[:3, 3]
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.4, 130, -20
    try:
        with viewer:
            wall0, sim0, cycle = time.perf_counter(), plant.time, 0
            draw_every = max(1, int(round(args.rate / 60.0)))      # the window is redrawn at 60 Hz, not 200
            while viewer.is_running() and not keys.finished:
                taps, held, commands = keys.poll()
                with viewer.lock():
                    session.step(taps, held, commands)
                cycle += 1
                if cycle % draw_every == 0:
                    viewer.sync()
                    for view in views:
                        view.show(plant.data)
                # real time: sleep until the wall clock catches up with the simulation
                lag = (plant.time - sim0) - (time.perf_counter() - wall0)
                if lag > 0:
                    time.sleep(lag)
                elif lag < -0.5:                       # fell behind (a window was dragged): do not sprint
                    wall0, sim0 = time.perf_counter(), plant.time
    finally:
        stop_listening()
        for view in views:
            view.close()
        if views:
            views[0].cv2.destroyAllWindows()
    print(f"\ntelemetry: {session.log_path}")


REAL_HELP = """On the real robot:
    y / f    as in the simulation when the Dex1's service is running on the robot (the start-up
             lines say). Without it PICK stops at the pre-grasp and PLACE cannot let go.
    v / b    open / close the Dex1. What it holds is LET GO 1 s after this program ends.
    esc      stop. A running servo is stopped, the arm HOLDS, and you are asked before it goes
             to the READY pose and is released
    Ctrl-C   release now, without going to READY first
"""


def run_real(args, keys=None, ask=input, show=True, tracker=None, started=None):
    """The same loop on the real robot. keys / ask / show / tracker / started exist so
    hv1v2/check_real_vs.py can drive this against the SDK's fake robot without a terminal, a window
    or a camera (started(session) is called once the arm is held at READY)."""
    args.arm, args.xml = "right", str(KT.XML)       # the taught grasp and the camera are the right hand's
    settle_defaults(args)
    if args.no_gravity_comp:
        args.gravity_comp = 0.0
    robot = KT.RealRobot(args, ask, show)
    code = robot.look()
    if code is not None:
        return code
    core = robot.core
    args.rate = 1.0 / core.dt
    args.no_gravity_comp = robot.ff == 0.0           # walk mode, or --gravity-comp 0: the wider push limit, no plate weight
    if tracker is None:
        tracker = FixtureTracker(args.tracker)
    print("tracker: " + tracker.listen())
    if VS.on_battery():
        print("[POWER] THE LAPTOP IS ON BATTERY. On the G1 every run on battery had the loop and the tracker at about\n"
              "        half rate: the hand moves at about half the commanded speed, unevenly. Plug it in before servoing.")
    if keys is None:
        if not sys.stdin.isatty():
            sys.exit("this needs an interactive terminal for its keys")
        keys = KT.TerminalKeys(core.hold_delay, args.release_delay)

    session, listening = None, False
    try:
        if not robot.take():
            return 1
        session = Session(args, log=not args.no_log, robot=robot, tracker=tracker)
        if started is not None:
            started(session)
        print("\n" + KEY_HELP + REAL_HELP)
        print(f"real robot ({args.real}), right arm | push limit {np.degrees(session.push_limit):.0f} deg for "
              f"{VS.PUSH_HOLD_S} s | telemetry -> {session.log_path}\n"
              "Teleop the hand to where the wrist camera sees the plate, then 'y'.\n")
        keys.start()
        listening = True
        while robot.running() and not keys.finished:
            taps, held, commands = keys.poll()
            session.step(taps, held, commands)
        keys.stop()
        listening = False
        if session.mode != "TELEOP":
            session.handle_key("t")
        robot.finish()
    except KeyboardInterrupt:
        print("\nstopped: releasing the arm where it is")
    except robot.errors as exc:
        print(f"\nstopped: {exc}")
    finally:
        if listening:
            keys.stop()
        robot.close("" if session is None or session.log_path is None or not session.log_path.exists()
                    else f"telemetry: {session.log_path}")
    return 0


def run_selftest(session):
    """
    The whole job, headless: pick, lift, place. Each step is judged on the PLANT -- where the plate
    and the hand really are -- not on what the servo believes.
    """
    plant, core, tracker = session.plant, session.core, session.tracker
    T_fix = plant.body_pose("fixture")

    def plate_in_fixture():
        rel = np.linalg.inv(T_fix) @ plant.body_pose("tibial_plate")
        return rel[2, 3] * 1000.0, float(np.hypot(rel[0, 3], rel[1, 3])) * 1000.0, float(
            np.degrees(np.arccos(np.clip(rel[2, 2], -1.0, 1.0))))

    def plate_in_hand():
        return np.linalg.inv(plant.tcp_pose()) @ plant.body_pose("tibial_plate")

    def run_until(done, limit_s, **keys):
        t0, worst = plant.time, 0.0
        while not done() and plant.time - t0 < limit_s:
            session.step(**keys)
            worst = max(worst, float(np.abs(session.arm_error()).max()))
        return plant.time - t0, np.degrees(worst)

    results, wall0 = [], time.perf_counter()

    def check(ok, text):
        results.append(bool(ok))
        print(f"  {'PASS' if ok else 'FAIL'}  {text}")

    print(f"HV1V2 tibial plate pick and place, physics on | tracker {tracker.period**-1:.0f} Hz, "
          f"{tracker.latency*1000:.0f} ms late, noise {tracker.noise_m*1000:.2f} mm / "
          f"{np.degrees(tracker.noise_rad):.2f} deg")
    run_until(lambda: False, 0.5)
    z0, lat0, tilt0 = plate_in_fixture()
    check((session.last_msg or {}).get("valid") and session.last_msg["fixture"]["valid"],
          f"start: the tracker sees the plate and the hole; plate seated {z0:+.2f} mm from CAD, hand "
          f"{np.linalg.norm(plant.tcp_pose()[:3, 3] - scene.grasp_tcp_pose()[:3, 3])*1000:.0f} mm from the grasp")

    # --- pick
    session.step(commands=["y"])
    t, err = run_until(lambda: session.mode == "TELEOP", 90.0)
    outcome = session.events[-1][1]
    grasp_off = np.linalg.inv(scene.grasp_tcp_pose()) @ plant.tcp_pose()
    check(outcome.startswith("[SUCCESS]"),
          f"pick ({t:.1f} s): {outcome}")
    print(f"        hand really ended {np.linalg.norm(grasp_off[:3, 3])*1000:.1f} mm from the taught grasp "
          f"(servo's own figure: lateral {session.pick.get('grasp_lateral_mm', float('nan')):.1f}, along "
          f"{session.pick.get('grasp_along_mm', float('nan')):+.1f} mm); worst joint lag {err:.2f} deg; jaws "
          f"{session.jaw_gap_mm():.1f} mm, {abs(plant.data.actuator_force[plant.finger_act[0]]):.0f} N each")
    held0 = plate_in_hand()
    if session.ff is not None:
        run_until(lambda: session.ff.held, 1.0)
        t_close = next((t for t, e in session.events if "closing to" in e), None)
        t_ff = next((t for t, e in session.events if e.startswith("[ff] plate mass added at the pose")), None)
        check(session.ff.held and t_ff is not None,
              f"feed-forward: the plate's weight went in {t_ff - t_close:.2f} s after the jaws were sent shut, at "
              f"the pose the tracker saw it gripped in" if t_ff is not None else
              "feed-forward: the plate's weight was not added at a tracked pose")

    # --- lift: what the operator does with 'q'
    t, err = run_until(lambda: False, 2.5, held=["q"])
    run_until(lambda: False, 0.6)
    z, lat, tilt = plate_in_fixture()
    shift = np.linalg.norm((np.linalg.inv(held0) @ plate_in_hand())[:3, 3]) * 1000.0
    check(z > 45.0 and session.jaw_gap_mm() > VS.PLATE_GRIP_GAP_MM[0],
          f"lift (2.5 s of 'q'): the plate came out with the hand, {z:.0f} mm above its seat; it shifted "
          f"{shift:.1f} mm in the jaws on the way out")
    sag = (core.tcp_pose()[2, 3] - plant.tcp_pose()[2, 3]) * 1000.0
    ff_note = ("no plate feed-forward" if session.ff is None else
               f"feed-forward {np.abs(session.tau_applied).max():.2f} Nm at its largest joint")
    print(f"        holding the plate, the hand sits {abs(sag):.1f} mm {'below' if sag >= 0 else 'above'} its "
          f"command ({ff_note})")

    # --- carry it off the hole and turn it, so the place has something to do
    run_until(lambda: False, 1.2, held=["a"])
    run_until(lambda: False, 0.7, held=["z"])
    run_until(lambda: False, 0.6)
    T_hs = np.linalg.inv(T_fix @ tracker.T_fix_hole) @ plant.body_pose("tibial_plate") @ tracker.T_plate_stem
    off_mm = float(np.hypot(T_hs[0, 3], T_hs[1, 3])) * 1000.0
    turn = float(np.degrees(np.linalg.norm(VS.R.from_matrix(T_hs[:3, :3]).as_rotvec())))
    check(off_mm > 20.0 and (session.last_msg or {}).get("fixture", {}).get("valid"),
          f"carried aside ('a' 1.2 s, 'z' 0.7 s): the stem is {off_mm:.0f} mm off the hole's axis and turned "
          f"{turn:.0f} deg, {T_hs[2, 3]*1000:.0f} mm above the mouth; the hole is still in view")

    # --- place
    session.step(commands=["f"])
    t, err = run_until(lambda: session.mode == "TELEOP", 180.0)
    outcome = session.events[-1][1]
    check(outcome.startswith("[PLACE] DONE"), f"place ({t:.1f} s): {outcome}")
    retries = [e for _, e in session.events if "stuck on the lip" in e or "back to the hover" in e
               or "back up to the hover" in e]
    if retries:
        print(f"        on the way: {len(retries)} retreat(s) or retry(ies)")
    run_until(lambda: False, 1.0)
    z, lat, tilt = plate_in_fixture()
    check(abs(z - z0) < 0.6 and lat < 0.8 and tilt < 1.5,
          f"the plate is back in its seat: {z:+.2f} mm from CAD (it started at {z0:+.2f}), {lat:.2f} mm "
          f"sideways, {tilt:.2f} deg tilted")
    clear = np.linalg.norm(plant.tcp_pose()[:3, 3] - plant.body_pose("tibial_plate")[:3, 3]) * 1000.0
    if session.ff is not None:
        check(not session.ff.held and float(np.abs(session.tau_applied).max()) < 1e-6,
              "feed-forward: the plate's weight came out when the jaws opened, and the torque is back to zero")
    check(session.jaw_gap_mm() > VS.PLACE_OPEN_WARN_MM and core.ik_failures == 0,
          f"hand open ({session.jaw_gap_mm():.0f} mm) and {clear:.0f} mm from the plate; "
          f"{core.ik_failures} IK solves without a solution")
    wall = time.perf_counter() - wall0
    print(f"  simulated {plant.time:.1f} s in {wall:.1f} s of wall clock ({plant.time / wall:.1f}x real time)")
    print("\nSELFTEST " + ("PASSED" if all(results) else "FAILED"))
    return all(results)


def build_parser(description=__doc__, epilog=KEY_HELP):
    """Every flag of this file. hv1v2/tibial_approach_runner.py adds its own to the same parser."""
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=epilog)
    ap.add_argument("--rate", type=float, default=200.0, help="control rate, Hz (a whole number of 1 ms physics steps)")
    ap.add_argument("--speed", type=float, default=None,
                    help=f"held-key linear speed, m/s (default {SPEED_SIM:g} in the simulation, {SPEED_REAL:g} on the robot: the G1's)")
    ap.add_argument("--release-delay", type=float, default=0.55)
    ap.add_argument("--head-view", action="store_true", help="show the head camera image")
    ap.add_argument("--hand-view", action="store_true", help="show the hand's D405 image")
    ap.add_argument("--upper-arm-clear", type=float, default=KT.UPPER_ARM_CLEAR_M, metavar="M",
                    help="upper arm to body clearance the IK keeps, metres (0 = off)")
    ap.add_argument("--push-limit", type=float, default=None, metavar="DEG",
                    help=f"joint error that stops a servo when held {VS.PUSH_HOLD_S} s (default "
                         f"{VS.PUSH_LIMIT_DEG:.0f}, or {VS.PUSH_LIMIT_NO_FF_DEG:.0f} with --no-gravity-comp)")
    ap.add_argument("--no-gravity-comp", action="store_true",
                    help="no feed-forward for the arm's own weight: joint servos alone")
    ap.add_argument("--no-plate-mass", action="store_true",
                    help="never add the plate's 150 g to the feed-forward, even while gripped")
    ap.add_argument("--perfect", action="store_true", help="the tracker at the control rate, on time, without noise")
    ap.add_argument("--tracker-hz", type=float, default=TRACKER_HZ)
    ap.add_argument("--tracker-latency", type=float, default=TRACKER_LATENCY_S, metavar="S")
    ap.add_argument("--tracker-noise-mm", type=float, default=TRACKER_NOISE_MM)
    ap.add_argument("--tracker-noise-deg", type=float, default=TRACKER_NOISE_DEG)
    ap.add_argument("--seed", type=int, default=0, help="of the tracker's noise")
    ap.add_argument("--selftest", action="store_true", help="headless: the whole pick, lift and place, judged")
    ap.add_argument("--no-log", action="store_true", help="write no telemetry file (a --selftest never writes one)")
    for name, default, text in PARAMS:
        ap.add_argument(f"--{name}", type=float, default=default,
                        help=text + ("" if default is None else f" (default {default:g})"))
    real = ap.add_argument_group("the real robot (merai SDK, Python 3.12: run with ~/hv1v2-venv/bin/python)")
    real.add_argument("--real", choices=("debug", "walk"),
                      help="debug: robot hung on the crane in DEBUG, upper body only, gravity compensation. "
                           "walk: robot standing in WALK_TELEOP, balanced by its policy")
    real.add_argument("--check-real", action="store_true",
                      help="with --real: read the robot, print what it would do, and stop. Sends nothing")
    real.add_argument("--gravity-comp", type=float, default=1.0, metavar="FRACTION",
                      help="debug mode: share of the model's gravity torque sent as feed-forward, 0 .. 1")
    real.add_argument("--tracker", default=TRACKER_ADDRESS, metavar="ADDRESS",
                      help="where fp_realsense_tibial_plate_fixture.py publishes (default %(default)s)")
    real.add_argument("--sdk", default=None, help="folder of merai_sdk2 (default $MERAI_SDK, then the one in ~/Pictures)")
    real.add_argument("--interface", default=None, help="network card on the robot's network (default $MERAI_INTERFACE)")
    real.add_argument("--domain", type=int, default=None, help="the robot's DDS domain (default $MERAI_DOMAIN_ID)")
    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    if args.check_real and not args.real:
        ap.error("--check-real needs --real debug or --real walk")
    if args.real:
        if args.selftest or args.head_view or args.hand_view or args.perfect:
            ap.error("--selftest, --perfect, --head-view and --hand-view are for the simulation")
        sys.exit(run_real(args))
    for path in (scene.OUT_IK, scene.OUT_PLANT):
        if not path.exists():
            sys.exit(f"{path} is missing; run hv1v2/build_tibial_scene.py")
    session = Session(args, log=not (args.selftest or args.no_log), quiet=args.selftest)
    if args.selftest:
        sys.exit(0 if run_selftest(session) else 1)
    run_interactive(session, args)


if __name__ == "__main__":
    main()
