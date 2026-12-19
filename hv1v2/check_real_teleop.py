#!/usr/bin/env python3
"""
Runs the real-robot path of hv1v2/keyboard_teleop.py against the SDK's FAKE robot.

    ~/hv1v2-venv/bin/python hv1v2/check_real_teleop.py

The fake robot (tools/merai_fake_robot in the SDK) runs on this machine, on the loopback
interface and DDS domain 91. This script uses nothing else: it sets the interface to "lo" itself
and never reads MERAI_INTERFACE / MERAI_DOMAIN_ID, so it cannot reach a real robot.

The keys are scripted and the questions answered by the script; no window is opened. Checked:

  debug   take the arm hanging, go to READY, move with the keys, record, finish, back to READY,
          gains down, robot left in DAMPING; gravity feed-forward equals an independent
          calculation; no command faster than the speed cap
  walk    the same in WALK_TELEOP, positions only, robot left in WALK_TELEOP
  pause   WALK_DECOUPLED in the middle: sending stops, and it resumes from where the arm is
  push    the arm held back from its command: the command gives way and the keys wait for h
  stop    Ctrl-C in the middle: gains down, DAMPING
  refuse  robot in the wrong mode, or 'yes' not typed: nothing is sent; a move to READY that
          would bring the arm into the body in the model is not made on Enter alone

The fake robot answers a command by reporting it as its state. It has no gravity, no motors and
no arm to hit anything with, so this checks the program's logic and the SDK calls, not the robot.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) in sys.path:
    sys.path.remove(str(HERE))
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import mujoco
import numpy as np

import keyboard_teleop as KT
import merai_arm as MA

INTERFACE, DOMAIN = "lo", 91


class ScriptedKeys:
    """Stands in for TerminalKeys: (seconds after start, key, seconds held), then esc."""

    def __init__(self, script, length, hold_delay=0.30, events=()):
        self.script, self.length, self.hold_delay = script, length, hold_delay
        self.events = sorted(events, key=lambda e: e[0])
        self.t0, self.done, self.fired = None, set(), 0
        self.finished = False

    def start(self):
        self.t0 = time.perf_counter()

    def stop(self):
        self.finished = True

    def poll(self):
        t = time.perf_counter() - self.t0
        while self.fired < len(self.events) and t >= self.events[self.fired][0]:
            self.fired += 1
            self.events[self.fired - 1][1]()
        taps, held, commands = [], [], []
        for i, (start, key, hold) in enumerate(self.script):
            if t < start:
                continue
            if key in KT.MOTION_KEYS:
                if i not in self.done:
                    self.done.add(i)
                    taps.append(key)
                if start + self.hold_delay <= t < start + hold:
                    held.append(key)
            elif i not in self.done:
                self.done.add(i)
                commands.append(key)
        if t > self.length:
            self.finished = True
        return taps, held, commands


class Answers:
    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def __call__(self, prompt):
        self.asked.append(prompt)
        print(prompt + (self.answers[0] if self.answers else "<no answer left>"))
        if not self.answers:
            raise KeyboardInterrupt
        return self.answers.pop(0)


class Spy(MA.ArmLink):
    """The real link, watched: the fastest command step, the torque sent, an optional stuck joint."""
    last = None

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        Spy.last = self
        self.max_speed_seen, self._prev = 0.0, None
        self.hold_back = None          # (joint name, rad): report this joint this far from its command
        self.tau_at_ready = None

    def _step(self):
        super()._step()
        with self._lock:
            cmd = self._cmd.copy()
        if self._prev is not None:
            self.max_speed_seen = max(self.max_speed_seen, float(np.abs(cmd - self._prev).max()) / self.dt)
        self._prev = cmd

    def read(self, max_age=MA.STATE_MAX_AGE):
        q = super().read(max_age)
        if q is not None and self.hold_back is not None and self._cmd is not None:
            name, offset = self.hold_back
            q[name] = float(self._cmd[self.joints.index(name)]) + offset
        return q


def fake_robot(sdk, log):
    return subprocess.Popen([str(sdk.path / "tools" / "merai_fake_robot"), "--domain", str(DOMAIN),
                             "--interface", INTERFACE, "--echo"], stdout=log, stderr=subprocess.STDOUT)


PLATE_RAD = 4.417          # where the fake jaws stop: 75.0 mm in the G1's units, a gripped plate there


def fake_dex1(sdk, log, *sides):
    """The SDK's fake grippers (tools/fake_dex1.py), with something plate-sized in the named jaws."""
    cmd = [sys.executable, "-B", str(sdk.path / "tools" / "fake_dex1.py")]
    for side in sides:
        cmd += ["--object", side, str(PLATE_RAD)]
    env = dict(os.environ, MERAI_INTERFACE=INTERFACE, MERAI_DOMAIN_ID=str(DOMAIN), PYTHONDONTWRITEBYTECODE="1")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)


def jaws(sdk):
    """An independent look at the fake grippers: the SDK's own client, never commanded."""
    return sdk.dex1.Dex1(INTERFACE, domain_id=DOMAIN, wait=5.0)


def set_mode(sdk, *names):
    r = sdk.merai.Robot(INTERFACE, domain_id=DOMAIN, low_rate=True)
    r.connect(timeout=5.0)
    try:
        for name in names:
            if MA.first(sdk.merai, lambda: r.mode(max_age=1.0), "mode").name != name:
                r.set_mode(getattr(sdk.merai.Mode, name))
        return r.mode(max_age=1.0).name
    finally:
        r.close()


def place(sdk, q_arm):
    """Put the fake robot's right arm in a pose, for the checks that start from one."""
    set_mode(sdk, "DAMPING", "DEBUG")
    link = MA.ArmLink(sdk, "debug", "right", INTERFACE, DOMAIN)
    link.start()
    link.move_to(q_arm, peak_speed=MA.LINK_SPEED)
    while link.moving:
        link.check()
        time.sleep(0.02)
    time.sleep(0.2)
    link.release(ramp_s=0.2)


def args_for(mode, arm="right", gravity_comp=1.0):
    return argparse.Namespace(real=mode, arm=arm, xml=str(KT.XML), speed=0.03, release_delay=0.55,
                              upper_arm_clear=KT.UPPER_ARM_CLEAR_M, gravity_comp=gravity_comp, check_real=False,
                              sdk=None, interface=INTERFACE, domain=DOMAIN, head_view=False, hand_view=False)


def tcp_of(q, arm="right"):
    if arm not in tcp_of.core:
        tcp_of.core[arm] = KT.TeleopCore(arm=arm, avoid_table=False)
    core = tcp_of.core[arm]
    T_p, T_c = core.measured(q)
    return (np.linalg.inv(T_p) @ T_c)[:3, 3], core
tcp_of.core = {}


def independent_gravity(q, arm="right"):
    """qfrc_bias from a plain mj_forward on a fresh model: not the code path the teleop uses."""
    m = mujoco.MjModel.from_xml_path(str(KT.XML))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    for name, value in q.items():
        d.qpos[m.jnt_qposadr[m.joint(name).id]] = value
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    return np.array([d.qfrc_bias[m.jnt_dofadr[m.joint(j).id]] for j in KT.arm_joint_names(arm)])


def main():
    os.environ["MERAI_INTERFACE"], os.environ["MERAI_DOMAIN_ID"] = INTERFACE, str(DOMAIN)
    sdk = MA.load_sdk()
    MA.ArmLink = Spy
    teach = Path(tempfile.mkdtemp(prefix="hv1v2_real_check_"))
    KT.TEACH_DIR = teach                       # recorded poses of this check do not go into data/teach
    log_path = teach / "fake_robot.log"
    ready = {arm: np.array([sdk.joints.HOME[j] for j in KT.arm_joint_names(arm)]) for arm in ("right", "left")}
    results = []

    def check(name, ok, detail):
        results.append(bool(ok))
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail}")

    def arm_q(q, arm="right"):
        return np.array([q[j] for j in KT.arm_joint_names(arm)])

    with open(log_path, "w") as log:
        fake = fake_robot(sdk, log)
        try:
            time.sleep(1.5)

            # ---- refuse: wrong mode, and 'yes' not typed ----------------------------------------
            print("\n=== refuse: robot in DAMPING, asked for debug ===")
            set_mode(sdk, "DAMPING")
            Spy.last = None
            code = KT.run_real(args_for("debug"), keys=ScriptedKeys([], 1.0), ask=Answers(), show=False)
            check("wrong mode", code == 1 and Spy.last is None, "returned without making a link")
            print("\n=== refuse: 'yes' not typed ===")
            set_mode(sdk, "DEBUG")
            code = KT.run_real(args_for("debug"), keys=ScriptedKeys([], 1.0), ask=Answers("no"), show=False)
            check("not confirmed", code == 1 and Spy.last is None, "returned without making a link")

            # ---- debug: the whole session ----------------------------------------------------------
            # The right arm's session runs with NO gripper service (v / b must simply do nothing);
            # the fake grippers are started before the left arm's.
            for arm in ("right", "left"):
                print(f"\n=== debug, {arm} arm: hang -> READY -> keys -> READY -> DAMPING ===")
                set_mode(sdk, "DAMPING", "DEBUG")
                _, q0, _ = MA.look(sdk, INTERFACE, DOMAIN)
                watch = None
                if arm == "left":
                    dex = fake_dex1(sdk, log, "left", "right")
                    time.sleep(1.0)
                    watch = jaws(sdk)
                script = [(0.2, "v", 0), (0.5, "w", 1.5), (2.5, "q", 1.0), (4.0, "a", 0.05), (4.5, "b", 0), (5.0, "r", 0), (5.5, "j", 0.8)]
                keys = ScriptedKeys(script, 7.0)
                grab = {}
                keys.events = [(4.8, lambda: grab.update(q=Spy.last.read(), tau=Spy.last.feedforward(), cmd=Spy.last.command()))]
                if watch is not None:
                    keys.events += [(0.1, lambda: grab.update(j0=watch.position("left"))),
                                    (4.4, lambda: grab.update(j_open=watch.position("left"), other=watch.position("right"))),
                                    (6.8, lambda: grab.update(j_shut=watch.position("left"),
                                                              squeeze=watch.state()["left"]["torque"]))]
                    keys.events.sort(key=lambda e: e[0])
                ask = Answers("yes", "", "")
                code = KT.run_real(args_for("debug", arm), keys=keys, ask=ask, show=False)
                link = Spy.last
                mode, q1, _ = MA.look(sdk, INTERFACE, DOMAIN)
                check("ran", code == 0 and link.error is None and link.sent > 500, f"{link.sent} commands sent, error {link.error}")
                check("asked three times", len(ask.asked) == 3, f"{len(ask.asked)} questions: take, to READY, release")
                p_ready, core = tcp_of({**q0, **dict(zip(KT.arm_joint_names(arm), ready[arm]))}, arm)
                p_mid, _ = tcp_of(grab["q"], arm)
                moved = (p_mid - p_ready) * 1000
                want = np.array([5 + 30 * 1.2, 5.0 if arm == "right" else 5.0, 5 + 30 * 0.7])
                check("keys moved the TCP", abs(moved[0] - want[0]) < 6 and abs(moved[2] - want[2]) < 6 and abs(moved[1] - 5) < 3,
                      f"forward {moved[0]:.1f} mm (expected {want[0]:.0f}), left {moved[1]:.1f} (5), up {moved[2]:.1f} ({want[2]:.0f})")
                g = independent_gravity(grab["q"], arm)
                check("gravity feed-forward", np.abs(grab["tau"] - np.clip(g, -MA.TAU_MAX, MA.TAU_MAX)).max() < 0.05,
                      f"sent {np.round(grab['tau'], 2)} N.m, independent {np.round(g, 2)}")
                check("speed cap", link.max_speed_seen <= MA.LINK_SPEED + 1e-6, f"fastest command {link.max_speed_seen:.3f} rad/s (cap {MA.LINK_SPEED})")
                check("ended at READY", np.abs(arm_q(q1, arm) - ready[arm]).max() < 0.01, f"{np.round(arm_q(q1, arm), 3)}")
                check("left in DAMPING", mode == "DAMPING", mode)
                files = list(teach.glob(f"hv1v2_real_{arm}_*.jsonl"))
                check("pose recorded", len(files) == 1 and files[0].read_text().count("T_pelvis_tcp_measured") == 1, f"{len(files)} file")
                other = "left" if arm == "right" else "right"
                check("other arm not moved", np.abs(arm_q(q1, other) - arm_q(q0, other)).max() < 1e-3,
                      f"largest change {np.abs(arm_q(q1, other) - arm_q(q0, other)).max():.4f} rad")
                if watch is not None:
                    G = MA.Gripper
                    mm = lambda rad: G.MM_AT_ZERO + G.MM_PER_RAD * rad
                    check("v opens the jaws", abs(grab["j_open"] - G.OPEN_RAD) < 0.12 and abs(grab["other"] - grab["j0"]) < 0.02,
                          f"left jaws {mm(grab['j0']):.0f} mm before, {mm(grab['j_open']):.0f} mm after v (the G1's open is "
                          f"{mm(G.OPEN_RAD):.0f}); the right gripper, not this arm's, did not move")
                    check("b closes on what is between them", abs(grab["j_shut"] - PLATE_RAD) < 0.02 and 0.3 < abs(grab["squeeze"]) <= 0.65,
                          f"stopped at {mm(grab['j_shut']):.1f} mm on the {mm(PLATE_RAD):.0f} mm object, squeezing "
                          f"{abs(grab['squeeze']):.2f} N.m (limit 0.6)")
                    time.sleep(1.5)
                    check("the jaws' motor is off after the program", watch.state()["left"]["target"] is None
                          and abs(watch.state()["left"]["torque"]) < 1e-6, "no command reaches the gripper 1.5 s after the release")
                    watch.close()
                    dex.terminate()
                    dex.wait(timeout=3)

            # ---- refuse: a move to READY that would pass through the body ---------------------------
            print("\n=== refuse: the straight move to READY passes through the body, and only Enter is pressed ===")
            through = [0.88, 0.07, 1.13, 0.84, 0.25, 0.23, 0.06]       # 52 mm clear here; -91 mm on the way to READY
            place(sdk, through)
            set_mode(sdk, "DEBUG")
            _, q0, _ = MA.look(sdk, INTERFACE, DOMAIN)
            code = KT.run_real(args_for("debug"), keys=ScriptedKeys([], 1.0), ask=Answers("yes", ""), show=False)
            mode, q1, _ = MA.look(sdk, INTERFACE, DOMAIN)
            check("a move through the body needs the word", code == 1 and np.abs(arm_q(q1) - np.array(through)).max() < 1e-3
                  and mode == "DAMPING", f"arm moved {np.abs(arm_q(q1) - arm_q(q0)).max():.4f} rad, robot left in {mode}")
            place(sdk, ready["right"])

            # ---- push: the arm is held back from its command --------------------------------------
            print("\n=== push: the elbow held 0.3 rad back from its command ===")
            set_mode(sdk, "DAMPING", "DEBUG")
            keys = ScriptedKeys([(0.3, "w", 6.0), (4.0, "h", 0)], 6.0)
            grab = {}
            keys.events = [(1.0, lambda: setattr(Spy.last, "hold_back", ("right_elbow_joint", 0.3))),
                           (2.5, lambda: grab.update(a=Spy.last.command())),
                           (3.5, lambda: (grab.update(b=Spy.last.command()), setattr(Spy.last, "hold_back", None))),
                           (5.5, lambda: grab.update(c=Spy.last.command()))]
            KT.run_real(args_for("debug"), keys=keys, ask=Answers("yes", "", ""), show=False)
            still = float(np.abs(grab["b"] - grab["a"]).max())
            again = float(np.abs(grab["c"] - grab["b"]).max())
            check("gave way and waited", still < 1e-3, f"command moved {still:.4f} rad in the second after giving way, key held all along")
            check("continued after h", again > 0.005, f"command moved {again:.3f} rad after h")

            # ---- stop: Ctrl-C in the middle ----------------------------------------------------------
            print("\n=== stop: Ctrl-C while a key is held ===")
            set_mode(sdk, "DAMPING", "DEBUG")
            def interrupt():
                raise KeyboardInterrupt
            keys = ScriptedKeys([(0.3, "w", 5.0)], 5.0, events=[(1.5, interrupt)])
            t0 = time.perf_counter()
            KT.run_real(args_for("debug"), keys=keys, ask=Answers("yes", ""), show=False)
            mode, _, _ = MA.look(sdk, INTERFACE, DOMAIN)
            check("Ctrl-C", mode == "DAMPING" and Spy.last.error is None, f"robot left in {mode}")

            # ---- walk --------------------------------------------------------------------------------
            print("\n=== walk: WALK_TELEOP, positions only, with a WALK_DECOUPLED pause ===")
            set_mode(sdk, "DAMPING", "READY", "WALK_TELEOP")
            _, q0, _ = MA.look(sdk, INTERFACE, DOMAIN)
            keys = ScriptedKeys([(0.5, "w", 1.5), (3.2, "w", 0.8), (6.0, "q", 1.0)], 7.5)
            grab = {}
            keys.events = [(2.5, lambda: grab.update(a=Spy.last.command(), sent_a=Spy.last.sent)),
                           (2.6, lambda: threading.Thread(target=set_mode, args=(sdk, "WALK_DECOUPLED")).start()),
                           (4.0, lambda: grab.update(sent_m=Spy.last.sent)),
                           (4.5, lambda: grab.update(b=Spy.last.command(), sent_b=Spy.last.sent, live=Spy.last.live)),
                           (4.6, lambda: threading.Thread(target=set_mode, args=(sdk, "WALK_TELEOP")).start()),
                           (5.8, lambda: grab.update(c=Spy.last.command(), q=Spy.last.read())),
                           (7.3, lambda: grab.update(d=Spy.last.command()))]
            ask = Answers("yes", "", "")
            code = KT.run_real(args_for("walk"), keys=keys, ask=ask, show=False)
            link = Spy.last
            mode, q1, _ = MA.look(sdk, INTERFACE, DOMAIN)
            check("ran", code == 0 and link.error is None, f"{link.sent} commands, error {link.error}")
            check("no torque in walk mode", np.abs(link.feedforward()).max() == 0.0, "feed-forward 0")
            check("paused in WALK_DECOUPLED", grab["live"] is False and grab["sent_b"] == grab["sent_m"],
                  f"{grab['sent_b'] - grab['sent_m']} commands sent in the last 0.5 s of the pause "
                  f"({grab['sent_m'] - grab['sent_a']} in the 1.5 s before, while the mode changed)")
            check("resumed on the measured arm", np.abs(grab["c"] - arm_q(grab["q"])).max() < 0.01,
                  f"command {np.abs(grab['c'] - arm_q(grab['q'])).max():.4f} rad from the measured arm after resuming")
            check("moves again", np.abs(grab["d"] - grab["c"]).max() > 0.005, f"{np.abs(grab['d'] - grab['c']).max():.3f} rad after the pause")
            check("left in WALK_TELEOP at READY", mode == "WALK_TELEOP" and np.abs(arm_q(q1) - ready["right"]).max() < 0.01, mode)
        finally:
            fake.terminate()
            try:
                fake.wait(timeout=3)
            except subprocess.TimeoutExpired:
                fake.kill()
    print("\nfake robot: " + log_path.read_text().strip().splitlines()[-1])
    print(f"(recorded poses and the fake robot's log of this check are in {teach})")
    print("\nREAL-PATH CHECK " + ("PASSED" if all(results) else "FAILED") + f" ({sum(results)} of {len(results)})")
    return all(results)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
