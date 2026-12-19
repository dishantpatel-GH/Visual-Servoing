#!/usr/bin/env python3
"""
Runs the real-robot path of hv1v2/tibial_base_plate_pick_place_VS.py against the SDK's FAKE robot
and a stand-in for the tracker.

    ~/hv1v2-venv/bin/python hv1v2/check_real_vs.py

Nothing here can reach a real robot or a real camera: the robot is tools/merai_fake_robot on the
loopback interface (DDS domain 91), and the poses come from FakeRunner below on a port of its own.

FakeRunner publishes what third_party/FoundationPose/fp_realsense_tibial_plate_fixture.py
publishes, field for field, over ZMQ, 20 times a second and 80 ms late. Its poses are worked out
from where the fake robot's arm really is (its own connection to the robot, its own model, the
model's camera) and a plate and fixture standing where the simulation's scene has them. So the
loop is closed through the same code the real robot will run: the ZMQ reader, the servo, the IK,
the SDK calls -- and whether the hand ends at the grasp is judged on that geometry, not on what
the servo reports.

The jaws are the SDK's fake grippers (tools/fake_dex1.py) with something in the right jaws that
stops them where a gripped plate reads on the G1, 75 mm.

Checked: a pick that closes on the plate and adds its weight to the feed-forward; a place that
opens the jaws and takes the weight out again; a runner that is not the plate-and-fixture one is
refused; the tracker going silent stops the hand; the arm held back stops the servo; joint state
lost stops the servo; and, with the gripper service stopped, the pick in WALK_TELEOP ending at
the pre-grasp and saying the jaws were not closed.

The fake robot reports each command as its state: no gravity, no lag, no contact. This checks the
program's logic on the real path, not the robot.
"""
import collections
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import check_real_teleop as C                      # the fake robot's helpers, and a watched ArmLink

import mujoco
import numpy as np

import keyboard_teleop as KT
import merai_arm as MA
import tibial_base_plate_pick_place_VS as H

PORT = 5599                                        # not the real runner's 5555
TV_PYTHON = Path.home() / "miniforge3" / "envs" / "tv" / "bin" / "python"

SCENE_FACTS = r'''
import json, sys
sys.argv = ["x"]
sys.path.insert(0, %r)
import tibial_base_plate_pick_place_VS as H, mujoco, numpy as np, trimesh
import fp_realsense_tibial_plate as PL
m = mujoco.MjModel.from_xml_path(str(H.scene.OUT_PLANT)); d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, m.key("home").id); mujoco.mj_forward(m, d)
T = lambda n: H.pose(d.body(n).xpos, d.body(n).xmat).tolist()
print("FACTS" + json.dumps(dict(
    T_w_plate=T("tibial_plate"), T_w_fix=T("fixture"),
    home=[float(d.qpos[m.jnt_qposadr[m.joint(j).id]]) for j in H.scene.ARM],
    T_plate_stem=PL.stem_tip_frame(trimesh.load(str(H.PLATE_PLY), force="mesh"))[0].tolist(),
    T_fix_hole=np.asarray(np.load(H.POCKET_NPZ)["T_hole"], float).tolist())))
'''


def scene_facts():
    """Where the simulation's scene has the plate and the fixture, and the tracker's own stem-tip
    frame. Asked of the tv environment: the tracker's code does not import under Python 3.12."""
    out = subprocess.run([str(TV_PYTHON), "-B", "-c", SCENE_FACTS % str(HERE)], capture_output=True, text=True)
    line = next((l for l in out.stdout.splitlines() if l.startswith("FACTS")), None)
    if line is None:
        sys.exit("could not read the scene from the tv environment:\n" + out.stderr[-800:])
    return {k: np.array(v) for k, v in json.loads(line[5:]).items()}


class FakeRunner(threading.Thread):
    def __init__(self, sdk, facts, T_cam_obj_star, hz=20.0, latency=0.080):
        super().__init__(daemon=True)
        self.merai = sdk.merai
        self.robot = sdk.merai.Robot(C.INTERFACE, domain_id=C.DOMAIN, low_rate=True)
        self.robot.connect(timeout=5.0)
        self.model = mujoco.MjModel.from_xml_path(str(KT.XML))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        self.cam = self.model.camera("hand_cam").id
        self.qadr = {n: int(self.model.jnt_qposadr[self.model.joint(n).id]) for n in sdk.merai.JOINT_NAMES}
        self.T_w_plate, self.T_w_hole = facts["T_w_plate"], facts["T_w_fix"] @ facts["T_fix_hole"]
        self.T_plate_stem, self.T_star = facts["T_plate_stem"], T_cam_obj_star
        self.period, self.latency = 1.0 / hz, latency
        self.what = "seated"            # seated | held | cube | silent
        self.T_cam_plate_held = None
        self.lock = threading.Lock()
        self.stop = threading.Event()
        import zmq
        self.sock = zmq.Context.instance().socket(zmq.PUB)
        self.sock.bind(f"tcp://127.0.0.1:{PORT}")

    def cam_pose(self):
        """The model camera's optical frame in the world, at the fake robot's present joint angles."""
        js = self.robot.joint_state(max_age=1.0)
        with self.lock:
            for n, v in zip(self.merai.JOINT_NAMES, js.position):
                self.data.qpos[self.qadr[n]] = v
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_camlight(self.model, self.data)
            return KT.pose(self.data.cam_xpos[self.cam], self.data.cam_xmat[self.cam].reshape(3, 3) @ KT.R_MJ2CV)

    def truth(self):
        """(plate in the camera, hole in the camera), now, no delay."""
        T_cam_w = np.linalg.inv(self.cam_pose())
        plate = self.T_cam_plate_held if self.what == "held" else T_cam_w @ self.T_w_plate
        return plate, T_cam_w @ self.T_w_hole

    def hold_plate(self):
        """From now the plate is rigid in the hand, where it is."""
        self.T_cam_plate_held = self.truth()[0]
        self.what = "held"

    @staticmethod
    def seen(T):
        return bool(H.CAM_RANGE_M[0] <= T[2, 3] <= H.CAM_RANGE_M[1])

    def run(self):
        queue, seq = collections.deque(), 0
        while not self.stop.is_set():
            t = time.time()
            try:
                queue.append((t, self.what) + self.truth())
            except self.merai.StaleDataError:
                pass
            while queue and queue[0][0] <= t - self.latency:
                t_cap, what, T_plate, T_hole = queue.popleft()
                seq += 1
                if what == "silent":
                    continue
                if what == "cube":
                    msg = {"valid": True, "target": "cube", "T_cam_obj": T_plate.tolist()}
                else:
                    ok_p, ok_h = self.seen(T_plate), self.seen(T_hole)
                    msg = {"valid": ok_p, "state": "TRACK", "target": "tibial_plate", "snapped": False,
                           "reason": "" if ok_p else "out of range",
                           "fixture": {"valid": ok_h, "state": "TRACK", "target": "tibial_fixture", "frame": "hole",
                                       "reason": "" if ok_h else "out of range", "snapped": False}}
                    if ok_p:
                        msg.update(T_cam_obj=T_plate.tolist(), T_cam_stem_tip=(T_plate @ self.T_plate_stem).tolist())
                    if ok_h:
                        msg["fixture"]["T_cam_obj"] = T_hole.tolist()
                msg.update(t_capture=t_cap, t_send=time.time(), seq=seq)
                self.sock.send_json(msg)
            time.sleep(self.period)
        self.robot.close()


class Directed:
    """Stands in for the keyboard: a generator that decides, cycle by cycle, what is pressed."""

    def __init__(self):
        self.script, self.gen, self.finished = None, None, False

    def start(self):
        self.gen = self.script()

    def stop(self):
        self.finished = True

    def poll(self):
        try:
            return next(self.gen)
        except StopIteration:
            self.finished = True
            return [], [], []


IDLE = ([], [], [])


def wait(seconds):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        yield IDLE


def hold(key, seconds):
    yield [key], [], []
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        yield [], [key], []


def until(done, limit):
    end = time.perf_counter() + limit
    while not done() and time.perf_counter() < end:
        yield IDLE


class Watched(C.Spy):
    """C.Spy, which can hold a joint back from its command, and here can also go blind."""
    blind_until = 0.0

    def read(self, max_age=MA.STATE_MAX_AGE):
        if time.perf_counter() < Watched.blind_until:
            return None
        return super().read(max_age)


def main():
    os.environ["MERAI_INTERFACE"], os.environ["MERAI_DOMAIN_ID"] = C.INTERFACE, str(C.DOMAIN)
    sdk = MA.load_sdk()
    MA.ArmLink = Watched
    tmp = Path(tempfile.mkdtemp(prefix="hv1v2_real_vs_check_"))
    KT.TEACH_DIR = H.DEBUG_DIR = tmp               # nothing of this check goes into data/
    facts = scene_facts()
    T_star = H.goals.load_goal(H.VS.OBJECT)
    results = []

    def check(name, ok, detail):
        results.append(bool(ok))
        print(f"\n  {'PASS' if ok else 'FAIL'}  {name}: {detail}")

    def args_for(mode, *extra):
        a = H.build_parser().parse_args(["--real", mode, "--interface", C.INTERFACE, "--domain", str(C.DOMAIN),
                                         "--tracker", f"tcp://127.0.0.1:{PORT}", *extra])
        return a

    def run(mode, script_of, *extra):
        """One session on the fake robot. script_of(session) is the generator of key presses."""
        keys, box = Directed(), {}

        def started(session):
            # Not something the program does: put the hand where the scene's camera sees the plate,
            # the pose the simulation starts in. On the robot the operator teleops there.
            box["session"] = session
            link, robot = session.plant.link, session.plant.robot
            link.move_to(facts["home"], peak_speed=0.5)
            while link.moving:
                robot.service()
                time.sleep(0.01)
            time.sleep(0.3)
            robot.service()
            session.resync_arm()
            keys.script = lambda: script_of(session)

        runner.what, Watched.blind_until = "seated", 0.0
        code = H.run_real(args_for(mode, *extra), keys=keys, ask=C.Answers("yes", "", "", ""), show=False, started=started)
        return code, box.get("session")

    def error_at_grasp():
        """How far the plate is, in the camera, from where the taught goal wants it: (mm, deg)."""
        T = np.linalg.inv(T_star) @ runner.truth()[0]
        return (float(np.linalg.norm(T[:3, 3])) * 1000.0,
                float(np.degrees(np.linalg.norm(H.VS.R.from_matrix(T[:3, :3]).as_rotvec()))))

    with open(tmp / "fake_robot.log", "w") as log:
        fake = C.fake_robot(sdk, log)
        runner = None
        try:
            time.sleep(1.5)
            C.set_mode(sdk, "DAMPING", "DEBUG")
            runner = FakeRunner(sdk, facts, T_star)
            runner.start()
            dex = C.fake_dex1(sdk, log, "right")
            time.sleep(1.0)
            watch = C.jaws(sdk)
            G = MA.Gripper
            mm = lambda rad: G.MM_AT_ZERO + G.MM_PER_RAD * rad

            # ---- pick and place, debug mode -----------------------------------------------------
            print("\n=== debug: pick to the pre-grasp, then a place with the plate carried in the hand ===")
            out = {}

            def pick_and_place(session):
                yield from wait(0.5)
                out["jaw_before"] = watch.position("right")      # nothing has been sent to the gripper yet
                yield [], [], ["v"]                              # what the operator does first: open the jaws
                yield from wait(1.5)
                out["jaw_open"] = watch.position("right")
                out["seen"] = bool((session.last_msg or {}).get("valid") and session.last_msg["fixture"].get("valid"))
                out["start"] = error_at_grasp()
                out["tau_before"] = session.plant.link.feedforward()
                yield [], [], ["y"]
                t0 = time.perf_counter()
                yield from until(lambda: session.mode == "TELEOP", 60.0)
                out["pick"], out["pick_s"] = session.events[-1][1], time.perf_counter() - t0
                out["grasp"] = error_at_grasp()
                out["jaw_shut"], out["squeeze"] = watch.position("right"), abs(watch.state()["right"]["torque"])
                runner.hold_plate()                              # the jaws have it: from here it moves with the hand
                yield from until(lambda: session.ff is not None and session.ff.held, 2.0)
                yield from wait(1.5)                             # the plate's weight slews in at 2 N.m / s
                out["held"] = bool(session.ff.held)
                out["tau"], out["g"] = session.plant.link.feedforward(), C.independent_gravity(session.plant.robot.q)
                out["tau_plate"] = session.tau_applied.copy()
                yield from hold("q", 2.5)
                yield from wait(0.6)
                yield from hold("a", 1.2)
                yield from hold("z", 0.7)
                yield from wait(0.6)
                T_hs = np.linalg.inv(runner.truth()[1]) @ runner.truth()[0] @ runner.T_plate_stem
                out["aside"] = (float(np.hypot(T_hs[0, 3], T_hs[1, 3])) * 1000.0, T_hs[2, 3] * 1000.0)
                yield [], [], ["f"]
                t0 = time.perf_counter()
                yield from until(lambda: session.mode == "TELEOP", 150.0)
                out["place"], out["place_s"] = session.events[-1][1], time.perf_counter() - t0
                yield from wait(1.5)
                out["events"] = [e for _, e in session.events]
                out["timeline"] = [(t, e) for t, e in session.events if e.startswith(("[ff]", "[SUCCESS]", ">>>", "[PLACE] 7", "[PLACE] jaws", "[PLACE] DONE"))]
                out["jaw_after"], out["held_after"] = watch.position("right"), bool(session.ff.held)
                out["tau_after"] = float(np.abs(session.tau_applied).max())

            code, session = run("debug", pick_and_place)
            link = Watched.last
            check("the tracker is read", out.get("seen"), "plate and hole valid through the ZMQ reader before 'y'")
            check("nothing reaches the gripper before a key", abs(out["jaw_before"] - 3.0) < 0.02 and abs(out["jaw_open"] - G.OPEN_RAD) < 0.12,
                  f"jaws untouched at {mm(out['jaw_before']):.0f} mm through the start-up and the move to the plate, "
                  f"then {mm(out['jaw_open']):.0f} mm after v")
            check("pick", out["pick"].startswith("[SUCCESS] Pre-grasp reached and gripped")
                  and out["grasp"][0] < 2.0 and out["grasp"][1] < 1.5,
                  f"{out['pick_s']:.1f} s. The hand started {out['start'][0]:.0f} mm / {out['start'][1]:.1f} deg from the "
                  f"taught grasp and really ended {out['grasp'][0]:.2f} mm / {out['grasp'][1]:.2f} deg from it.\n        {out['pick']}")
            check("the jaws closed on the plate as on the G1", abs(out["jaw_shut"] - C.PLATE_RAD) < 0.02 and out["squeeze"] < 0.6,
                  f"sent to the G1's {H.VS.GRASP_GAP_MM} mm, stopped at {mm(out['jaw_shut']):.1f} mm on the plate, squeezing "
                  f"{out['squeeze']:.2f} N.m")
            g_arm = np.clip(out["g"], -MA.TAU_MAX, MA.TAU_MAX)
            check("the plate's weight is in the feed-forward", out["held"] and np.abs(out["tau"] - g_arm - out["tau_plate"]).max() < 0.05
                  and 0.2 < np.abs(out["tau_plate"]).max() < 1.5 and np.abs(out["tau_before"] - out["tau"]).max() > 0.2,
                  f"arm's own weight {np.round(g_arm, 2)} N.m plus the plate's {np.round(out['tau_plate'], 2)} "
                  f"= what is sent ({np.abs(out['tau'] - g_arm - out['tau_plate']).max():.3f} N.m off)")
            check("place", out["place"].startswith("[PLACE] DONE"),
                  f"{out['place_s']:.1f} s, from {out['aside'][0]:.0f} mm off the hole's axis and {out['aside'][1]:.0f} mm "
                  f"above the mouth.\n        {out['place']}")
            check("the place let go", abs(out["jaw_after"] - G.OPEN_RAD) < 0.12 and not out["held_after"] and out["tau_after"] < 1e-6,
                  f"jaws {mm(out['jaw_after']):.0f} mm open, the plate's weight out of the feed-forward")
            ff = [(t, e) for t, e in out["timeline"] if e.startswith("[ff]")]
            t_release = next(t for t, e in out["timeline"] if "opening the jaws" in e)
            # On the release the G1's rule takes the weight out with the command, puts it back while
            # the jaws still read as on the plate, and takes it out for good once they have opened.
            check("the weight follows the jaws, as on the G1", "added" in ff[0][1] and "removed" in ff[-1][1]
                  and ff[-1][0] - t_release < 1.0,
                  f"in when gripped, out for good {ff[-1][0] - t_release:.1f} s after the release was commanded\n"
                  + "\n".join(f"        {t:6.1f} s  {e[:95]}" for t, e in out["timeline"]))
            mode, q1, _ = MA.look(sdk, C.INTERFACE, C.DOMAIN)
            ready = np.array([sdk.joints.HOME[j] for j in KT.arm_joint_names("right")])
            check("ended at READY, in DAMPING", code == 0 and mode == "DAMPING" and link.error is None
                  and np.abs(np.array([q1[j] for j in KT.arm_joint_names("right")]) - ready).max() < 0.01, mode)
            check("speed cap", link.max_speed_seen <= MA.LINK_SPEED + 1e-6, f"fastest command {link.max_speed_seen:.3f} rad/s")
            logs = list(tmp.glob("hv1v2_real_vs_telemetry_*.jsonl"))
            check("telemetry", len(logs) == 1 and logs[0].stat().st_size > 10000, f"{len(logs)} file, in the check's own folder")

            # ---- the wrong runner, a silent tracker, a held arm, lost state -----------------------
            print("\n=== debug: what stops it ===")
            C.set_mode(sdk, "DAMPING", "DEBUG")
            out = {}

            def stops(session):
                link = session.plant.link
                # a publisher that is not the plate-and-fixture runner
                runner.what = "cube"
                yield from wait(1.0)
                a = link.command()
                yield [], [], ["y"]
                yield from wait(2.5)
                out["cube"] = (session.mode, float(np.abs(link.command() - a).max()), session.vs_reason)
                yield [], [], ["t"]
                # the tracker goes silent in the middle of a pick
                runner.what = "seated"
                yield from wait(1.0)
                yield [], [], ["y"]
                yield from wait(1.5)
                out["moving"] = float(np.linalg.norm(session.V_cam_cmd[:3]))
                runner.what = "silent"
                yield from wait(0.6)
                a = link.command()
                yield from wait(1.0)
                out["silent"] = (session.mode, float(np.abs(link.command() - a).max()))
                runner.what = "seated"
                yield from until(lambda: session.mode == "TELEOP", 60.0)
                out["after_silence"] = session.events[-1][1]
                # the arm held back from its command during a servo
                yield from hold("s", 1.5)
                yield from wait(0.5)
                yield [], [], ["y"]
                yield from wait(1.0)
                link.hold_back = ("right_elbow_joint", 0.3)
                yield from until(lambda: session.mode == "TELEOP", 10.0)
                out["push"] = session.events[-1][1]
                link.hold_back = None
                yield from wait(1.0)
                # joint state lost during a servo
                yield [], [], ["y"]
                yield from wait(1.0)
                Watched.blind_until = time.perf_counter() + 1.5
                yield from until(lambda: session.mode == "TELEOP", 10.0)
                out["blind"] = session.events[-1][1]
                a = link.command()
                yield from hold("w", 0.6)
                out["blind_keys"] = float(np.abs(link.command() - a).max())
                yield from wait(1.5)
                out["back"] = [e for _, e in session.events][-1]
                yield from wait(0.3)

            run("debug", stops)
            check("another runner is refused", out["cube"][0] == "VS" and out["cube"][1] < 1e-4 and "is not fp_realsense" in out["cube"][2],
                  f"'y' waited 2.5 s without moving the arm ({out['cube'][1]:.5f} rad): {out['cube'][2][:90]}")
            check("a silent tracker stops the hand", out["moving"] > 0.005 and out["silent"][1] < 1e-3,
                  f"servoing at {out['moving']*1000:.0f} mm/s, then no messages: the command moved {out['silent'][1]:.5f} rad in "
                  f"the next second; afterwards: {out['after_silence'][:60]}")
            check("a held arm stops the servo", out["push"].startswith("[PUSH] STOPPED"), out["push"][:110])
            check("lost joint state stops the servo", out["blind"].startswith("[ROBOT] no joint state") and out["blind_keys"] < 1e-4,
                  f"{out['blind'][:70]} | keys during it moved the command {out['blind_keys']:.5f} rad | then: {out['back'][:50]}")

            # ---- walk mode, and no gripper service --------------------------------------------------
            print("\n=== walk: the pick in WALK_TELEOP, positions only, with the gripper service stopped ===")
            watch.close()
            dex.terminate()
            dex.wait(timeout=3)
            time.sleep(1.0)
            C.set_mode(sdk, "DAMPING", "READY", "WALK_TELEOP")
            out = {}

            def pick(session):
                yield from wait(1.0)
                yield [], [], ["y"]
                yield from until(lambda: session.mode == "TELEOP", 60.0)
                out["pick"] = session.events[-1][1]
                yield from wait(0.5)
                out["grasp"], out["limit"] = error_at_grasp(), np.degrees(session.push_limit)
                out["tau"] = float(np.abs(session.plant.link.feedforward()).max())

            code, session = run("walk", pick)
            mode, _, _ = MA.look(sdk, C.INTERFACE, C.DOMAIN)
            check("pick in walk mode, no gripper", out["pick"].startswith("[SUCCESS]") and "NOT closed" in out["pick"]
                  and out["grasp"][0] < 2.0 and out["tau"] == 0.0
                  and abs(out["limit"] - H.VS.PUSH_LIMIT_NO_FF_DEG) < 1e-6 and mode == "WALK_TELEOP",
                  f"hand {out['grasp'][0]:.2f} mm / {out['grasp'][1]:.2f} deg from the grasp, no torque sent, push limit "
                  f"{out['limit']:.0f} deg, robot left in {mode}")
        finally:
            if runner is not None:
                runner.stop.set()
            fake.terminate()
            try:
                fake.wait(timeout=3)
            except subprocess.TimeoutExpired:
                fake.kill()
    print("\nfake robot: " + (tmp / "fake_robot.log").read_text().strip().splitlines()[-1])
    print(f"(this check's telemetry and the fake robot's log are in {tmp})")
    print("\nREAL VS CHECK " + ("PASSED" if all(results) else "FAILED") + f" ({sum(results)} of {len(results)})")
    return all(results)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
