#!/usr/bin/env python3
"""
Measure the real travel of one Dex1-1 gripper: drive it slowly into both ends and log the motor state.

Needs dex1_1_gripper_server running on PC2. Only the chosen side is commanded; no publisher is
created for the other gripper.

Sequence:
    hold the current position
    -> ramp closed past 0 rad until the motor stalls, then relax at the stall position
    -> ramp open past the 5.62 rad firmware range until it stalls, then relax
    -> return to the start position and stop publishing (the server brakes the motor)
Stall: tracking error > STALL_ERR while |dq| < STALL_DQ for STALL_TIME. Force stays low, with the
same kp/kd as xr_teleoperate (5 / 0.05); the ramp ends as soon as the motor stalls.

    python teleop/probe_dex1_limits.py --network eno1 --side right        (tv env)
"""
import argparse
import datetime
import json
import threading
import time
from pathlib import Path

import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_

ROOT = Path(__file__).resolve().parent.parent
KP, KD, RATE = 5.0, 0.05, 200.0
SPEED = 0.8                              # rad/s
CLOSE_PAST, OPEN_PAST = -0.4, 6.1        # ramp targets beyond the expected ends
STALL_ERR, STALL_DQ, STALL_TIME = 0.25, 0.05, 0.25
MAX_SEGMENT_S = 15.0
STATE_STALE_S = 0.1
FIRMWARE_RANGE = 322.0 * np.pi / 180.0   # limitation_range passed by dex1_1_gripper_server --calibration


class Motor:
    def __init__(self, side):
        self.lock = threading.Lock()
        self.state = None
        self.pub = ChannelPublisher(f"rt/dex1/{side}/cmd", MotorCmds_)
        self.pub.Init()
        self.sub = ChannelSubscriber(f"rt/dex1/{side}/state", MotorStates_)
        self.sub.Init(self._on_state, 10)
        self.msg = MotorCmds_()
        self.msg.cmds = [unitree_go_msg_dds__MotorCmd_()]
        self.msg.cmds[0].kp, self.msg.cmds[0].kd = KP, KD

    def _on_state(self, msg):
        s = msg.states[0]
        with self.lock:
            self.state = (time.time(), s.q, s.dq, s.tau_est)

    def read(self):
        with self.lock:
            state = self.state
        if state is None or time.time() - state[0] > STATE_STALE_S:
            raise RuntimeError("gripper state is stale; stopping")
        return state

    def send(self, q):
        self.msg.cmds[0].q = float(q)
        self.pub.Write(self.msg)


def ramp(motor, log, name, q_cmd, target, stop_on_stall):
    """Move the command toward target at SPEED. Returns (final q_cmd, event dict)."""
    dt, t0, stall_since = 1.0 / RATE, time.time(), None
    while True:
        tick = time.time()
        q_cmd += float(np.clip(target - q_cmd, -SPEED * dt, SPEED * dt))
        motor.send(q_cmd)
        _, q, dq, tau = motor.read()
        log.append((tick, name, q_cmd, q, dq, tau))
        if stop_on_stall:
            if abs(q_cmd - q) > STALL_ERR and abs(dq) < STALL_DQ:
                stall_since = stall_since or tick
                if tick - stall_since >= STALL_TIME:
                    return q_cmd, dict(event="stall", q=q, q_cmd=q_cmd, tau=tau, t=tick - t0)
            else:
                stall_since = None
        if q_cmd == target and abs(target - q) < 0.03:
            return q_cmd, dict(event="reached target without a stall", q=q, q_cmd=q_cmd, tau=tau, t=tick - t0)
        if tick - t0 > MAX_SEGMENT_S:
            return q_cmd, dict(event="timeout", q=q, q_cmd=q_cmd, tau=tau, t=tick - t0)
        time.sleep(max(0.0, dt - (time.time() - tick)))


def hold(motor, log, name, q_cmd, seconds):
    """Hold a command; returns mean q and tau over the last half of the hold."""
    dt, t0, rows = 1.0 / RATE, time.time(), []
    while time.time() - t0 < seconds:
        tick = time.time()
        motor.send(q_cmd)
        _, q, dq, tau = motor.read()
        log.append((tick, name, q_cmd, q, dq, tau))
        rows.append((tick - t0, q, tau))
        time.sleep(max(0.0, dt - (time.time() - tick)))
    tail = [r for r in rows if r[0] >= seconds / 2]
    return dict(q=float(np.mean([r[1] for r in tail])), tau=float(np.mean([r[2] for r in tail])), q_cmd=q_cmd)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", default="eno1")
    ap.add_argument("--side", choices=("right", "left"), required=True)
    args = ap.parse_args()

    ChannelFactoryInitialize(0, args.network)
    motor = Motor(args.side)
    t_end = time.time() + 5.0
    while motor.state is None and time.time() < t_end:
        time.sleep(0.05)
    if motor.state is None:
        raise SystemExit(f"no state on rt/dex1/{args.side}/state; is dex1_1_gripper_server running?")

    log, summary = [], dict(side=args.side, kp=KP, kd=KD, speed_rad_s=SPEED)
    q_start = motor.read()[1]
    summary["q_start"] = q_start
    print(f"{args.side}: start q = {q_start:+.4f} rad")
    try:
        q_cmd = q_start
        hold(motor, log, "hold_start", q_cmd, 0.5)

        q_cmd, ev = ramp(motor, log, "close", q_cmd, CLOSE_PAST, stop_on_stall=True)
        summary["close_ramp"] = ev
        print(f"close ramp: {ev['event']} at q = {ev['q']:+.4f} rad (cmd {ev['q_cmd']:+.3f}, tau_est {ev['tau']:+.3f}) after {ev['t']:.1f} s")
        summary["closed_relaxed"] = hold(motor, log, "closed_relaxed", ev["q"], 0.8)
        print(f"closed, relaxed: q = {summary['closed_relaxed']['q']:+.4f} rad, tau_est {summary['closed_relaxed']['tau']:+.3f}")

        q_cmd, ev = ramp(motor, log, "open", summary["closed_relaxed"]["q"], OPEN_PAST, stop_on_stall=True)
        summary["open_ramp"] = ev
        print(f"open ramp:  {ev['event']} at q = {ev['q']:+.4f} rad (cmd {ev['q_cmd']:+.3f}, tau_est {ev['tau']:+.3f}) after {ev['t']:.1f} s")
        summary["open_relaxed"] = hold(motor, log, "open_relaxed", ev["q"], 0.8)
        print(f"open, relaxed:   q = {summary['open_relaxed']['q']:+.4f} rad, tau_est {summary['open_relaxed']['tau']:+.3f}")

        q_cmd, ev = ramp(motor, log, "return", summary["open_relaxed"]["q"], q_start, stop_on_stall=False)
        hold(motor, log, "hold_end", q_start, 0.4)
        summary["returned_to"] = motor.read()[1]
    finally:
        # no further commands: the server brakes the motor where it is
        out = ROOT / "data" / "real" / f"dex1_{args.side}_limits_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        summary["log_columns"] = ["time", "phase", "q_cmd", "q", "dq", "tau_est"]
        summary["log"] = log
        out.write_text(json.dumps(summary))
        print(f"stopped publishing; log -> {out.relative_to(ROOT)}")

    travel = summary["open_relaxed"]["q"] - summary["closed_relaxed"]["q"]
    print(f"\nmotor travel between the stops: {travel:.4f} rad "
          f"(firmware limitation_range {FIRMWARE_RANGE:.4f} rad, xr_teleoperate Q_OPEN 5.4 rad); "
          f"returned to {summary['returned_to']:+.4f} rad")


if __name__ == "__main__":
    main()
