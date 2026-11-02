#!/usr/bin/env python3
"""
Joint-space PD, mirroring the real G1 interface.

Unitree's MJCF ships <motor> (pure torque) actuators, which is correct: the
real rt/arm_sdk takes (q, dq, tau, kp, kd) and closes the PD onboard. So the
sim closes the same loop here, and everything above this layer is identical
sim vs real.

Gains are ballpark for the G1 arm + Dex3; retune against hardware.
"""
import numpy as np, mujoco

GAINS = {          # (kp, kd) by joint-name substring, most specific first
    "hand_":       (2.0,   0.10),   # Dex3 fingers: small, geared, low inertia
    "wrist_":      (25.0,  1.0),
    "elbow":       (60.0,  2.0),
    "shoulder_":   (90.0,  3.0),
    "waist_":     (200.0,  5.0),
    "hip_":       (150.0,  4.0),
    "knee":       (200.0,  5.0),
    "ankle_":     (40.0,   2.0),
}

class JointPD:
    def __init__(self, m):
        self.m = m
        self.jids  = np.array([m.actuator_trnid[i,0] for i in range(m.nu)])
        self.qadr  = m.jnt_qposadr[self.jids]
        self.vadr  = m.jnt_dofadr[self.jids]
        self.kp, self.kd = np.zeros(m.nu), np.zeros(m.nu)
        for i in range(m.nu):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, self.jids[i])
            for key,(p,dv) in GAINS.items():
                if key in n: self.kp[i], self.kd[i] = p, dv; break
            else: self.kp[i], self.kd[i] = 40.0, 2.0
        self.lim = np.abs(m.actuator_forcerange[:,1])
        self.lim[self.lim == 0] = 100.0

    def q(self, d):        return d.qpos[self.qadr].copy()
    def dq(self, d):       return d.qvel[self.vadr].copy()

    def step(self, d, q_des, dq_des=None, tau_ff=None):
        dq_des = np.zeros(self.m.nu) if dq_des is None else dq_des
        tau = self.kp*(q_des - self.q(d)) + self.kd*(dq_des - self.dq(d))
        if tau_ff is not None: tau = tau + tau_ff
        d.ctrl[:] = np.clip(tau, -self.lim, self.lim)
        return d.ctrl
