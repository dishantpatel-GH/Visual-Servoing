"""Fast pelvis-rooted FK + analytic Jacobian for the G1 tracking chain.

yourdfpy is the reference, but at ~1 ms per query a finite-difference Jacobian
(18 queries per tick) would eat 93% of a core and blow the 50 Hz deadline. The
chain from pelvis to the tool is short and fixed, so parse it once out of the
URDF and evaluate it in plain numpy.

Geometric Jacobian, revolute joints only:

    d(p_tool)/dq_i = z_i x (p_tool - p_i)
    d(axis)/dq_i   = z_i x axis

with z_i the joint axis and p_i the joint origin, both in the pelvis frame from
the same forward pass. One pass gives pose and Jacobian together.

Validated against yourdfpy, which is itself validated against cuRobo and the
MJCF at 0.000 mm (g1_l4/test_fk_gate.py).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

URDF = Path("/home/dishant/g1_ws/cumotion/curobo/curobo/content/assets/robot/g1/"
            "g1_29dof_with_hand_rev_1_0.urdf")


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = (np.cos(r), np.sin(r), np.cos(p),
                              np.sin(p), np.cos(y), np.sin(y))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp,     cp * sr,                cp * cr]])


def _T(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


class ChainFK:
    """FK for one serial chain base_link -> tool_link."""

    def __init__(self, tool_link: str, base_link: str = "pelvis", urdf=URDF):
        root = ET.parse(urdf).getroot()
        joints = {}
        for j in root.findall("joint"):
            child = j.find("child").get("link")
            o = j.find("origin")
            if o is not None:
                xyz = np.array([float(v) for v in (o.get("xyz") or "0 0 0").split()])
                rpy = np.array([float(v) for v in (o.get("rpy") or "0 0 0").split()])
            else:
                xyz, rpy = np.zeros(3), np.zeros(3)
            ax = j.find("axis")
            axis = (np.array([float(v) for v in ax.get("xyz").split()])
                    if ax is not None else np.zeros(3))
            joints[child] = dict(name=j.get("name"), type=j.get("type"),
                                 parent=j.find("parent").get("link"),
                                 child=child,
                                 T=_T(_rpy(*rpy), xyz), axis=axis)

        # walk up from the tool to the base
        chain, link = [], tool_link
        while link != base_link:
            if link not in joints:
                raise ValueError(f"{link} has no parent joint; "
                                 f"{base_link} is not an ancestor of {tool_link}")
            chain.append(joints[link])
            link = joints[link]["parent"]
        self.links = list(reversed(chain))
        self.joint_names = [l["name"] for l in self.links if l["type"] == "revolute"]
        self.n = len(self.joint_names)
        self.tool_offset = np.zeros(3)      # extra tool point in the tool frame

    def set_tool_offset(self, xyz):
        self.tool_offset = np.asarray(xyz, float)
        return self

    def forward(self, q, want_jac=False):
        """Returns (p_tool, R_tool[, J]) in the base frame.

        q: dict name->angle, or an array in self.joint_names order.
        J is 6 x n: rows 0:3 are d(p_tool)/dq, rows 3:6 the angular columns z_i.
        """
        if not isinstance(q, dict):
            q = dict(zip(self.joint_names, np.asarray(q, float)))
        T = np.eye(4)
        zs, ps = [], []
        for l in self.links:
            T = T @ l["T"]
            if l["type"] == "revolute":
                a = float(q.get(l["name"], 0.0))
                ax = l["axis"]
                K = np.array([[0, -ax[2], ax[1]],
                              [ax[2], 0, -ax[0]],
                              [-ax[1], ax[0], 0]])
                R = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)
                zs.append(T[:3, :3] @ ax)
                ps.append(T[:3, 3].copy())
                T = T @ _T(R, np.zeros(3))
        R_tool = T[:3, :3]
        p_tool = T[:3, 3] + R_tool @ self.tool_offset
        if not want_jac:
            return p_tool, R_tool
        J = np.zeros((6, self.n))
        for i, (z, p) in enumerate(zip(zs, ps)):
            J[:3, i] = np.cross(z, p_tool - p)
            J[3:, i] = z
        return p_tool, R_tool, J


if __name__ == "__main__":
    import time

    from base_estimator import Kin

    TOOL = "right_wrist_yaw_link"
    ch = ChainFK(TOOL)
    print(f"chain pelvis -> {TOOL}: {ch.n} revolute joints")
    print("  ", ch.joint_names)

    ref = Kin()
    rng = np.random.default_rng(0)
    worst_p = worst_r = 0.0
    for _ in range(20):
        q = rng.uniform(-1.0, 1.0, ch.n)
        p, R = ch.forward(q)
        ref.set(ch.joint_names, q)
        Tr = ref.T(TOOL)
        worst_p = max(worst_p, np.linalg.norm(p - Tr[:3, 3]) * 1000)
        worst_r = max(worst_r, np.degrees(np.arccos(np.clip(
            (np.trace(R.T @ Tr[:3, :3]) - 1) / 2, -1, 1))))
    print(f"vs yourdfpy: worst pos {worst_p:.6f} mm | worst rot {worst_r:.6f} deg")

    q = rng.uniform(-0.8, 0.8, ch.n)
    p0, _, J = ch.forward(q, want_jac=True)
    Jfd = np.zeros((3, ch.n))
    for i in range(ch.n):
        qq = q.copy()
        qq[i] += 1e-6
        Jfd[:, i] = (ch.forward(qq)[0] - p0) / 1e-6
    print(f"analytic vs FD Jacobian: max diff {np.abs(J[:3] - Jfd).max():.3e}")

    N = 2000
    t0 = time.perf_counter()
    for _ in range(N):
        ch.forward(q, want_jac=True)
    dt = (time.perf_counter() - t0) / N
    print(f"\nFK+Jacobian: {dt*1000:.3f} ms  -> {1/dt:.0f} /s")
    print(f"method 3 at 50 Hz needs 2 of these per tick = "
          f"{2*50*dt*100:.2f}% of one core")
