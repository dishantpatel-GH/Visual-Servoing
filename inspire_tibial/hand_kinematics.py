#!/usr/bin/env python3
"""
Forward kinematics for the Inspire FTP hand, read from the URDF rather than
transcribed, so it cannot drift from the robot description.

The hand is tendon driven and the URDF says so with 12 mimic joints, which means
each finger is ONE commanded angle even though it shows four links:

    thumb opposition  right_thumb_1_joint   [0, 1.1641]   independent
    thumb curl        right_thumb_2_joint   [0, 0.5864]   drives thumb_3, thumb_4
                          thumb_3 = 0.8024 * thumb_2
                          thumb_4 = 0.9487 * thumb_3
    index curl        right_index_1_joint   [0, 1.4381]   drives index_2
                          index_2 = 1.0843 * index_1

Treating those as four free joints would invent poses the hand cannot reach, so
mimic is resolved here and only the drivers are ever set.

The fingertips are taken as the distal force-sensor frames, which is where the
hand actually touches things: right_thumb_force_sensor_4 on thumb_4 and
right_index_force_sensor_3 on index_2. Using the link origins instead would put
the tip about a centimetre short, inside the finger.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET

import numpy as np

URDF = os.environ.get(
    "G1_INSPIRE_URDF",
    "/home/dishant/Documents/unitree_ros/robots/g1_description/"
    "g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf")

THUMB_TIP = "right_thumb_force_sensor_4"
INDEX_TIP = "right_index_force_sensor_3"
WRIST = "right_wrist_yaw_link"
PALM = "right_base_link"


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp,     cp * sr,                cp * cr]])


def axis_angle_to_R(axis, th):
    a = np.asarray(axis, float)
    n = np.linalg.norm(a)
    if n < 1e-12:
        return np.eye(3)
    a = a / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


class Hand:
    """The URDF's joint graph, with mimic resolved and FK on demand."""

    def __init__(self, urdf=URDF):
        self.path = urdf
        root = ET.parse(urdf).getroot()
        self.joints = {}
        for j in root.findall("joint"):
            name = j.get("name")
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0").split())] if o is not None else [0, 0, 0]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0").split())] if o is not None else [0, 0, 0]
            ax = j.find("axis")
            axis = [float(v) for v in ax.get("xyz").split()] if ax is not None else [0, 0, 1]
            lim = j.find("limit")
            m = j.find("mimic")
            self.joints[name] = dict(
                name=name, type=j.get("type"),
                parent=j.find("parent").get("link"), child=j.find("child").get("link"),
                xyz=np.array(xyz, float), R=rpy_to_R(*rpy), axis=np.array(axis, float),
                lower=float(lim.get("lower")) if lim is not None else 0.0,
                upper=float(lim.get("upper")) if lim is not None else 0.0,
                mimic=(m.get("joint"), float(m.get("multiplier", 1.0)),
                       float(m.get("offset", 0.0))) if m is not None else None)
        self.by_child = {j["child"]: j for j in self.joints.values()}

    # -- joint values -------------------------------------------------------
    def resolve(self, drivers: dict) -> dict:
        """Driver angles -> every joint angle, following mimic chains."""
        q = dict(drivers)
        for _ in range(4):                      # chains here are at most 3 deep
            for j in self.joints.values():
                if j["mimic"] is None:
                    continue
                src, mul, off = j["mimic"]
                if src in q:
                    q[j["name"]] = q[src] * mul + off
        return q

    def clamp(self, name, v):
        j = self.joints[name]
        return float(np.clip(v, j["lower"], j["upper"]))

    # -- kinematics ---------------------------------------------------------
    def chain(self, link, stop):
        """Joints from `stop` down to `link`, parent first."""
        out = []
        cur = link
        while cur != stop:
            j = self.by_child.get(cur)
            if j is None:
                raise ValueError(f"{link} is not a descendant of {stop}")
            out.append(j)
            cur = j["parent"]
        return out[::-1]

    def fk(self, link, q, stop=WRIST):
        """4x4 pose of `link` in `stop`'s frame."""
        T = np.eye(4)
        for j in self.chain(link, stop):
            L = np.eye(4)
            L[:3, :3] = j["R"]
            L[:3, 3] = j["xyz"]
            if j["type"] in ("revolute", "continuous"):
                A = np.eye(4)
                A[:3, :3] = axis_angle_to_R(j["axis"], q.get(j["name"], 0.0))
                L = L @ A
            T = T @ L
        return T

    # -- the two things this file exists to answer --------------------------
    def tips(self, thumb_rot, thumb_curl, index_curl, stop=WRIST):
        q = self.resolve({"right_thumb_1_joint": self.clamp("right_thumb_1_joint", thumb_rot),
                          "right_thumb_2_joint": self.clamp("right_thumb_2_joint", thumb_curl),
                          "right_index_1_joint": self.clamp("right_index_1_joint", index_curl)})
        return (self.fk(THUMB_TIP, q, stop)[:3, 3], self.fk(INDEX_TIP, q, stop)[:3, 3])

    def opening(self, thumb_rot, thumb_curl, index_curl, stop=WRIST):
        a, b = self.tips(thumb_rot, thumb_curl, index_curl, stop)
        return float(np.linalg.norm(a - b))

    def tcp(self, thumb_rot, thumb_curl, index_curl, stop=WRIST):
        """
        Midpoint of the two pads, and a frame in the SAME convention the rest of
        this codebase uses for a gripper:

            +X  approach -- the way the hand advances onto the part
            +Y  closing  -- thumb pad to index pad, the axis a grasp width spans
            +Z  X cross Y

        This matters beyond tidiness. teleop's tilt takes the approach axis as
        R[:, 0] and its roll turns about the same column, so a frame that put the
        closing direction in +Z made i/k tilt about the wrong axis and j/l roll
        about the wrong one. Matching the convention is what makes those keys
        mean what they say.

        Approach is taken as the outward direction from the palm to the pinch,
        with the closing component removed, so it stays put as the fingers curl
        rather than spinning about the pinch axis.
        """
        a, b = self.tips(thumb_rot, thumb_curl, index_curl, stop)
        p = (a + b) / 2.0
        y = b - a
        n = np.linalg.norm(y)
        if n < 1e-9:
            return p, np.eye(3)
        y = y / n
        q = self.resolve({"right_thumb_1_joint": thumb_rot,
                          "right_thumb_2_joint": thumb_curl,
                          "right_index_1_joint": index_curl})
        palm = self.fk(PALM, q, stop)[:3, 3]
        x = p - palm                               # outward, palm -> pinch
        x = x - np.dot(x, y) * y
        if np.linalg.norm(x) < 1e-6:               # pinch sits on the palm origin
            x = self.fk(PALM, q, stop)[:3, 0]
            x = x - np.dot(x, y) * y
        x = x / np.linalg.norm(x)
        return p, np.column_stack([x, y, np.cross(x, y)])
