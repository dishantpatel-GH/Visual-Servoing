#!/usr/bin/env python3
"""
The automatic approach, solved by cuRobo: batch IK over every candidate camera
pose at once, then a planned, collision-free route to the one it picks.

    ~/miniforge3/envs/curobo/bin/python teleop/curobo_approach.py        # checks
    ~/miniforge3/envs/curobo/bin/python teleop/curobo_approach.py --plan # do it once

RUN IN THE curobo ENV. teleop/curobo_robot.py builds the robot this uses.

WHAT CHANGED, AND WHAT DID NOT
What carries over from the mink version, unchanged, because none of it depends
on the solver:
    the scene and its props        teleop/approach_scene.py
    depth -> obstacle voxels       teleop/approach_ik.py, scene_points /
                                   obstacle_boxes, with the robot masked out of
                                   its own depth image
    the roll-invariant view gate   teleop/approach_ik.py, view_quality
    the rest pose                  the left arm's home pose, mirrored

What cuRobo replaces:
    the reachability screen   mink solved one pose per 130 ms from a single
                              seed, serially. That cost 30 s a search and, far
                              worse, it MISSED poses: measured over 60 framed
                              candidates, one seed found 5 and eight seeds
                              found 13. cuRobo solves the whole candidate set
                              in one batched call with 32 seeds each.
    the up/across/in route    hand-written via-points, because mink cannot
                              route around anything -- a straight line from the
                              rest pose passes 2 mm from the table and it jams
                              360 mm short. MotionPlanner plans properly.

FRAMES: cuRobo's base_link is `pelvis`, and MuJoCo welds the pelvis at
(0, 0, 0.793) with no rotation, so the two worlds differ by a PURE Z OFFSET and
nothing else. It is read from the MuJoCo model at runtime rather than written
down, and selfcheck() compares forward kinematics between the two to prove the
whole chain agrees -- if that check passes, every obstacle is where both
solvers think it is.

ONLY THE RIGHT ARM MOVES. The other 26 joints are locked at the values the
MuJoCo home keyframe gives them, for the same reason the visual servo freezes
them: re-reading the waist feeds its encoder noise into the arm.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mujoco

from teleop import approach_scene as AS
from teleop import curobo_robot as CR

ARM_JOINTS = [f"right_{j}_joint" for j in AS.JOINT_ORDER]
CAM_FRAME = CR.CAM_LINK
NUM_SEEDS = 32
POS_TOL = 0.005
ROT_TOL = 0.05

# LBFGS ALONE, NOT cuRobo's DEFAULT particle+LBFGS. Measured over 240 gated
# candidates on this robot:
#
#   lbfgs           32/240 reachable   25.1 ms/pose   0.91 GiB peak
#   particle+lbfgs  33/240 reachable   37.0 ms/pose   4.48 GiB peak
#
# The sampling stage finds one extra pose out of 240 for 1.5x the time and 5x
# the memory. cuRobo's own motion planner configures its IK stage this way too.
#
# (An earlier version of this note blamed memory alone, from a measurement
# taken while the script was accidentally running TWICE on one GPU -- see the
# __main__ guard note in the trial runner. The conclusion survived the
# correction; the reasoning did not.)
IK_OPTIMIZERS = ["ik/lbfgs_ik.yml"]
MAX_BATCH = 1024

# How far from an obstacle the planner starts pushing back. cuRobo's default
# is 2.5 mm, which only keeps the arm out of things -- measured against
# MuJoCo's real meshes, one route came out 3.4 mm from the table. That is
# positive, and useless: the arm arrives with 20-30 mm of error and cannot see
# what it is about to touch. 25 mm asks for a real standoff instead of a
# technically-clear one.
ACTIVATION_M = 0.025


def pelvis_offset(base_xml=AS.BASE_XML):
    """
    MuJoCo world -> cuRobo (pelvis) world. Measured from the model, not assumed.

    Raises if the pelvis is ever rotated or moved sideways, because then this
    is no longer a translation and every obstacle would land somewhere wrong
    while still looking plausible.
    """
    m = mujoco.MjModel.from_xml_path(str(base_xml))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    p = np.array(d.body("pelvis").xpos, float)
    R = np.array(d.body("pelvis").xmat, float).reshape(3, 3)
    if not np.allclose(R, np.eye(3), atol=1e-6) or abs(p[0]) > 1e-6 or abs(p[1]) > 1e-6:
        raise SystemExit(
            f"the pelvis is no longer a pure z offset in the MuJoCo model "
            f"(pos {p}, rotated {not np.allclose(R, np.eye(3), atol=1e-6)}); "
            f"the frame conversion in this file assumes it is")
    return p


def to_curobo(p_world, offset):
    """A MuJoCo world point in cuRobo's pelvis frame."""
    return np.asarray(p_world, float) - np.asarray(offset, float)


def to_mujoco(p_curobo, offset):
    return np.asarray(p_curobo, float) + np.asarray(offset, float)


def lock_joints(base_xml=AS.BASE_XML):
    """
    Every joint except the right arm, at its MuJoCo home-keyframe value.

    Taken from the model so the two agree by construction. A joint cuRobo knows
    about but MuJoCo does not is locked at 0 and reported.
    """
    import yaml
    m = mujoco.MjModel.from_xml_path(str(base_xml))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    cfg = yaml.safe_load(Path(CR.CONFIG_OUT).read_text())
    kin = cfg["robot_cfg"]["kinematics"] if "robot_cfg" in cfg else cfg["kinematics"]
    out, missing = {}, []
    for j in kin["cspace"]["joint_names"]:
        if j in ARM_JOINTS:
            continue
        try:
            out[j] = float(d.qpos[m.jnt_qposadr[m.joint(j).id]])
        except (KeyError, ValueError):
            out[j] = 0.0
            missing.append(j)
    return out, missing


def robot_cfg(lock=None, base_xml=AS.BASE_XML):
    """Our robot config with everything but the right arm locked."""
    import yaml
    cfg = yaml.safe_load(Path(CR.CONFIG_OUT).read_text())
    kin = cfg["robot_cfg"]["kinematics"] if "robot_cfg" in cfg else cfg["kinematics"]
    kin["lock_joints"] = lock if lock is not None else lock_joints(base_xml)[0]
    return cfg


def scene_from_boxes(boxes, offset, name="depth"):
    """
    Our depth voxels as a cuRobo scene.

    The same boxes the mink version used, moved into the pelvis frame. Cuboids
    rather than cuRobo's own voxel type, so that what the planner avoids is
    exactly what teleop/approach_ik.obstacle_boxes produced and the two
    pipelines stay comparable.
    """
    cub = {}
    for i, (c, h) in enumerate(boxes):
        p = to_curobo(c, offset)
        cub[f"{name}_{i}"] = {"dims": [float(2 * h[0]), float(2 * h[1]), float(2 * h[2])],
                              "pose": [float(p[0]), float(p[1]), float(p[2]),
                                       1.0, 0.0, 0.0, 0.0]}
    return {"cuboid": cub}


class CuroboApproach:
    """IK and planning for the blind approach, against the depth's obstacles."""

    def __init__(self, boxes=(), base_xml=AS.BASE_XML, max_batch=MAX_BATCH,
                 num_seeds=NUM_SEEDS, planner=True, optimizer_configs=IK_OPTIMIZERS,
                 obstacles_in_ik=False, scene=None, lock=None):
        # `scene` overrides `boxes`: it is a ready-made cuRobo Scene, which is
        # how teleop/curobo_esdf.py hands over an ESDF built natively from the
        # head camera's depth instead of our fitted cuboids. Everything
        # downstream -- IK, planner, tolerances -- is identical either way, so
        # the two obstacle models can be compared with nothing else changing.
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg

        self.offset = pelvis_offset(base_xml)
        if lock is not None:
            # The REAL robot's waist, legs and left arm are wherever they
            # actually are, not at the MuJoCo home keyframe. Locking them at
            # measured values matters: the torso carries the head camera and
            # is the thing the right arm is most likely to hit.
            self.lock, missing = dict(lock), []
        else:
            self.lock, missing = lock_joints(base_xml)
        if missing:
            print(f"[curobo] {len(missing)} joint(s) not in the MuJoCo model, "
                  f"locked at 0: {missing}")
        self.cfg = robot_cfg(self.lock, base_xml)
        self.max_batch = int(max_batch)
        self._arm_cols = None
        if scene is not None:
            self.scene = scene
        else:
            self.scene = scene_from_boxes(boxes, self.offset) if len(boxes) else None
        # THE IK DOES NOT GET THE OBSTACLES, the planner does. IK is asked one
        # question -- can the arm hold the camera there -- and the planner is
        # the authority on collisions, because it has to validate the whole
        # route anyway. Giving IK all 770 voxels as well took it from 25 ms a
        # pose to 237, which is 4 minutes of search for nothing: a pose that
        # stands inside something is rejected moments later when no route to
        # it can be planned.
        self.ik_scene = self.scene if obstacles_in_ik else None
        self.n_boxes = len(boxes)
        t0 = time.time()
        self.ik = InverseKinematics(InverseKinematicsCfg.create(
            robot=self.cfg, scene_model=self.ik_scene, num_seeds=num_seeds,
            max_batch_size=int(max_batch), position_tolerance=POS_TOL,
            orientation_tolerance=ROT_TOL, optimizer_configs=list(optimizer_configs)))
        self.joint_names = list(self.ik.joint_names) if hasattr(self.ik, "joint_names") else ARM_JOINTS
        self.t_build_ik = time.time() - t0
        self.planner = None
        if planner:
            from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
            t0 = time.time()
            self.planner = MotionPlanner(MotionPlannerCfg.create(
                robot=self.cfg, scene_model=self.scene,
                graph_planner_algorithm="rrt", position_tolerance=POS_TOL,
                orientation_tolerance=ROT_TOL,
                optimizer_collision_activation_distance=ACTIVATION_M))
            # Without this the FIRST plan pays for compiling the trajopt
            # kernels -- 21 s of the 21.2 s a plan appeared to take.
            self.planner.warmup(enable_graph=True, num_warmup_iterations=2)
            self.t_build_planner = time.time() - t0

    # -- IK -------------------------------------------------------------------

    def joint_limits(self):
        """(lower, upper) for the joints cuRobo exposes, in its own order."""
        import yaml
        cfg = yaml.safe_load(Path(CR.CONFIG_OUT).read_text())
        kin = cfg["robot_cfg"]["kinematics"] if "robot_cfg" in cfg else cfg["kinematics"]
        import yourdfpy
        u = yourdfpy.URDF.load(kin["urdf_path"] if Path(kin["urdf_path"]).is_absolute()
                               else str(CR.URDF_OUT), build_scene_graph=False,
                               load_meshes=False)
        lo, hi = [], []
        for n in self.joint_names:
            j = u.joint_map[n]
            lo.append(float(j.limit.lower))
            hi.append(float(j.limit.upper))
        return np.array(lo), np.array(hi)

    def batch_ik(self, eyes, aims, rolls_deg=None):
        """
        Solve, in ONE call, for the arm holding the camera at each eye point
        looking at the matching aim point.

        Roll is left free, which is the whole reason this is cheap enough to do
        exhaustively: a full 6-DoF pose per candidate would pin the wrist for no
        benefit (the operator does not care how the image is rolled, and nor
        does the tracker), and measured against mink it cost 3-13x the
        reachable poses.

        cuRobo targets a full pose, so the roll freedom is had by generating one
        candidate pose per roll and letting the batch sort it out -- at
        0.03 ms a pose that is free, where for mink it was the dominant cost.

        Returns (success, q, eye_index).
        """
        import torch
        from curobo.types import GoalToolPose, Pose

        eyes = np.asarray(eyes, float)
        aims = np.asarray(aims, float)
        q_all, ok_all = [], []
        pos, quat = [], []
        rolls = np.zeros(len(eyes)) if rolls_deg is None else np.asarray(rolls_deg, float)
        for eye, aim, roll in zip(eyes, aims, rolls):
            T = AS.look_at(to_curobo(eye, self.offset), to_curobo(aim, self.offset),
                           roll_deg=float(roll))
            pos.append(T[:3, 3])
            quat.append(_quat_wxyz(T[:3, :3]))
        pos = np.asarray(pos)
        quat = np.asarray(quat)
        # Chunked, because the fine grid asks for ~17000 poses at once and the
        # solver is built with a fixed max_batch_size -- and because every pose
        # carries num_seeds parallel problems, so an unbounded batch is also an
        # unbounded claim on 8 GB of GPU.
        oks, qs = [], []
        n = int(self.max_batch)
        for a in range(0, len(pos), n):
            b = min(a + n, len(pos))
            p = torch.tensor(pos[a:b], device="cuda", dtype=torch.float32)
            qq = torch.tensor(quat[a:b], device="cuda", dtype=torch.float32)
            res = self.ik.solve_pose(GoalToolPose.from_poses(
                {CAM_FRAME: Pose(position=p, quaternion=qq)}, num_goalset=1))
            # js_solution carries ALL 33 cspace joints, locked ones included,
            # not just the 7 the solver exposes -- so it is sliced by NAME
            # rather than by position. They happen to come first today; that
            # is not something to rely on.
            js = res.js_solution
            sol = js.position
            sol = sol.reshape(-1, sol.shape[-1])
            if self._arm_cols is None:
                jn = list(js.joint_names)
                self._arm_cols = [jn.index(n) for n in self.joint_names]
            oks.append(res.success.flatten().cpu().numpy())
            qs.append(sol[:, self._arm_cols].cpu().numpy())
        return np.concatenate(oks), np.concatenate(qs), None

    # -- planning -------------------------------------------------------------

    def plan_to(self, q_goal, q_start, max_attempts=4):
        """A collision-free trajectory from q_start to q_goal, in joint space."""
        import torch
        from curobo.types import JointState
        js = lambda q: JointState.from_position(
            torch.tensor(np.asarray(q, float)[None, :], device="cuda",
                         dtype=torch.float32),
            joint_names=self.planner.joint_names)
        t0 = time.time()
        r = self.planner.plan_cspace(js(q_goal), js(q_start), max_attempts=max_attempts)
        dt = time.time() - t0
        if r is None or not bool(r.success.any()):
            return None, {"seconds": dt, "ok": False}
        traj = r.get_interpolated_plan()
        if traj.position.ndim == 4:
            traj = traj[:, 0]
        q = traj.position[0].cpu().numpy()
        return q, {"seconds": dt, "ok": True, "steps": len(q),
                   "source": getattr(r, "trajectory_source", "?")}


def _quat_wxyz(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


# --- the whole approach -------------------------------------------------------

# Rolls to offer the batch. The visibility gate is roll-INVARIANT (it asks for
# the plate to lie inside the cone that is in shot at any roll), so roll is
# free as far as seeing the plate goes -- but cuRobo targets a full pose, so
# each roll has to be handed over as its own candidate. With mink that was
# unaffordable and the roll was pinned at 0, which cost 3-13x the reachable
# poses. At 0.03 ms a solve it is free, so the wrist gets its freedom back.
ROLLS_DEG = (0.0, 90.0, 180.0, -90.0)


def plan_approach(app, T_world_plate, q_start, ranges=None, azimuths_deg=None,
                  elevations_deg=None, rolls_deg=ROLLS_DEG, aim=(0.0, 0.0, 0.0),
                  margin_px=AS.MARGIN_PX, rng=AS.RANGE_M, err_pos=AS.ERR_POS_M,
                  err_rot_deg=AS.ERR_ROT_DEG, tries=12, verbose=True):
    """
    Choose a pose the wrist camera can see the plate from, and plan the way
    there. Returns a dict, or None if nothing worked.

    The grid is FINE, which it could not be before: 1920 eye points against the
    360 the mink version had to settle for, because a reachability screen that
    cost 0.13 s a pose made anything larger take minutes.

    Nothing is scored on the view. Seeing the plate is a gate -- the operator's
    requirement is that the camera sees it inside 50 cm, and a pose that does
    that is as good as any other that does. What is left to choose on is
    joint-limit margin, because the servo still has to MOVE after it arrives,
    and a pose against a joint stop frames the plate perfectly and then cannot
    servo towards it. Clearance needs no scoring here: the planner will not
    return a trajectory that collides, and the spheres already carry an 8 mm
    buffer.
    """
    t0 = time.time()
    # A COARSE GRID ON PURPOSE. The fine one (2904 eye points x 8 rolls =
    # 16752 poses) takes 185 s to solve and buys nothing: measured back on the
    # mink version, a 96-pose grid and a 1200-pose grid picked different poses
    # of equal worth. Seeing the plate is a gate, not a contest, so the grid
    # only has to be dense enough that SOME pose passes it.
    ranges = np.arange(0.18, rng[1] - 0.04, 0.060) if ranges is None else ranges
    azimuths_deg = np.arange(-180, 180, 30.0) if azimuths_deg is None else azimuths_deg
    # Down to 0 deg, not 15. The camera sits 52 deg pitched looking BACK at the
    # jaws, so reaching the arm FORWARD past the plate aims it back and down at
    # the part -- a different way to see it than holding the arm up high and
    # pitching over, and easier on the shoulder. Starting the grid at 15 deg
    # left that whole region out, so every pose the search could offer was the
    # high one. The collision model decides which of them survive.
    elevations_deg = np.arange(0.0, 86.0, 15.0) if elevations_deg is None else elevations_deg
    perturb = AS.perturbations(err_pos, err_rot_deg)
    centre = np.asarray(T_world_plate, float)[:3, 3] + np.asarray(aim, float)

    # 1. the gate, on eye POSITIONS -- roll does not enter it
    eyes = []
    for r in ranges:
        for az in azimuths_deg:
            for el in elevations_deg:
                ca, sa = np.cos(np.radians(az)), np.sin(np.radians(az))
                ce, se = np.cos(np.radians(el)), np.sin(np.radians(el))
                eye = centre + r * np.array([ce * ca, ce * sa, se])
                v = AS.view_quality(eye, T_world_plate, perturb, margin_px, rng,
                                    aim=centre)
                if v["ok"]:
                    eyes.append({"eye": eye, "key": (float(r), float(az), float(el)),
                                 "view": v})
    n_grid = len(ranges) * len(azimuths_deg) * len(elevations_deg)
    t_gate = time.time() - t0
    if not eyes:
        if verbose:
            print(f"[plan] {n_grid} eye points, NONE can see the plate over the "
                  f"error ball. The plate may be out of the D405's range.")
        return None

    # 2. one goal pose per (eye, roll), solved in ONE batched call
    t1 = time.time()
    E = np.array([e["eye"] for e in eyes])
    E = np.repeat(E, len(rolls_deg), axis=0)
    rolls = np.tile(np.asarray(rolls_deg, float), len(eyes))
    aims = np.repeat(centre[None, :], len(E), axis=0)
    ok, q, _ = app.batch_ik(E, aims, rolls)
    t_ik = time.time() - t1
    if verbose:
        print(f"[plan] {n_grid} eye points -> {len(eyes)} see the plate over the "
              f"whole +/-{err_pos*1000:.0f} mm / +/-{err_rot_deg:.0f} deg error "
              f"ball   ({t_gate:.1f} s)")
        print(f"[plan] {len(E)} poses ({len(eyes)} x {len(rolls_deg)} rolls) solved "
              f"in one batch: {int(ok.sum())} reachable   ({t_ik:.2f} s, "
              f"{1000*t_ik/max(len(E),1):.3f} ms/pose)")
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        if verbose:
            print("[plan] none of them is reachable.")
        return None

    # 3. prefer room to move afterwards
    lo, hi = app.joint_limits()
    margin = np.minimum(q[idx] - lo, hi - q[idx]).min(axis=1)
    order = idx[np.argsort(-margin)]

    # 4. plan to the best that plans
    for rank, j in enumerate(order[:tries]):
        traj, info = app.plan_to(q[j], q_start)
        if traj is None:
            continue
        e = eyes[j // len(rolls_deg)]
        r_, az, el = e["key"]
        out = {"q": q[j], "traj": traj, "eye": E[j], "roll_deg": float(rolls[j]),
               "key": e["key"], "view": e["view"],
               "margin_rad": float(np.minimum(q[j] - lo, hi - q[j]).min()),
               "plan": info, "rank": rank, "n_eyes": len(eyes),
               "n_poses": int(len(E)), "n_reachable": int(ok.sum()),
               "seconds": time.time() - t0, "t_gate": t_gate, "t_ik": t_ik}
        if verbose:
            print(f"[plan] CHOSEN: {r_*1000:.0f} mm from the plate, azimuth "
                  f"{az:+.0f} deg, elevation {el:+.0f} deg, roll "
                  f"{out['roll_deg']:+.0f} deg   (candidate {rank+1} tried)")
            print(f"[plan]   the plate stays in shot at {e['view']['z_min']*1000:.0f}"
                  f"-{e['view']['z_max']*1000:.0f} mm, {e['view']['margin_deg']:.1f} deg "
                  f"inside the cone, over the whole error ball")
            print(f"[plan]   joint margin {out['margin_rad']:.2f} rad; route "
                  f"{info['steps']} steps via {info['source']} in "
                  f"{info['seconds']:.2f} s")
            print(f"[plan]   total {out['seconds']:.1f} s")
        return out
    if verbose:
        print(f"[plan] {int(ok.sum())} poses are reachable but none of the top "
              f"{tries} could be planned to.")
    return None


# --- checks -------------------------------------------------------------------

def selfcheck():
    ok = True

    def say(good, label, detail=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"  [{'ok ' if good else 'FAIL'}] {label}" + (f"   {detail}" if detail else ""))

    print("=== frames ===")
    off = pelvis_offset()
    say(abs(off[2] - 0.793) < 1e-6 and abs(off[0]) < 1e-9 and abs(off[1]) < 1e-9,
        "MuJoCo world -> cuRobo pelvis frame is a pure z offset",
        f"{np.round(off, 4)}")

    lock, missing = lock_joints()
    say(len(lock) >= 20 and not any(j in lock for j in ARM_JOINTS),
        f"{len(lock)} joints locked, none of them the right arm's",
        f"{len(missing)} not in the MuJoCo model" if missing else "")

    print("\n=== the robot agrees with MuJoCo ===")
    app = CuroboApproach(boxes=(), planner=False)
    say(True, "IK built", f"{app.t_build_ik:.1f} s, tool frames {app.ik.tool_frames}")

    # FK at the rest pose, both ways. This is the check that matters: if the
    # camera is in the same place in both models, every obstacle is too.
    m = mujoco.MjModel.from_xml_path(str(AS.BASE_XML))
    path, _ = AS.build()
    ms = mujoco.MjModel.from_xml_path(str(path))
    ds = mujoco.MjData(ms)
    mujoco.mj_resetDataKeyframe(ms, ds, 0)
    q_rest = AS.rest_arm_q(ms)
    AS.set_arm_q(ms, ds, q_rest)
    T_mj = AS.pose(ds.body("right_hand_cam_optical").xpos,
                   ds.body("right_hand_cam_optical").xmat)

    import torch
    from curobo.types import JointState
    names = list(app.ik.joint_names)
    qv = np.array([q_rest[ARM_JOINTS.index(n)] if n in ARM_JOINTS else app.lock.get(n, 0.0)
                   for n in names], float)
    st = app.ik.kinematics.compute_kinematics(JointState.from_position(
        torch.tensor(qv[None, :], device="cuda", dtype=torch.float32), joint_names=names))
    # tool_poses.position is (batch, goalset, tool, 3) -- four axes, and
    # indexing it as three silently returns EVERY tool frame instead of one.
    i = list(app.ik.tool_frames).index(CAM_FRAME)
    p_cu = st.tool_poses.position.reshape(-1, len(app.ik.tool_frames), 3)[0, i]
    p_cu = p_cu.cpu().numpy()
    p_mj = to_curobo(T_mj[:3, 3], off)
    d = float(np.linalg.norm(p_cu - p_mj))
    say(d < 1e-3, "the camera lands in the same place in cuRobo and MuJoCo",
        f"{d*1000:.3f} mm apart  (cuRobo {np.round(p_cu*1000,1)}, "
        f"MuJoCo {np.round(p_mj*1000,1)} mm, pelvis frame)")
    say(list(names) == [n for n in names if n in ARM_JOINTS],
        "cuRobo exposes only the right arm's joints", f"{names}")

    print("\n" + ("all checks passed" if ok else "SOMETHING IS WRONG -- read the failures above"))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    sys.exit(0 if selfcheck() else 1)


if __name__ == "__main__":
    main()
