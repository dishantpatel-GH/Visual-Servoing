#!/usr/bin/env python3
"""
The HV1V2's automatic approach, planned by cuRobo: from one look through the
HEAD camera -- its depth image and where it saw the plate -- choose a pose from
which the WRIST camera can see the plate, and plan a collision-free route to it.

    ~/miniforge3/envs/curobo/bin/python hv1v2/curobo_approach.py            # checks
    ~/miniforge3/envs/curobo/bin/python hv1v2/curobo_approach.py \\
        --capture data/hv1v2_approach/capture.npz --out data/hv1v2_approach/plan.json

RUN IN THE curobo ENV. hv1v2/tibial_approach_runner.py starts this as a
subprocess (it lives in the tv env, which has no cuRobo; and the planner holds
most of the 8 GB card until its process exits).

EVERY OBSTACLE COMES FROM THE CAPTURE. Nothing here reads the simulation: the
table, the fixture and anything else in the way are whatever the head camera's
depth image shows, turned into a distance field. The steps, and whose code
each one is:

  1  the robot's own body is removed from the depth image, posed from the
     joint angles in the capture                  teleop/curobo_esdf.RobotMasker
  2  the table is continued past the edges of the picture, because where the
     VIEW ends is not where the table ends       teleop/curobo_esdf.table_extension
  3  the depth becomes a signed distance field, every surface grown by
     --obstacle-margin                           teleop/curobo_esdf.HeadCamEsdf
  4  candidate camera poses around the plate are gated on SEEING it -- the
     whole plate inside the image at any roll, inside the D405's range, and
     still so if the plate is 30 mm / 5 deg from where the head camera put it
                                                 teleop/approach_scene.view_quality
  5  all of them are solved in one batch, and a route is planned to the best
     that plans                                  teleop/curobo_approach.plan_approach

Those are the G1's own functions, imported. What this file supplies is the
robot (hv1v2/curobo_robot.py's spheres, every joint but the right arm locked
where the capture says it is) and one choice the G1 does not make:

  WHICH POSE THAT SEES THE PLATE. The G1 takes the reachable pose with the
  most joint-limit margin, at whatever roll. Here that is not good enough,
  and it was measured, not guessed: with a box on the table the margin rule
  chose a pose 23 deg round and low, the wrist pitch already on its +-30 deg
  stop; the pick servo that ran next turned the hand to line up, the plate
  slid out of the top of the image, and the servo sat waiting for a pose that
  never came. Seeing the plate is the gate; being somewhere the PICK can
  start from is what has to be chosen on.

  So candidates are taken around the taught grasp's own line of sight and
  ranked by how little the servo will have to TURN the hand to reach the
  grasp (then by how far it has to travel), among those with at least
  MIN_MARGIN_DEG left on every joint. From such a pose the servo mostly
  translates along the view it already has, and the plate stays in the
  picture. Only if none of those can be planned to does it fall back to the
  G1's rule -- any pose that sees the plate -- and it says so.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT / "teleop"), str(ROOT), str(HERE)):       # this folder first: see curobo_robot.py
    while p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import mujoco

import curobo_robot as CR                                    # this robot's
from teleop import approach_scene as AS                      # the G1's, solver-agnostic
from teleop import curobo_approach as CA
from teleop import goals
from teleop import hand_cam_mount as mount

IK_XML = HERE / "sim" / "hv1v2_tibial_ik.xml"
RUN_DIR = ROOT / "data" / "hv1v2_approach"
ARM_JOINTS = CR.ARM_JOINTS
OBJECT = "tibial_plate"

DEPTH_MAX_M = 1.6                 # beyond the arm's reach by a wide margin; the floor and walls are not obstacles
OBSTACLE_MARGIN_M = 0.015         # grow every mapped surface by this (the G1's value)
TABLE_THICKNESS_M = 0.04
NEAR_AZ_DEG = (-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0)   # around the taught line of sight
NEAR_EL_DEG = (-15.0, -5.0, 5.0, 15.0, 25.0)
NEAR_ROLL_DEG = (-15.0, 0.0, 15.0)
NEAR_RANGES_M = (0.18, 0.24, 0.30, 0.36)
MIN_MARGIN_DEG = 10.0             # every joint this far from its limit at the goal, so the servo has room to work
TURN_PER_METRE_DEG = 30.0         # ranking: 1 m of travel for the servo counts like this much turning


def pelvis_offset(xml=IK_XML):
    """MuJoCo world -> cuRobo's pelvis frame. A pure translation, or this refuses to go on."""
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    p = np.array(d.body("pelvis").xpos, float)
    R = np.array(d.body("pelvis").xmat, float).reshape(3, 3)
    if not np.allclose(R, np.eye(3), atol=1e-6):
        raise SystemExit("the pelvis is rotated in the MuJoCo model; the frame conversion here assumes it is not")
    return p


def load_cfg():
    import yaml
    cfg = yaml.safe_load(Path(CR.CONFIG_OUT).read_text())
    return cfg, (cfg["robot_cfg"]["kinematics"] if "robot_cfg" in cfg else cfg["kinematics"])


class HvApproach(CA.CuroboApproach):
    """
    The G1's CuroboApproach on this robot's config: batch_ik and plan_to are inherited unchanged,
    only what is built, and where the joint limits are read from, differs.
    """

    def __init__(self, scene=None, lock=None, offset=None, max_batch=CA.MAX_BATCH, num_seeds=CA.NUM_SEEDS,
                 planner=True):
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
        self.offset = pelvis_offset() if offset is None else np.asarray(offset, float)
        self.cfg, kin = load_cfg()
        self.lock = dict(lock or {})
        kin["lock_joints"] = self.lock
        self.max_batch, self._arm_cols = int(max_batch), None
        self.scene, self.ik_scene, self.n_boxes = scene, None, 0     # the IK is not given the obstacles: the planner is
        t0 = time.time()
        self.ik = InverseKinematics(InverseKinematicsCfg.create(
            robot=self.cfg, scene_model=None, num_seeds=num_seeds, max_batch_size=int(max_batch),
            position_tolerance=CA.POS_TOL, orientation_tolerance=CA.ROT_TOL,
            optimizer_configs=list(CA.IK_OPTIMIZERS)))
        self.joint_names = list(self.ik.joint_names)
        self.t_build_ik = time.time() - t0
        self.planner = None
        if planner:
            from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
            t0 = time.time()
            self.planner = MotionPlanner(MotionPlannerCfg.create(
                robot=self.cfg, scene_model=self.scene, graph_planner_algorithm="rrt",
                position_tolerance=CA.POS_TOL, orientation_tolerance=CA.ROT_TOL,
                optimizer_collision_activation_distance=CA.ACTIVATION_M))
            self.planner.warmup(enable_graph=True, num_warmup_iterations=2)
            self.t_build_planner = time.time() - t0

    def joint_limits(self):
        import yourdfpy
        u = yourdfpy.URDF.load(str(CR.URDF_OUT), build_scene_graph=False, load_meshes=False)
        lo = [float(u.joint_map[n].limit.lower) for n in self.joint_names]
        hi = [float(u.joint_map[n].limit.upper) for n in self.joint_names]
        return np.array(lo), np.array(hi)

    def plan_to(self, q_goal, q_start, max_attempts=4):
        """
        A collision-free trajectory from q_start to q_goal, as rows of the SEVEN arm joints in
        self.joint_names order. cuRobo hands the route back with every joint of the robot in it,
        the locked ones included, so the arm's columns are picked out by name.
        """
        import torch
        from curobo.types import JointState
        js = lambda q: JointState.from_position(
            torch.tensor(np.asarray(q, float)[None, :], device="cuda", dtype=torch.float32),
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
        names = list(traj.joint_names)
        if q.shape[1] != len(names):
            raise RuntimeError(f"the route has {q.shape[1]} columns and {len(names)} joint names")
        q = q[:, [names.index(n) for n in self.joint_names]]
        return q, {"seconds": dt, "ok": True, "steps": len(q), "source": getattr(r, "trajectory_source", "?")}

    def sphere_clearance(self, q_arm, field):
        """
        How far the robot's spheres (as planned, buffer included) stand off the mapped surfaces at
        one arm pose. `field` is a GridDistance; the table's unseen slabs are not in it.
        """
        import torch
        from curobo.types import JointState
        js = JointState.from_position(torch.tensor(np.asarray(q_arm, float)[None, :], dtype=torch.float32,
                                                   device="cuda"), joint_names=self.joint_names)
        sph = self.ik.kinematics.compute_kinematics(js).robot_spheres.reshape(-1, 4).detach().cpu().numpy()
        sph = sph[sph[:, 3] > 0.0]
        return float((field(sph[:, :3]) - sph[:, 3]).min())


class GridDistance:
    """
    The map's signed distance at many pelvis-frame points at once (nearest voxel; metres, negative
    inside, +inf outside the mapped volume). teleop/curobo_esdf.HeadCamEsdf.distance_at does the
    same lookup one point at a time, copying the whole grid off the GPU on every call.
    """

    def __init__(self, emap):
        import torch
        vg = emap.voxel_grid()
        f = vg.feature_tensor
        while f.dim() > 3:
            f = f[0]
        self.f = f.detach().cpu().numpy()
        self.vs = float(vg.voxel_size)
        pose = vg.pose
        centre = pose[:3].detach().cpu().numpy().astype(float) if torch.is_tensor(pose) else np.asarray(pose[:3], float)
        self.dims = np.array(self.f.shape)
        self.lo = centre - (self.dims - 1) * self.vs / 2.0

    def __call__(self, P_pelvis):
        idx = np.rint((np.asarray(P_pelvis, float) - self.lo) / self.vs).astype(int)
        inside = np.all((idx >= 0) & (idx < self.dims), axis=1)
        out = np.full(len(idx), np.inf)
        i = idx[inside]
        out[inside] = self.f[i[:, 0], i[:, 1], i[:, 2]]
        return out


def taught_view(T_world_plate):
    """
    Where the camera looks at the plate from at the TAUGHT GRASP, in the terms the candidate grid
    uses: (azimuth deg, elevation deg, roll deg). Azimuth and elevation are of the camera's position
    about the plate's centre in the world; roll is against AS.look_at's roll 0 (image x horizontal).
    """
    T_w_cam = np.asarray(T_world_plate, float) @ np.linalg.inv(goals.load_goal(OBJECT))
    v = T_w_cam[:3, 3] - T_world_plate[:3, 3]
    az = float(np.degrees(np.arctan2(v[1], v[0])))
    el = float(np.degrees(np.arcsin(np.clip(v[2] / np.linalg.norm(v), -1.0, 1.0))))
    T0 = AS.look_at(T_w_cam[:3, 3], T_world_plate[:3, 3], roll_deg=0.0)
    x = T_w_cam[:3, :3][:, 0]
    roll = float(np.degrees(np.arctan2(x @ T0[:3, 1], x @ T0[:3, 0])))
    return az, el, roll, float(np.linalg.norm(v))


def plan_for_the_pick(app, T_world_plate, q_start, tries=12, verbose=True):
    """
    Choose a pose the wrist camera sees the plate from AND the pick servo can start from, and plan
    the way there. Same gate, same batched IK and same planner as teleop/curobo_approach.
    plan_approach, and the same dict back; what differs is the candidates (around the taught line of
    sight) and the order they are tried in (least turning left for the servo, not most joint margin).
    """
    t0 = time.time()
    az0, el0, roll0, _ = taught_view(T_world_plate)
    T_cam_grasp = np.asarray(T_world_plate, float) @ np.linalg.inv(goals.load_goal(OBJECT))
    centre = np.asarray(T_world_plate, float)[:3, 3]
    perturb = AS.perturbations(AS.ERR_POS_M, AS.ERR_ROT_DEG)
    eyes = []
    for r in NEAR_RANGES_M:
        for az in (az0 + a for a in NEAR_AZ_DEG):
            for el in sorted({float(np.clip(el0 + e, 5.0, 85.0)) for e in NEAR_EL_DEG}):
                ca, sa, ce, se = np.cos(np.radians(az)), np.sin(np.radians(az)), np.cos(np.radians(el)), np.sin(np.radians(el))
                eye = centre + r * np.array([ce * ca, ce * sa, se])
                v = AS.view_quality(eye, T_world_plate, perturb, AS.MARGIN_PX, AS.RANGE_M, aim=centre)
                if v["ok"]:
                    eyes.append({"eye": eye, "key": (float(r), float(az), float(el)), "view": v})
    n_grid = len(NEAR_RANGES_M) * len(NEAR_AZ_DEG) * len(NEAR_EL_DEG)
    if not eyes:
        if verbose:
            print(f"[plan] {n_grid} eye points near the taught line of sight, none sees the whole plate over the error ball")
        return None
    rolls = [roll0 + r for r in NEAR_ROLL_DEG]
    E = np.repeat(np.array([e["eye"] for e in eyes]), len(rolls), axis=0)
    roll_of = np.tile(np.asarray(rolls, float), len(eyes))
    t1 = time.time()
    ok, q, _ = app.batch_ik(E, np.repeat(centre[None, :], len(E), axis=0), roll_of)
    t_ik = time.time() - t1
    lo, hi = app.joint_limits()
    margin = np.minimum(q - lo, hi - q).min(axis=1)
    # what the servo will have to do from each: turn the camera this much, and carry it this far
    turn = np.empty(len(E))
    for j in range(len(E)):
        Rc = AS.look_at(E[j], centre, roll_deg=float(roll_of[j]))[:3, :3]
        turn[j] = np.degrees(np.arccos(np.clip((np.trace(Rc.T @ T_cam_grasp[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))
    travel = np.linalg.norm(E - T_cam_grasp[:3, 3], axis=1)
    cost = turn + TURN_PER_METRE_DEG * travel
    roomy = ok & (margin >= np.radians(MIN_MARGIN_DEG))
    if verbose:
        print(f"[plan] {n_grid} eye points near the taught line of sight -> {len(eyes)} see the plate over the whole "
              f"+/-{AS.ERR_POS_M*1000:.0f} mm / +/-{AS.ERR_ROT_DEG:.0f} deg error ball")
        print(f"[plan] {len(E)} poses ({len(eyes)} x {len(rolls)} rolls) solved in one batch: {int(ok.sum())} reachable, "
              f"{int(roomy.sum())} of them with {MIN_MARGIN_DEG:.0f} deg left on every joint   ({t_ik:.1f} s)")
    pool = np.flatnonzero(roomy) if roomy.any() else np.flatnonzero(ok)
    if pool.size == 0:
        return None
    order = pool[np.argsort(cost[pool])]
    for rank, j in enumerate(order[:tries]):
        traj, info = app.plan_to(q[j], q_start)
        if traj is None:
            continue
        e = eyes[j // len(rolls)]
        out = {"q": q[j], "traj": traj, "eye": E[j], "roll_deg": float(roll_of[j]), "key": e["key"], "view": e["view"],
               "margin_rad": float(margin[j]), "plan": info, "rank": rank, "n_eyes": len(eyes), "n_poses": int(len(E)),
               "n_reachable": int(ok.sum()), "seconds": time.time() - t0, "turn_deg": float(turn[j]),
               "travel_mm": float(travel[j]) * 1000.0}
        if verbose:
            r_, az, el = e["key"]
            print(f"[plan] CHOSEN: {r_*1000:.0f} mm from the plate, azimuth {az:+.0f} deg, elevation {el:+.0f} deg, roll "
                  f"{out['roll_deg']:+.0f} deg   (candidate {rank+1} tried)")
            print(f"[plan]   from there the pick servo turns the hand {out['turn_deg']:.0f} deg and carries the camera "
                  f"{out['travel_mm']:.0f} mm; least joint margin {np.degrees(out['margin_rad']):.0f} deg")
            print(f"[plan]   the plate stays in shot at {e['view']['z_min']*1000:.0f}-{e['view']['z_max']*1000:.0f} mm, "
                  f"{e['view']['margin_deg']:.1f} deg inside the cone, over the whole error ball")
            print(f"[plan]   route {info['steps']} steps via {info['source']} in {info['seconds']:.2f} s")
        return out
    if verbose:
        print(f"[plan] {pool.size} poses qualify but none of the first {tries} could be planned to")
    return None


def build_world(cap, offset, masker_cfg, margin=OBSTACLE_MARGIN_M, thickness=TABLE_THICKNESS_M, table=True):
    """The capture's depth image as a cuRobo scene. Returns (scene, the map, what was found)."""
    from teleop import curobo_esdf as CE
    from teleop.viser_real_scene import backproject, transform

    depth = np.asarray(cap["depth"], np.float32).copy()
    depth[~np.isfinite(depth) | (depth > DEPTH_MAX_M)] = 0.0
    K, T_world_cam = np.asarray(cap["K"], float), np.asarray(cap["T_world_cam"], float)
    T_pel_cam = T_world_cam.copy()
    T_pel_cam[:3, 3] -= offset

    masker = CE.RobotMasker(cfg=masker_cfg)
    q = {str(n): float(v) for n, v in zip(cap["q_names"], cap["q"])}
    missing = [n for n in masker.joint_names if n not in q]
    if missing:
        raise SystemExit(f"the capture has no angle for {missing[:4]}...: the robot cannot be masked out of its own depth")
    depth_masked, robot_px = masker.mask(depth, K, T_pel_cam, q)

    P_pel = transform(T_pel_cam, backproject(depth_masked, K, stride=4, zmax=DEPTH_MAX_M)[0])
    wings, tinfo = ([], None)
    if table:
        wings, tinfo = CE.table_extension(P_pel, thickness=thickness, margin=margin)
    emap = CE.HeadCamEsdf(depth_masked.shape, offset=offset, centre=tuple(np.nanmean(P_pel, axis=0)), inflate=margin)
    emap.integrate(depth_masked, K, T_world_cam)
    info = dict(valid_px=int((depth > 0).sum()), robot_px=int(robot_px.sum()), points=int(len(P_pel)),
                voxels=int(emap.occupied_voxel_count()), table=tinfo, wings=len(wings))
    return emap.scene(extra_cuboids=wings or None), emap, info


def plan(capture, out, tries=40, margin=OBSTACLE_MARGIN_M, thickness=TABLE_THICKNESS_M, table=True,
         any_view=False, debug_out=None):
    t_all = time.time()
    cap = np.load(capture, allow_pickle=True)
    offset = pelvis_offset()
    cfg, kin = load_cfg()
    T_world_plate = np.asarray(cap["T_world_cam"], float) @ np.asarray(cap["T_cam_plate"], float)
    q_all = {str(n): float(v) for n, v in zip(cap["q_names"], cap["q"])}
    print(f"[plate]  seen by the head camera at {np.round(T_world_plate[:3, 3], 3)} m in the world")

    t0 = time.time()
    scene, emap, world = build_world(cap, offset, cfg, margin, thickness, table)
    print(f"[world]  {world['valid_px']} depth pixels, {world['robot_px']} of them the robot itself; "
          f"{world['voxels']} occupied voxels, every surface grown {margin*1000:.0f} mm, in {time.time()-t0:.1f} s")
    if world["table"] is not None:
        t = world["table"]
        print(f"[table]  seen from x {t['observed_x'][0]:.2f} to {t['observed_x'][1]:.2f} and y "
              f"{t['observed_y'][0]:.2f} to {t['observed_y'][1]:.2f} (pelvis frame), tilt {t['tilt_deg']:.2f} deg; "
              f"{world['wings']} slabs continue it past the picture")

    lock = {j: q_all[j] for j in kin["cspace"]["joint_names"] if j not in ARM_JOINTS}
    app = HvApproach(scene=scene, lock=lock, offset=offset)
    names = app.joint_names
    q_start = np.array([q_all[n] for n in names])
    print(f"[curobo] {len(lock)} joints locked where the capture has them; IK built in {app.t_build_ik:.1f} s, "
          f"planner in {app.t_build_planner:.1f} s")
    field = GridDistance(emap)
    print(f"[start]  right arm (deg) {np.round(np.degrees(q_start), 1)}; its spheres stand "
          f"{app.sphere_clearance(q_start, field)*1000:+.0f} mm off the mapped surfaces")

    az0, el0, roll0, r0 = taught_view(T_world_plate)
    print(f"[view]   the taught grasp looks at the plate from azimuth {az0:+.0f}, elevation {el0:+.0f} deg, "
          f"{r0*1000:.0f} mm away, rolled {roll0:+.0f} deg")
    res, searched = None, "near the taught line of sight, least turning left for the pick"
    if not any_view:
        res = plan_for_the_pick(app, T_world_plate, q_start, tries=tries)
    if res is None:
        if not any_view:
            print("[plan]   nothing near the taught line of sight plans; trying ANY pose that sees the plate. "
                  "The servo may then have a long way to turn the hand, and may lose the plate doing it.")
        searched = "anywhere the plate is in view, most joint margin (the G1's rule)"
        res = CA.plan_approach(app, T_world_plate, q_start, tries=tries)
    if res is None:
        print("[plan]   NO PLAN.")
        return None

    traj = np.asarray(res["traj"], float)
    clear = [app.sphere_clearance(q, field) for q in traj]
    print(f"[plan]   along the route the robot's spheres stay at least {min(clear)*1000:+.0f} mm off the mapped "
          f"surfaces (and they are already {CR.SPHERE_BUFFER_M*1000:.0f} mm fatter than the robot)")
    rec = dict(
        joint_names=list(names), q_start=q_start.tolist(), q_goal=np.asarray(res["q"], float).ravel().tolist(),
        trajectory=traj.tolist(),
        key=dict(range_mm=float(res["key"][0]) * 1000, azimuth_deg=float(res["key"][1]),
                 elevation_deg=float(res["key"][2]), roll_deg=float(res["roll_deg"])),
        taught_view=dict(azimuth_deg=az0, elevation_deg=el0, roll_deg=roll0, range_mm=r0 * 1000),
        searched=searched, margin_rad=float(res["margin_rad"]), candidates_seen=int(res["n_eyes"]),
        servo_turn_deg=res.get("turn_deg"), servo_travel_mm=res.get("travel_mm"),
        poses_solved=int(res["n_poses"]), poses_reachable=int(res["n_reachable"]), candidate_rank=int(res["rank"]),
        view=dict(z_min_mm=res["view"]["z_min"] * 1000, z_max_mm=res["view"]["z_max"] * 1000,
                  margin_deg=res["view"]["margin_deg"]),
        route_source=str(res["plan"].get("source")), route_steps=int(len(traj)),
        min_sphere_clearance_mm=float(min(clear)) * 1000, sphere_buffer_mm=CR.SPHERE_BUFFER_M * 1000,
        obstacle_margin_mm=margin * 1000, world={k: v for k, v in world.items() if k != "table"},
        T_world_plate=T_world_plate.tolist(), seconds_total=time.time() - t_all,
        created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rec, indent=1))
    if debug_out:
        occ = np.asarray(emap.occupied_points(budget=20000), float)          # pelvis frame
        parts = [] if world["table"] is None else world["table"]["parts"]
        np.savez(debug_out, occupied_world=(occ + offset).astype(np.float32),
                 table_parts=json.dumps([dict(name=p_["name"], dims=list(p_["dims"]),
                                              centre=(np.asarray(p_["centre"]) + offset).tolist()) for p_ in parts]),
                 table_wxyz=np.asarray([1, 0, 0, 0] if world["table"] is None else world["table"]["wxyz"], float))
    print(f"[plan]   written {out}   ({time.time()-t_all:.0f} s in all)")
    return rec


def selfcheck():
    """Does cuRobo's robot stand where MuJoCo's does, and does it read its own rest pose as clear?"""
    ok = True

    def say(good, label, detail=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"  [{'ok ' if good else 'FAIL'}] {label}" + (f"   {detail}" if detail else ""))

    off = pelvis_offset()
    say(abs(off[0]) < 1e-9 and abs(off[1]) < 1e-9, "MuJoCo world -> cuRobo's pelvis frame is a pure z offset", f"{np.round(off, 4)}")
    m = mujoco.MjModel.from_xml_path(str(IK_XML))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    _, kin = load_cfg()
    lock = {j: float(d.qpos[m.jnt_qposadr[m.joint(j).id]]) for j in kin["cspace"]["joint_names"] if j not in ARM_JOINTS}
    app = HvApproach(scene=None, lock=lock, offset=off, planner=False, max_batch=64)
    say(list(app.joint_names) == ARM_JOINTS, "cuRobo exposes exactly the right arm's seven joints", f"{len(lock)} others locked")

    import torch
    from curobo.types import JointState
    rest = np.array([0.2, -0.12, 0.0, 0.9, 0.0, 0.0, 0.0])
    home = np.array([d.qpos[m.jnt_qposadr[m.joint(j).id]] for j in ARM_JOINTS])
    for label, q in (("the hover keyframe", home), ("the rest pose", rest)):
        for j, v in zip(ARM_JOINTS, q):
            d.qpos[m.jnt_qposadr[m.joint(j).id]] = v
        mujoco.mj_forward(m, d)
        p_mj = d.body(CR.CAM_LINK).xpos - off
        st = app.ik.kinematics.compute_kinematics(JointState.from_position(
            torch.tensor(q[None, :], device="cuda", dtype=torch.float32), joint_names=app.joint_names))
        p_cu = st.tool_poses.position.reshape(-1, len(app.ik.tool_frames), 3)[0, 0].cpu().numpy()
        say(np.linalg.norm(p_cu - p_mj) < 1e-3, f"the wrist camera is in the same place in cuRobo and MuJoCo at {label}",
            f"{np.linalg.norm(p_cu - p_mj)*1000:.3f} mm apart")

    # can it solve for a pose it is already in? At the rest pose that fails if the spheres self-collide there.
    for label, q in (("the hover keyframe", home), ("the rest pose", rest)):
        for j, v in zip(ARM_JOINTS, q):
            d.qpos[m.jnt_qposadr[m.joint(j).id]] = v
        mujoco.mj_forward(m, d)
        b = d.body(CR.CAM_LINK)
        T = AS.pose(b.xpos - off, b.xmat)
        ok_ik, q_sol, _ = HvApproach.batch_ik_pose(app, T)
        say(ok_ik, f"IK finds the arm a way to hold the camera where it is at {label}",
            "" if not ok_ik else f"shoulder roll {np.degrees(q_sol[1]):+.0f} deg (there: {np.degrees(q[1]):+.0f})")
    print("\n" + ("all checks passed" if ok else "SOMETHING IS WRONG -- read the failures above"))
    return ok


def _batch_ik_pose(app, T):
    """One full camera pose (pelvis frame) -> (solved?, arm q)."""
    import torch
    from curobo.types import GoalToolPose, Pose
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.asarray(T[:3, :3], float).flatten())
    res = app.ik.solve_pose(GoalToolPose.from_poses({CR.CAM_LINK: Pose(
        position=torch.tensor(T[:3, 3][None, :], device="cuda", dtype=torch.float32),
        quaternion=torch.tensor(quat[None, :], device="cuda", dtype=torch.float32))}, num_goalset=1))
    js = res.js_solution
    names = list(js.joint_names)
    sol = js.position.reshape(-1, js.position.shape[-1])[0].cpu().numpy()
    return bool(res.success.flatten()[0]), sol[[names.index(n) for n in app.joint_names]], None


HvApproach.batch_ik_pose = staticmethod(_batch_ik_pose)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", type=Path, help="the head-camera capture to plan from (default: run the checks)")
    ap.add_argument("--out", type=Path, default=RUN_DIR / "plan.json")
    ap.add_argument("--debug-out", type=Path, default=None, help="also save what the planner collided against, to draw")
    ap.add_argument("--tries", type=int, default=40, help="reachable goal poses to attempt a route to")
    ap.add_argument("--obstacle-margin", type=float, default=OBSTACLE_MARGIN_M)
    ap.add_argument("--table-thickness", type=float, default=TABLE_THICKNESS_M)
    ap.add_argument("--no-table", action="store_true", help="do not continue the table past the picture's edges")
    ap.add_argument("--any-view", action="store_true", help="any pose that sees the plate, at any roll (the G1's rule)")
    args = ap.parse_args()
    if not Path(CR.CONFIG_OUT).exists():
        sys.exit(f"{CR.CONFIG_OUT} is missing; run hv1v2/curobo_robot.py --build")
    if args.capture is None:
        sys.exit(0 if selfcheck() else 1)
    rec = plan(args.capture, args.out, tries=args.tries, margin=args.obstacle_margin, thickness=args.table_thickness,
               table=not args.no_table, any_view=args.any_view, debug_out=args.debug_out)
    sys.exit(0 if rec is not None else 2)


if __name__ == "__main__":
    main()
