#!/usr/bin/env python3
"""
Watch the PLACE happen in MuJoCo, with the hand camera's feed beside it.

The G1 at the table, the tibial plate held in the Dex1's jaws exactly as the
taught pre-grasp holds it, the fixture on the table, and the D405 on its neck
mount. The arm is driven down the hole's axis by IK while both windows update:
the 3D scene, and what the camera actually sees. The camera window is what the
tracker would be looking at, so it is the one that answers "will this work".

    python view_place_sim.py                  # loop the descent
    python view_place_sim.py --depth 8        # hold at 8 mm in and stop
    python view_place_sim.py --stills OUT.png # no windows: a filmstrip instead

Keys (focus the CAMERA window): space pause/run, [ / ] step the depth by 1 mm,
r restart the descent, q quit.

HOW THE SCENE IS BUILT
sim/g1_dex1_teleop.xml -- the same model the VS runner solves IK against -- plus
three things written into sim/place_scene/scene.xml:
    the plate     a child of right_dex1_base_link at the taught grasp, so it is
                  rigid in the jaws, as it is in life
    the hand cam  a child of the same link at hand_cam_mount.T_tcp_cam(), with a
                  camera turned 180 deg about X (MuJoCo looks down -Z, OpenCV
                  down +Z) at the D405's 58 deg vertical FOV and 848 x 480
    the fixture   on the table, hole axis up
The cube that model ships with is hidden; nothing else is touched.

WHAT THIS IS AND IS NOT
It is the geometry: reach, framing, whether the mount fouls anything, whether
the hole stays in shot all the way down. Every pose in it is CAD or the taught
grasp.

It is NOT the servo. The arm here is placed by IK straight onto the answer; the
real run gets there by closing a loop on a noisy pose estimate. It therefore
cannot tell you whether the loop converges, and it cannot tell you anything
about the 0.500 mm radial clearance, which is finer than the things being
assumed. For the loop, see the gates printed by
teleop/tibial_base_plate_pick_place_VS.py on a real run.
"""

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "FoundationPose"))
from teleop import goals
from teleop import hand_cam_mount as mount

import mujoco

BASE_XML = ROOT / "sim" / "g1_dex1_teleop.xml"
SCENE_DIR = ROOT / "sim" / "place_scene"
PLATE_PLY = ROOT / "perception/assets/tibial_plate_6.ply"
FIXTURE_PLY = ROOT / "perception/assets/tibial_fixture.ply"
POCKET_NPZ = ROOT / "perception/assets/tibial_fixture_pocket.npz"
OBJECT = "tibial_plate"

TABLE_TOP_Z = 0.74            # from the model; re-read below and checked
D405_FOVY_DEG, CAM_W, CAM_H = 58.0, 848, 480
ARM_JOINTS = [f"right_{j}_joint" for j in
              ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
               "wrist_roll", "wrist_pitch", "wrist_yaw")]


def pose(pos, mat):
    T = np.eye(4)
    T[:3, :3] = np.asarray(mat).reshape(3, 3)
    T[:3, 3] = pos
    return T


def quat_wxyz(Rm):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(Rm, float).flatten())
    return q


def fmt(v):
    return " ".join(f"{x:.9g}" for x in np.asarray(v, float).ravel())


def trans_z(d):
    T = np.eye(4)
    T[2, 3] = d
    return T


def build_scene(T_dex1_plate, T_dex1_cam, T_world_fix):
    """Write sim/place_scene/scene.xml and the two meshes it needs."""
    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    for ply, name in ((PLATE_PLY, "tibial_plate"), (FIXTURE_PLY, "tibial_fixture")):
        out = SCENE_DIR / f"{name}.stl"
        if not out.exists() or out.stat().st_mtime < ply.stat().st_mtime:
            trimesh.load(str(ply), force="mesh").export(str(out))

    tree = ET.parse(BASE_XML)
    root = tree.getroot()
    asset = root.find("asset")
    for name in ("tibial_plate", "tibial_fixture"):
        ET.SubElement(asset, "mesh", {"name": f"vis_{name}",
                                      "file": str(SCENE_DIR / f"{name}.stl")})

    dex1 = root.find(".//body[@name='right_dex1_base_link']")
    if dex1 is None:
        sys.exit("right_dex1_base_link not found in the base model")

    # The plate, rigid in the jaws. No joint: it IS the hand as far as this view
    # is concerned, which is the same assumption the place phase makes.
    b = ET.SubElement(dex1, "body", {"name": "held_plate",
                                     "pos": fmt(T_dex1_plate[:3, 3]),
                                     "quat": fmt(quat_wxyz(T_dex1_plate[:3, :3]))})
    ET.SubElement(b, "geom", {"type": "mesh", "mesh": "vis_tibial_plate",
                              "contype": "0", "conaffinity": "0", "group": "1",
                              "density": "0", "rgba": "0.72 0.76 0.80 1"})

    # The camera, in its OpenCV optical frame. The camera element is turned
    # 180 deg about X because MuJoCo looks down -Z with +Y up, and OpenCV looks
    # down +Z with +Y down.
    c = ET.SubElement(dex1, "body", {"name": "hand_cam_optical",
                                     "pos": fmt(T_dex1_cam[:3, 3]),
                                     "quat": fmt(quat_wxyz(T_dex1_cam[:3, :3]))})
    ET.SubElement(c, "camera", {"name": "hand_cam", "quat": "0 1 0 0",
                                "fovy": str(D405_FOVY_DEG),
                                "resolution": f"{CAM_W} {CAM_H}"})
    ET.SubElement(c, "site", {"name": "hand_cam_site", "size": "0.004",
                              "rgba": "1 0 1 0.9"})

    world = root.find("worldbody")
    f = ET.SubElement(world, "body", {"name": "tibial_fixture",
                                      "pos": fmt(T_world_fix[:3, 3]),
                                      "quat": fmt(quat_wxyz(T_world_fix[:3, :3]))})
    ET.SubElement(f, "geom", {"type": "mesh", "mesh": "vis_tibial_fixture",
                              "contype": "0", "conaffinity": "0", "group": "1",
                              "density": "0", "rgba": "0.10 0.10 0.12 1"})

    # Hide the cube this model ships with: it is the other runner's object and
    # it sits exactly where the fixture wants to be.
    cube = root.find(".//body[@name='cube']")
    if cube is not None:
        for g in cube.iter("geom"):
            g.set("rgba", "0 0 0 0")
            g.set("contype", "0")
            g.set("conaffinity", "0")

    out = SCENE_DIR / "scene.xml"
    tree.write(out, encoding="unicode")
    return out


def tcp_residual(cfg, T_target):
    T_now = cfg.get_transform_frame_to_world("right_tcp", "site").as_matrix()
    dp = float(np.linalg.norm(T_now[:3, 3] - T_target[:3, 3]))
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, (T_target[:3, :3] @ T_now[:3, :3].T).flatten())
    return dp, float(np.degrees(2 * np.arccos(np.clip(abs(q[0]), -1.0, 1.0))))


def solve_to(cfg, task, posture, limits, constraints, T_target, waypoints=40,
             iters=25):
    """
    Drive the IK to a TCP pose ALONG A PATH, not in one jump.

    mink is a local solver. Setting a target 127 deg of wrist rotation away from
    where the arm is -- which is what the place asks for, measured from the home
    keyframe -- it trades the position away to satisfy the orientation and parks
    120 mm short, which reads as "out of reach" when the pose is in fact fine.
    Interpolating the target (slerp on the rotation, straight line on the
    translation) gives it the path the operator's teleop would have given it.

    Returns the residual (m, deg) at the end.
    """
    import mink
    from scipy.spatial.transform import Rotation as Rsp
    from scipy.spatial.transform import Slerp

    T0 = cfg.get_transform_frame_to_world("right_tcp", "site").as_matrix()
    slerp = Slerp([0.0, 1.0], Rsp.from_matrix(np.stack([T0[:3, :3],
                                                        T_target[:3, :3]])))
    for s in np.linspace(0.0, 1.0, max(waypoints, 1))[1:]:
        T_w = np.eye(4)
        T_w[:3, :3] = slerp([s])[0].as_matrix()
        T_w[:3, 3] = (1 - s) * T0[:3, 3] + s * T_target[:3, 3]
        task.set_target(mink.SE3.from_rotation_and_translation(
            mink.SO3.from_matrix(T_w[:3, :3]), T_w[:3, 3]))
        for _ in range(iters):
            try:
                v = mink.solve_ik(cfg, [task, posture], 0.01, "daqp",
                                  damping=1e-3, limits=limits,
                                  constraints=constraints)
            except mink.NoSolutionFound:
                break
            cfg.integrate_inplace(v, 0.01)
    return tcp_residual(cfg, T_target)


def _reach_checker(model, T_tcp_stem, hover_mm, insert_mm):
    """
    A closure that answers "can the arm hold the plate over a hole here", for
    both ends of the descent. Built on the BASE model: the fixture is a fixed
    body and changes no kinematics, so the placement can be settled before the
    scene that contains it is written.
    """
    import mink
    arm_dofs = {int(model.jnt_dofadr[model.joint(j).id]) for j in ARM_JOINTS}
    frozen = [i for i in range(model.nv) if i not in arm_dofs]

    def check(T_world_hole):
        worst = 0.0
        for d in (-hover_mm, insert_mm):
            cfg = mink.Configuration(model)
            cfg.update_from_keyframe("home")
            task = mink.FrameTask("right_tcp", "site", position_cost=1.0,
                                  orientation_cost=1.0, lm_damping=1e-2)
            posture = mink.PostureTask(model, cost=1e-3)
            posture.set_target_from_configuration(cfg)
            dp, dr = solve_to(cfg, task, posture, [mink.ConfigurationLimit(model)],
                              [mink.DofFreezingTask(model, dof_indices=frozen)],
                              T_world_hole @ trans_z(-d / 1000.0)
                              @ np.linalg.inv(T_tcp_stem), waypoints=35, iters=18)
            worst = max(worst, dp)
            if dp > 3e-3 or dr > 2.0:
                return False, worst
        return True, worst

    return check


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depth", type=float, default=None, metavar="MM",
                    help="hold at this depth instead of looping the descent")
    ap.add_argument("--hover", type=float, default=40.0, metavar="MM",
                    help="mm above the mouth the descent starts")
    ap.add_argument("--insert", type=float, default=8.0, metavar="MM",
                    help="mm in the descent ends (seated is 17)")
    ap.add_argument("--descend-vel", type=float, default=6.0, metavar="MM/S",
                    help="mm/s, the runner's --descend-vel")
    ap.add_argument("--fixture-xy", type=float, nargs=2, default=(0.38, -0.18),
                    metavar=("X", "Y"), help="where the fixture sits on the table")
    ap.add_argument("--fixture-yaw", type=float, default=-90.0, metavar="DEG",
                    help="turn the fixture about the vertical. The default is "
                         "NOT arbitrary -- see the note on WHICH WAY THE FIXTURE "
                         "HAS TO FACE")
    ap.add_argument("--no-search", action="store_true",
                    help="use the placement given even if the arm cannot hold "
                         "the plate over it, instead of searching for one it can")
    ap.add_argument("--stills", default=None, metavar="PNG",
                    help="no windows: write a filmstrip of the descent here")
    ap.add_argument("--no-cam", action="store_true", help="scene window only")
    args = ap.parse_args()

    # --- the grasp, and the frames that hang off it --------------------------
    import fp_realsense_tibial_plate as PL
    T_plate_stem, stem = PL.stem_tip_frame(
        trimesh.load(str(PLATE_PLY), force="mesh"))
    T_fix_hole = np.load(POCKET_NPZ)["T_hole"]
    T_cam_obj_star = goals.load_goal(OBJECT)
    T_tcp_cam = mount.T_tcp_cam()
    T_tcp_obj = T_tcp_cam @ T_cam_obj_star
    T_tcp_stem = T_tcp_obj @ T_plate_stem

    # The TCP site carries a rotation relative to right_dex1_base_link, so the
    # new bodies are composed through it rather than through the link.
    m0 = mujoco.MjModel.from_xml_path(str(BASE_XML))
    s = m0.site("right_tcp")
    q = np.asarray(s.quat, float)
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, q)
    T_dex1_tcp = pose(s.pos, mat)
    table_top = float(m0.body("table").pos[2] + m0.geom("table").size[2])

    fx, fy = args.fixture_xy
    # The fixture mesh runs from -42 to -22 mm in z, so its CAD origin sits
    # 42 mm above whatever it is standing on.
    z0 = -float(trimesh.load(str(FIXTURE_PLY), force="mesh").bounds[0][2])

    def fixture_pose(x, y, yaw_deg):
        c, s_ = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
        return pose([x, y, table_top + z0], [[c, -s_, 0], [s_, c, 0], [0, 0, 1]])

    # --- WHICH WAY THE FIXTURE HAS TO FACE -----------------------------------
    # The grasp fixes the plate in the jaws, and the plate going in stem-down
    # fixes the gripper's orientation, so turning the fixture about the vertical
    # turns the WRIST. right_wrist_yaw has +/- 1.61 rad and that is what runs
    # out: at yaw 0 the solve wants +1.92 rad and parks 120 mm short -- which
    # reads as "the arm cannot reach the table" when really it is one joint.
    # So the placement is searched rather than assumed, and the default is one
    # that works.
    reach = _reach_checker(m0, T_tcp_stem, args.hover, args.insert)
    cand = [(fx, fy, args.fixture_yaw)]
    if not args.no_search:
        cand += [(fx, fy, yw) for yw in range(-180, 180, 15)]
        cand += [(x, y, yw) for x in (0.32, 0.38, 0.44)
                 for y in (-0.26, -0.18, -0.10) for yw in (-90, -60, -120)]
    chosen, why = None, ""
    for i, (x, y, yw) in enumerate(cand):
        ok, worst = reach(fixture_pose(x, y, yw) @ T_fix_hole)
        if ok:
            chosen = (x, y, yw)
            why = ("as asked" if i == 0 else
                   f"SEARCHED: the placement you asked for "
                   f"({fx:.2f}, {fy:.2f}, {args.fixture_yaw:.0f} deg) is out of "
                   f"reach -- wrist yaw runs out")
            break
        if i == 0:
            why = f"worst IK residual {worst*1000:.0f} mm"
    if chosen is None:
        chosen = (fx, fy, args.fixture_yaw)
        why = (f"NOTHING REACHABLE FOUND ({why}). Drawing it anyway; the arm "
               f"will not line up.")
    fx, fy, fyaw = chosen
    print(f"[place] fixture at ({fx*1000:.0f}, {fy*1000:.0f}) mm, yaw "
          f"{fyaw:+.0f} deg -- {why}")
    T_world_fix = fixture_pose(fx, fy, fyaw)
    T_world_hole = T_world_fix @ T_fix_hole

    scene = build_scene(T_dex1_tcp @ T_tcp_obj, T_dex1_tcp @ T_tcp_cam, T_world_fix)
    print(f"[scene] {scene}")
    print(f"[scene] table top {table_top*1000:.0f} mm, fixture at "
          f"({fx*1000:.0f}, {fy*1000:.0f}) mm, hole mouth at z "
          f"{T_world_hole[2,3]*1000:.0f} mm")
    print(f"[scene] stem {stem['radius']*1000:.3f} mm radius in an 8.000 mm "
          f"pocket: 0.500 mm of clearance, far finer than this view resolves")

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)

    import mink
    cfg = mink.Configuration(model)
    cfg.update_from_keyframe("home")
    arm_dofs = {int(model.jnt_dofadr[model.joint(j).id]) for j in ARM_JOINTS}
    task = mink.FrameTask("right_tcp", "site", position_cost=1.0,
                          orientation_cost=1.0, lm_damping=1e-2)
    posture = mink.PostureTask(model, cost=1e-3)
    posture.set_target_from_configuration(cfg)
    limits = [mink.ConfigurationLimit(model)]
    constraints = [mink.DofFreezingTask(
        model, dof_indices=[i for i in range(model.nv) if i not in arm_dofs])]

    def tcp_for(depth_mm):
        """The TCP pose that puts the stem tip `depth_mm` down the hole."""
        return T_world_hole @ trans_z(-depth_mm / 1000.0) @ np.linalg.inv(T_tcp_stem)

    # Reachability, before anything is drawn: an IK that cannot make the hover
    # or the insertion is the answer to "can this arm do the place at all".
    print(f"\n[reach] IK residual at each end of the descent:")
    bad = False
    for d in (-args.hover, 0.0, args.insert):
        dp, dr = solve_to(cfg, task, posture, limits, constraints, tcp_for(d))
        flag = "" if (dp < 2e-3 and dr < 2.0) else "   <-- OUT OF REACH"
        bad = bad or bool(flag)
        print(f"        {d:+6.1f} mm   {dp*1000:6.2f} mm  {dr:5.2f} deg{flag}")
    if bad:
        print(f"[reach] move the fixture: --fixture-xy X Y (it is at "
              f"{fx:.2f} {fy:.2f}), or --fixture-yaw")

    renderer = None
    if not args.no_cam:
        renderer = mujoco.Renderer(model, height=CAM_H, width=CAM_W)

    def place_at(depth_mm, waypoints=3):
        # Once the arm is on the descent the next target is a millimetre away,
        # so a handful of waypoints is plenty; the long path was only needed to
        # get from the home keyframe onto the first one.
        solve_to(cfg, task, posture, limits, constraints, tcp_for(depth_mm),
                 waypoints=waypoints, iters=12)
        data.qpos[:] = cfg.q
        mujoco.mj_forward(model, data)

    def cam_frame():
        renderer.update_scene(data, camera="hand_cam")
        return renderer.render().copy()

    # --- stills: no windows, for a headless check ----------------------------
    if args.stills:
        import cv2
        shots = []
        for i, d in enumerate((-args.hover, -20.0, -5.0, 0.0, args.insert)):
            place_at(d, waypoints=40 if i == 0 else 3)
            img = cam_frame() if renderer else np.zeros((CAM_H, CAM_W, 3), np.uint8)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            for col, th in (((0, 0, 0), 5), ((0, 255, 0), 2)):
                cv2.putText(img, f"{d:+.0f} mm", (14, 44),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.3, col, th, cv2.LINE_AA)
            shots.append((d, img))
        strip = np.hstack([im for _, im in shots])
        cv2.imwrite(args.stills, strip)
        print(f"\n[stills] {args.stills}  ({len(shots)} frames, depths "
              + ", ".join(f"{d:+.0f}" for d, _ in shots) + " mm)")
        return

    # --- the two windows -----------------------------------------------------
    import cv2
    from mujoco import viewer as mj_viewer   # NOT `import mujoco.viewer`: that
    # binds the name `mujoco` locally for the whole function, and everything
    # above this line already used the module-level one.
    depth, step, running = -args.hover, args.descend_vel / 60.0, True
    # Get onto the first target along a path before the loop starts. Inside the
    # loop each target is a millimetre from the last, so three waypoints are
    # enough; from the home keyframe they are not -- that is the 127 deg of
    # wrist rotation, and a short path leaves the arm 120 mm short of the hole.
    place_at(args.depth if args.depth is not None else depth, waypoints=45)
    print(f"\n[keys] focus the CAMERA window:  space pause   [ / ] step 1 mm   "
          f"r restart   q quit")

    with mj_viewer.launch_passive(model, data, show_left_ui=False,
                                  show_right_ui=False) as viewer:
        viewer.cam.lookat[:] = T_world_hole[:3, 3]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.6, 150, -20
        while viewer.is_running():
            if args.depth is not None:
                depth = args.depth
            place_at(depth)
            viewer.sync()
            if renderer is not None:
                img = cv2.cvtColor(cam_frame(depth), cv2.COLOR_RGB2BGR)
                lab = (f"hand cam   depth {depth:+6.1f} mm"
                       + ("" if args.depth is not None else
                          ("   RUNNING" if running else "   PAUSED")))
                for col, th in (((0, 0, 0), 4), ((0, 255, 0), 1)):
                    cv2.putText(img, lab, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                                0.8, col, th, cv2.LINE_AA)
                cv2.imshow("hand camera (D405, 848x480, 58 deg)", img)
                k = cv2.waitKey(16) & 0xFF
                if k in (27, ord("q")):
                    break
                elif k == ord(" "):
                    running = not running
                elif k == ord("["):
                    depth, running = depth - 1.0, False
                elif k == ord("]"):
                    depth, running = depth + 1.0, False
                elif k == ord("r"):
                    depth, running = -args.hover, True
            if args.depth is None and running:
                depth += step
                if depth > args.insert:
                    depth = -args.hover
    if renderer is not None:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
