#!/usr/bin/env python3
"""
Build the MuJoCo teleop scene for the G1 with Inspire FTP hands.

    python inspire_tibial/make_scene.py            -> sim/g1_inspire_teleop.xml

Three things the URDF does not give us and this adds.

The tendon coupling. MuJoCo does not import URDF <mimic>, so all twelve hand
joints arrive free and the IK would happily show finger poses the real tendon
cannot produce. The same multipliers the URDF declares go back in as equality
constraints: thumb_3 = 0.8024 thumb_2, thumb_4 = 0.9487 thumb_3, and
finger_2 = 1.0843 finger_1 on each of the four fingers.

The TCP. On the Dex1 this was a fixed point between two jaws. Here the pinch
point MOVES as the fingers curl -- 1.9 mm between pre-grasp and grasp -- so a
site has to be pinned to one named pose. It is pinned to PRE-GRASP, because
that is what a servo aims at; closing the hand afterwards is a separate action,
exactly as the standoff was on the Dex1.

A home keyframe with the hand already at pre-grasp, so the teleop starts holding
the shape the grasp was solved for rather than with a flat hand.
"""

import argparse
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from hand_kinematics import Hand, WRIST                      # noqa: E402
from find_tcp import solve, PLATE                            # noqa: E402

URDF = ("/home/dishant/Documents/unitree_ros/robots/g1_description/"
        "g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf")
OUT = os.path.join(ROOT, "sim", "g1_inspire_teleop.xml")

# (child, parent, multiplier) exactly as the URDF's mimic tags declare them
COUPLING = [("thumb_3", "thumb_2", 0.8024), ("thumb_4", "thumb_3", 0.9487)] + \
           [(f"{f}_2", f"{f}_1", 1.0843) for f in ("index", "middle", "ring", "little")]


def compile_urdf(tmp):
    """URDF -> MJCF text. meshdir must be the description root: the mesh
    filenames already start with 'meshes/', and the URDF's own meshdir='meshes'
    makes MuJoCo look in meshes/meshes/."""
    import mujoco
    d = os.path.dirname(URDF)
    src = open(URDF).read().replace('meshdir="meshes"', f'meshdir="{d}"', 1)
    open(tmp, "w").write(src)
    m = mujoco.MjModel.from_xml_path(tmp)
    out = tmp.replace(".urdf", ".xml")
    mujoco.mj_saveLastXML(out, m)
    return out, m


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--curl-ratio", type=float, default=2.0)
    ap.add_argument("--span", type=float, default=PLATE["length"] * 1000)
    ap.add_argument("--clearance", type=float, default=10.0)
    ap.add_argument("--table-height", type=float, default=0.72,
                    help="table top above the FLOOR, m (shifted into pelvis frame)")
    ap.add_argument("--plate-xy", type=float, nargs=2, default=[0.36, -0.15])
    ap.add_argument("--home-above", type=float, default=0.12,
                    help="how far above the table top the home TCP sits, m")
    args = ap.parse_args()

    import mujoco
    tmp = "/tmp/_g1_inspire.urdf"
    mjcf_path, model = compile_urdf(tmp)
    print(f"URDF compiled: {model.nbody} bodies, {model.njnt} joints, {model.nmesh} meshes")

    # the pre-grasp pinch, in the right wrist frame
    h = Hand(URDF)
    tr, best = solve(h, args.span / 1000.0 + args.clearance / 1000.0,
                     curl_ratio=args.curl_ratio)
    if best is None:
        sys.exit("no opposed pre-grasp pose at that span; adjust --span/--clearance")
    tc, ic, opp, opening = best
    p, R = h.tcp(tr, tc, ic, stop=WRIST)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.asarray(R, float).flatten())
    print(f"pre-grasp: thumb {np.degrees(tc):.1f} deg, index {np.degrees(ic):.1f} deg, "
          f"opening {opening*1000:.1f} mm, opposition {opp:+.3f}")
    print(f"TCP in {WRIST}: {np.round(p*1000,1)} mm")

    tree = ET.parse(mjcf_path)
    root = tree.getroot()
    root.set("model", "g1_inspire_teleop")

    # --- TCP site on the wrist, at the pre-grasp pinch ----------------------
    wrist = None
    for b in root.iter("body"):
        if b.get("name") == WRIST:
            wrist = b
            break
    if wrist is None:
        sys.exit(f"{WRIST} not found in the compiled model")
    ET.SubElement(wrist, "site", name="right_tcp", size="0.006", rgba="0 1 1 0.9",
                  pos=" ".join(f"{v:.6f}" for v in p),
                  quat=" ".join(f"{v:.6f}" for v in quat))

    # --- tendon coupling ----------------------------------------------------
    eq = root.find("equality")
    if eq is None:
        eq = ET.SubElement(root, "equality")
    n_eq = 0
    names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
             for i in range(model.njnt)}
    for side in ("right", "left"):
        for child, parent, mul in COUPLING:
            cj, pj = f"{side}_{child}_joint", f"{side}_{parent}_joint"
            if cj in names and pj in names:
                # polycoef: child = c0 + c1*parent, the rest zero
                ET.SubElement(eq, "joint", joint1=cj, joint2=pj,
                              polycoef=f"0 {mul} 0 0 0", solimp="0.99 0.999 0.001",
                              solref="0.005 1")
                n_eq += 1
    print(f"added {n_eq} tendon-coupling equalities "
          f"(URDF declares them as mimic; MuJoCo does not import those)")

    # --- world furniture ----------------------------------------------------
    # MuJoCo folds the URDF root link into worldbody, so the PELVIS is the world
    # origin here and the floor is a leg-length BELOW it -- unlike the hand-written
    # Dex1 scene, where the pelvis is a body raised above a floor at z = 0. Table
    # heights quoted from the floor therefore have to be shifted, or a 0.72 m table
    # lands 0.72 m above the pelvis, at chest height, with the hand underneath it.
    import mujoco as _mj
    _d = _mj.MjData(model)
    _mj.mj_resetData(model, _d)
    _mj.mj_forward(model, _d)
    floor_z = min(_d.body("right_ankle_roll_link").xpos[2],
                  _d.body("left_ankle_roll_link").xpos[2]) - 0.03
    table_top = floor_z + args.table_height
    print(f"floor {floor_z:+.3f} m below the pelvis; table top at {table_top:+.3f} m")

    wb = root.find("worldbody")
    ET.SubElement(wb, "geom", name="floor", type="plane", size="3 3 0.05",
                  pos=f"0 0 {floor_z:.4f}", rgba="0.3 0.3 0.33 1")
    ET.SubElement(ET.SubElement(wb, "body", name="table",
                                pos=f"0.45 0 {table_top - 0.02:.4f}"),
                  "geom", type="box", size="0.35 0.6 0.02", rgba="0.6 0.5 0.4 1",
                  name="table")
    plate = ET.SubElement(wb, "body", name="plate",
                          pos=f"{args.plate_xy[0]:.3f} {args.plate_xy[1]:.3f} "
                              f"{table_top + PLATE['height']/2:.4f}")
    ET.SubElement(plate, "freejoint")
    ET.SubElement(plate, "geom", type="box", name="plate",
                  size=f"{PLATE['length']/2:.4f} {PLATE['width']/2:.4f} "
                       f"{PLATE['height']/2:.4f}", rgba="0.75 0.78 0.82 1", mass="0.15")
    tgt = ET.SubElement(wb, "body", name="tcp_target", mocap="true")
    ET.SubElement(tgt, "geom", type="box", size="0.012 0.012 0.012",
                  rgba="1 0.6 0 0.35", contype="0", conaffinity="0")
    ET.SubElement(wb, "light", pos="0.5 0 2.2", dir="0 0 -1", directional="true")

    # --- home keyframe ------------------------------------------------------
    # start from the model's own zero pose, then set the arm to a working pose
    # and the right hand to the pre-grasp shape the TCP was solved at.
    import mujoco as mj
    d = mj.MjData(model)
    mj.mj_resetData(model, d)
    q = d.qpos.copy()

    def setq(name, val):
        jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name)
        if jid >= 0:
            q[model.jnt_qposadr[jid]] = val

    drivers = h.resolve({"right_thumb_1_joint": tr, "right_thumb_2_joint": tc,
                         "right_index_1_joint": ic,
                         "right_middle_1_joint": 1.2, "right_ring_1_joint": 1.2,
                         "right_little_1_joint": 1.2})
    for jn, v in drivers.items():
        setq(jn, v)

    # Solve the home ARM pose instead of typing joint angles and hoping: damped
    # least squares on the TCP site until it sits above the plate, hand clear of
    # the table. Guessed angles put the TCP 160 mm UNDER the table top.
    arm = [f"right_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll",
                                        "shoulder_yaw", "elbow", "wrist_roll",
                                        "wrist_pitch", "wrist_yaw")]
    aq = [model.jnt_qposadr[mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, j)] for j in arm]
    av = [model.jnt_dofadr[mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, j)] for j in arm]
    rng = np.array([model.jnt_range[mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, j)]
                    for j in arm])
    target = np.array([args.plate_xy[0], args.plate_xy[1],
                       table_top + args.home_above])
    # The site we are aiming at only exists in the tree being built, not in the
    # model compiled from the URDF, so write the scene out and reload it before
    # solving. Solving against the URDF model silently gave site id -1.
    stage = "/tmp/_g1_inspire_stage.xml"
    ET.indent(tree, "  ")
    tree.write(stage, encoding="unicode")
    smodel = mj.MjModel.from_xml_path(stage)
    sid = mj.mj_name2id(smodel, mj.mjtObj.mjOBJ_SITE, "right_tcp")
    if sid < 0:
        sys.exit("right_tcp missing from the staged scene")
    aq = [smodel.jnt_qposadr[mj.mj_name2id(smodel, mj.mjtObj.mjOBJ_JOINT, j)] for j in arm]
    av = [smodel.jnt_dofadr[mj.mj_name2id(smodel, mj.mjtObj.mjOBJ_JOINT, j)] for j in arm]
    rng = np.array([smodel.jnt_range[mj.mj_name2id(smodel, mj.mjtObj.mjOBJ_JOINT, j)]
                    for j in arm])
    model = smodel
    dj = mj.MjData(model)
    q = np.resize(q, model.nq)
    for jn, v in drivers.items():
        jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, jn)
        if jid >= 0:
            q[model.jnt_qposadr[jid]] = v
    # Three position rows cannot pin a seven joint arm, so the four spare DOF go
    # wherever the iteration drifts. That is not harmless: the pose it used to
    # land on had wrist_pitch at -82 deg of a +-92.5 deg range, 10 deg from the
    # stop, and the teleop paid for it -- rolling the hand negative ran straight
    # out of travel, so j/l reached only about -10 deg of a commanded -16 while
    # +16 was exact. A home pose for teleop has to have room to move in every
    # direction, not merely put the TCP in the right place.
    #
    # So the leftover freedom is spent on purpose: a nullspace term pushes each
    # joint toward the middle of its range, projected so it cannot disturb the
    # TCP target it is sharing the step with.
    q[aq] = np.array([0.3, -0.2, 0.0, 0.9, 0.0, -0.2, 0.0])
    mid = rng.mean(axis=1)
    half = np.maximum((rng[:, 1] - rng[:, 0]) / 2.0, 1e-9)
    I = np.eye(len(av))
    for _ in range(800):
        dj.qpos[:] = q
        mj.mj_kinematics(model, dj)
        mj.mj_comPos(model, dj)
        err = target - dj.site_xpos[sid]
        J = np.zeros((3, model.nv))
        mj.mj_jacSite(model, dj, J, None, sid)
        Ja = J[:, av]
        pinv = Ja.T @ np.linalg.inv(Ja @ Ja.T + 1e-4 * np.eye(3))
        centre = 0.05 * (mid - q[aq]) / half
        dq = pinv @ err + (I - pinv @ Ja) @ centre
        if np.linalg.norm(err) < 1e-4 and np.linalg.norm(dq) < 1e-6:
            break
        q[aq] = np.clip(q[aq] + 0.5 * dq, rng[:, 0] + 1e-3, rng[:, 1] - 1e-3)
    dj.qpos[:] = q
    mj.mj_kinematics(model, dj)
    print(f"home TCP solved to {np.round(dj.site_xpos[sid], 3)} m "
          f"(target {np.round(target, 3)}, {np.linalg.norm(target-dj.site_xpos[sid])*1000:.1f} mm off)")
    nq_robot = model.nq - 7 if model.nq > 7 else len(q)
    key_q = list(q[:nq_robot]) + [args.plate_xy[0], args.plate_xy[1],
                                  table_top + PLATE["height"] / 2, 1, 0, 0, 0]
    kf = root.find("keyframe") or ET.SubElement(root, "keyframe")
    ET.SubElement(kf, "key", name="home",
                  qpos=" ".join(f"{v:.6g}" for v in key_q[:nq_robot + 7]))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    ET.indent(tree, "  ")
    tree.write(args.out, encoding="unicode")
    m2 = mj.MjModel.from_xml_path(args.out)
    print(f"\nwrote {args.out}")
    print(f"  reloads: {m2.nbody} bodies, {m2.njnt} joints, nq {m2.nq}, neq {m2.neq}, "
          f"nkey {m2.nkey}")
    sid = mj.mj_name2id(m2, mj.mjtObj.mjOBJ_SITE, "right_tcp")
    print(f"  right_tcp site id {sid}")


if __name__ == "__main__":
    main()
