#!/usr/bin/env python3
"""
Assemble the G1 + Dex1-1 URDF used for teleop and IK.

Body: Unitree's mode 15 G1 URDF, which matches the real robot (3-DoF waist, D435 head camera, MID-360):
    github.com/unitreerobotics/unitree_ros   robots/g1_description/g1_29dof_mode_15_with_dex1_1.urdf
Gripper: Unitree's dex1_1_service description, which matches the real gripper's stroke and joint sign:
    github.com/unitreerobotics/dex1_1_service   urdf/dex1_1.urdf
The simplified Dex1 bundled in the mode 15 file is removed. Its fingers have the same shape as the
service fingers, but the joint runs the other way (+q opens) with a different zero (12.5-101.5 mm gap).

Changes to the service description:
  * base_link.STL includes the optional camera bracket. The real gripper has no camera, so the
    bracket shells are removed from the mesh.
  * The Link2_3 mesh (pad of finger 2) is shipped but missing from the URDF. It is added as the
    mirror of Link1_3.
  * The gripper is mounted face-to-face on the mode 15 wrist flange (left/right_base_joint, 41.5 mm
    along wrist_yaw x). It is rotated so its approach axis (service +Y) is wrist +X and the jaws
    slide along wrist Y, the same axes the mode 15 gripper uses.

Joint names follow the mode 15 file: {left,right}_dex1_finger_joint_{1,2}. Their convention follows
the service file: q in [-0.020, 0.0245] m per finger, +q closes, jaw gap = 50.1 mm - 2q, so the gap
is 90.1 mm fully open and 1.1 mm fully closed. Inertials are copied unchanged from the service file.

    python teleop/make_g1_dex1_urdf.py        (tv env)
"""
import copy
import os
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ONLINE = ROOT / "assets" / "g1_dex1_online"
BODY_URDF = ONLINE / "g1_29dof_mode_15_with_dex1_1.urdf"
BODY_MESHES = ONLINE / "meshes"
GRIPPER_URDF = ONLINE / "dex1_1_service" / "dex1_1.urdf"
GRIPPER_MESHES = ONLINE / "dex1_1_service" / "meshes"
OUT_DIR = ROOT / "assets" / "g1_dex1_service"
OUT_URDF = OUT_DIR / "g1_29dof_mode_15_with_dex1_1_service.urdf"
RENDER = OUT_DIR / "renders" / "g1_dex1_service.png"

HOUSING_TOP_Z = 0.036                        # housing ends at z = +35 mm; the camera bracket rises to +89 mm
MOUNT_RPY = (0.0, 0.0, -np.pi / 2)           # service +Y -> wrist +X, service +X -> wrist -Y, +Z -> +Z
PAD2_ORIGIN = (0.0025165, 0.025043, 0.0294)  # places Link2_3 as the mirror image of Link1_3 about x = 0
TCP_IN_GRIPPER = (0.0, 0.12005, 0.0)         # centre of the pads, in the gripper base frame
TCP_QUAT_IN_GRIPPER = (np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5))   # TCP frame axes = wrist_yaw_link axes
Q_OPEN, Q_CLOSED = -0.020, 0.0245


def jaw_gap_mm(q):
    return 50.1 - 2000.0 * q


RENAME = {"base_link": "dex1_base_link",
          "Link1_1": "dex1_finger_link_1", "Link1_2": "dex1_finger_1_body", "Link1_3": "dex1_finger_1_pad",
          "Link2_1": "dex1_finger_link_2", "Link2_2": "dex1_finger_2_body", "Link2_3": "dex1_finger_2_pad",
          "Joint1_1": "dex1_finger_joint_1", "Joint1_2": "dex1_finger_1_body_joint", "Joint1_3": "dex1_finger_1_pad_joint",
          "Joint2_1": "dex1_finger_joint_2", "Joint2_2": "dex1_finger_2_body_joint", "Joint2_3": "dex1_finger_2_pad_joint"}
STL_DTYPE = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])


def read_stl(path):
    b = path.read_bytes()
    n = struct.unpack("<I", b[80:84])[0]
    assert len(b) == 84 + 50 * n, f"{path} is not a binary STL"
    return np.frombuffer(b, dtype=STL_DTYPE, count=n, offset=84)["v"].astype(np.float64)


def write_stl(path, tris, header):
    rec = np.zeros(len(tris), dtype=STL_DTYPE)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    rec["n"] = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    rec["v"] = tris
    with open(path, "wb") as f:
        f.write(header.encode()[:80].ljust(80, b"\0"))
        f.write(struct.pack("<I", len(tris)))
        f.write(rec.tobytes())


def strip_camera_bracket(tris):
    """Remove every closed shell that reaches above the housing. Falls back to a per-triangle cut if
    the bracket turns out to be fused to the housing."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    verts, inv = np.unique(tris.reshape(-1, 3).round(6), axis=0, return_inverse=True)
    t = inv.reshape(-1, 3)
    rows, cols = np.r_[t[:, 0], t[:, 1], t[:, 2]], np.r_[t[:, 1], t[:, 2], t[:, 0]]
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(verts), len(verts)))
    n_shells, label = connected_components(graph, directed=False)
    tri_shell = label[t[:, 0]]
    top = np.array([tris[tri_shell == s][..., 2].max() for s in range(n_shells)])
    drop = tri_shell[:, None] == np.flatnonzero(top > HOUSING_TOP_Z)[None, :]
    keep = ~drop.any(axis=1)
    method = f"removed {int((top > HOUSING_TOP_Z).sum())} of {n_shells} shells"
    if keep.sum() < 0.6 * len(tris):
        keep = (tris[..., 2] <= HOUSING_TOP_Z).all(axis=1)
        method = f"bracket is fused to the housing ({n_shells} shells); cut triangles above z = {HOUSING_TOP_Z*1e3:.0f} mm"
    return tris[keep], method


def fmt(values):
    return " ".join(f"{v:.10g}" for v in values)


def build_urdf():
    tree = ET.parse(BODY_URDF)
    robot = tree.getroot()
    gripper = ET.parse(GRIPPER_URDF).getroot()
    (OUT_DIR / "meshes").mkdir(parents=True, exist_ok=True)

    # drop the bundled Dex1: its links, its finger joints and the wrist mount joints
    bundled = {link.get("name") for link in robot.findall("link") if "_dex1_" in link.get("name")}
    mounts = {}
    for joint in robot.findall("joint"):
        parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
        if child not in bundled:
            continue
        if parent.endswith("_wrist_yaw_link"):
            origin = joint.find("origin")
            assert np.allclose([float(v) for v in origin.get("rpy", "0 0 0").split()], 0.0), joint.get("name")
            mounts[parent.split("_")[0]] = (joint.get("name"), parent, origin.get("xyz"))
        robot.remove(joint)
    for link in robot.findall("link"):
        if link.get("name") in bundled:
            robot.remove(link)
    assert set(mounts) == {"left", "right"}, mounts

    # service description + the missing pad of finger 2
    links = {link.get("name"): link for link in gripper.findall("link")}
    joints = list(gripper.findall("joint"))
    pad2 = copy.deepcopy(links["Link1_3"])
    pad2.set("name", "Link2_3")
    inertial = pad2.find("inertial")
    x, y, z = (float(v) for v in inertial.find("origin").get("xyz").split())
    inertial.find("origin").set("xyz", fmt((-x, y, z)))           # Link2_3.STL is Link1_3.STL mirrored in x
    inertia = inertial.find("inertia")
    for key in ("ixy", "ixz"):
        inertia.set(key, f"{-float(inertia.get(key)):.10g}")
    for mesh in pad2.iter("mesh"):
        mesh.set("filename", "meshes/Link2_3.STL")
    links["Link2_3"] = pad2
    pad2_joint = copy.deepcopy(next(j for j in joints if j.get("name") == "Joint1_3"))
    pad2_joint.set("name", "Joint2_3")
    pad2_joint.find("origin").set("xyz", fmt(PAD2_ORIGIN))
    pad2_joint.find("parent").set("link", "Link2_2")
    pad2_joint.find("child").set("link", "Link2_3")
    joints.append(pad2_joint)

    # meshes: service meshes get a dex1_1_ prefix; base_link loses the camera bracket
    mesh_out = {}
    for name in sorted({Path(m.get("filename")).name for link in links.values() for m in link.iter("mesh")}):
        out = f"dex1_1_{Path(name).stem}.STL"
        tris = read_stl(GRIPPER_MESHES / name)
        if name == "base_link.STL":
            out = "dex1_1_base_link_no_camera.STL"
            tris, method = strip_camera_bracket(tris)
            print(f"base_link.STL: {method}; {len(tris)} triangles left, "
                  f"z {tris[..., 2].min()*1e3:.1f}..{tris[..., 2].max()*1e3:.1f} mm")
        write_stl(OUT_DIR / "meshes" / out, tris, f"dex1_1_service {name}")
        mesh_out[name] = out

    robot.insert(0, ET.Comment(
        " G1 mode 15 body (unitree_ros/robots/g1_description) with the Dex1-1 description from "
        "unitreerobotics/dex1_1_service: camera bracket removed from base_link, Link2_3 added. "
        "Finger joints: q in [-0.020, 0.0245] m, +q closes, jaw gap = 50.1 mm - 2q. "
        "Generated by teleop/make_g1_dex1_urdf.py "))
    for side, (joint_name, parent, xyz) in sorted(mounts.items()):
        for name, link in links.items():
            new = copy.deepcopy(link)
            new.set("name", f"{side}_{RENAME[name]}")
            for mesh in new.iter("mesh"):
                mesh.set("filename", f"meshes/{mesh_out[Path(mesh.get('filename')).name]}")
            robot.append(new)
        mount = ET.SubElement(robot, "joint", name=joint_name, type="fixed")
        ET.SubElement(mount, "origin", xyz=xyz, rpy=fmt(MOUNT_RPY))
        ET.SubElement(mount, "parent", link=parent)
        ET.SubElement(mount, "child", link=f"{side}_dex1_base_link")
        for joint in joints:
            new = copy.deepcopy(joint)
            new.set("name", f"{side}_{RENAME[joint.get('name')]}")
            new.find("parent").set("link", f"{side}_{RENAME[joint.find('parent').get('link')]}")
            new.find("child").set("link", f"{side}_{RENAME[joint.find('child').get('link')]}")
            robot.append(new)

    used = {Path(m.get("filename")).name for m in robot.iter("mesh")}
    for name in sorted(used - set(mesh_out.values())):
        (OUT_DIR / "meshes" / name).write_bytes((BODY_MESHES / name).read_bytes())
    ET.indent(tree, "  ")
    tree.write(OUT_URDF, encoding="utf-8", xml_declaration=True)
    print(f"wrote {OUT_URDF.relative_to(ROOT)} ({len(used)} meshes in {(OUT_DIR / 'meshes').relative_to(ROOT)})")


def loadable_copy(urdf=OUT_URDF):
    """MuJoCo joins meshdir with the URDF's meshes/ prefix; write a copy with basenames and an
    absolute meshdir, keeping fixed links as bodies so frames such as d435_link survive."""
    tree = ET.parse(urdf)
    for mesh in tree.getroot().iter("mesh"):
        mesh.set("filename", os.path.basename(mesh.get("filename")))
    compiler = tree.getroot().find("mujoco").find("compiler")
    compiler.set("meshdir", str(urdf.parent / "meshes"))
    compiler.set("fusestatic", "false")
    path = urdf.parent / "_mujoco_load.urdf"
    tree.write(path)
    return path


def verify_and_render():
    import cv2
    import mujoco

    spec = mujoco.MjSpec.from_file(str(loadable_copy()))
    spec.body("pelvis").pos = [0, 0, 0.793]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    spec.worldbody.add_light(pos=[0.8, -0.8, 2.5], dir=[-0.3, 0.3, -1], diffuse=[0.7, 0.7, 0.7])
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1], rgba=[0.3, 0.33, 0.38, 1])
    for side in ("left", "right"):
        spec.body(f"{side}_dex1_base_link").add_site(name=f"{side}_tcp", pos=list(TCP_IN_GRIPPER),
                                                     quat=list(TCP_QUAT_IN_GRIPPER), size=[0.005, 0, 0], rgba=[0, 1, 1, 1])
    model = spec.compile()
    data = mujoco.MjData(model)
    print(f"MuJoCo: nq={model.nq} nbody={model.nbody} ngeom={model.ngeom}; "
          f"joints {[model.joint(i).name for i in range(model.njnt) if 'dex1' in model.joint(i).name]}")

    def pad_geom(side, k):
        body = model.body(f"{side}_dex1_finger_{k}_pad").id
        return next(g for g in range(model.ngeom) if model.geom_bodyid[g] == body and model.geom_contype[g])

    def set_grip(q):
        for side in ("left", "right"):
            for k in (1, 2):
                data.qpos[model.jnt_qposadr[model.joint(f"{side}_dex1_finger_joint_{k}").id]] = q
        mujoco.mj_forward(model, data)

    fromto = np.zeros(6)
    for q in (Q_OPEN, 0.0, Q_CLOSED):
        set_grip(q)
        gaps = [mujoco.mj_geomDistance(model, data, pad_geom(s, 1), pad_geom(s, 2), 0.2, fromto) * 1e3 for s in ("right", "left")]
        print(f"  q = {q:+.4f}: pad gap right {gaps[0]:.1f} mm, left {gaps[1]:.1f} mm (expected {jaw_gap_mm(q):.1f})")
    for side in ("right", "left"):
        wrist = model.body(f"{side}_wrist_yaw_link").id
        R_w = data.xmat[wrist].reshape(3, 3)
        p_tcp = R_w.T @ (data.site(f"{side}_tcp").xpos - data.xpos[wrist])
        pads = [data.geom_xpos[pad_geom(side, k)] for k in (1, 2)]
        jaw = R_w.T @ (pads[0] - pads[1])
        R_rel = R_w.T @ data.site(f"{side}_tcp").xmat.reshape(3, 3)
        print(f"  {side}: TCP in wrist_yaw_link {np.round(p_tcp * 1e3, 2)} mm, TCP axes == wrist axes: "
              f"{np.allclose(R_rel, np.eye(3), atol=1e-6)}, pad1 - pad2 along wrist {np.round(jaw / np.linalg.norm(jaw), 3)}")

    def cam(lookat, distance, azimuth, elevation):
        c = mujoco.MjvCamera()
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.lookat[:], c.distance, c.azimuth, c.elevation = lookat, distance, azimuth, elevation
        return c

    tiles = []
    with mujoco.Renderer(model, 480, 640) as r:
        for q, label_q in ((Q_OPEN, "open, 90 mm"), (Q_CLOSED, "closed, 1 mm")):
            set_grip(q)
            tcp = data.site("right_tcp").xpos.copy()
            for az, el, view in ((180, -15, "right gripper, front"), (90, -35, "right gripper, side")):
                r.update_scene(data, camera=cam(tcp, 0.35, az, el))
                tiles.append((r.render(), f"{view} | {label_q}"))
        set_grip(Q_OPEN)
        for az, view in ((150, "G1 mode 15 + dex1_1_service"), (210, "same, other side")):
            r.update_scene(data, camera=cam([0.0, 0.0, 1.0], 1.9, az, -12))
            tiles.append((r.render(), view))
    imgs = []
    for img, label in tiles:
        img = np.ascontiguousarray(img[..., ::-1])
        cv2.rectangle(img, (0, 0), (640, 26), (30, 30, 30), -1)
        cv2.putText(img, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        imgs.append(img)
    RENDER.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(RENDER), np.vstack([np.hstack(imgs[0:2]), np.hstack(imgs[2:4]), np.hstack(imgs[4:6])]))
    print(f"wrote {RENDER.relative_to(ROOT)}")


if __name__ == "__main__":
    build_urdf()
    verify_and_render()
