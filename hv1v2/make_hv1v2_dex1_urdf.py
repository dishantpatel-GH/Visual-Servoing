#!/usr/bin/env python3
"""
Assemble the HV1V2 + Dex1-1 URDF: the HV1V2 body as exported from SolidWorks,
the two Dex1-1 hands from Unitree's G1 mode 15 URDF, and on the RIGHT hand the
printed camera mount with its D405.

    ~/miniforge3/envs/tv/bin/python hv1v2/make_hv1v2_dex1_urdf.py
    ~/miniforge3/envs/tv/bin/python hv1v2/make_hv1v2_dex1_urdf.py --view    # look at it
    ~/miniforge3/envs/tv/bin/python hv1v2/make_hv1v2_dex1_urdf.py --src DIR # another export

Writes hv1v2/urdf/HV1V2_with_dex1_1.urdf, its meshes/ and hv1v2/renders/.

WHERE EACH PART COMES FROM
  body     URDF_HV1V2_12_12_2026 (the SolidWorks export, --src). Links, joints,
           limits and inertials are copied untouched; nothing is renamed.
  hands    assets/g1_dex1_online/g1_29dof_mode_15_with_dex1_1.urdf -- the six
           {left,right}_dex1_* links, their meshes, inertials and finger
           joints, exactly as Unitree ships them. Only the mount joint
           ({side}_base_joint) is new, because the wrist is.
  mount    assets/Tibial_base_plate/camera_mount/Camara Holder (1).STL, placed
           by teleop/hand_cam_mount.py -- the same file and the same placement
           the G1 pipeline uses, because it is the same part on the same
           gripper neck. Mass 83 g (this print; the G1's weighed 65 g).
  camera   the D405 as a 42 x 42 x 23 mm box, 60 g, in the mount's pocket, and
           its optical frame (OpenCV: +Z forward, +X right, +Y down).

WHY THE MODE 15 HAND AND NOT THE dex1_1_service ONE
sim/g1_dex1_teleop.xml carries the dex1_1_service gripper, but everything in the
G1 pipeline that involves the camera mount (teleop/hand_cam_mount.py,
payload_model.py, approach_scene.py, curobo_robot.py) is expressed in the mode
15 hand's frame and uses its shape and inertials. The mount is the reason: it
clamps a 49 mm round neck, which the mode 15 base has and the service mesh --
a 65 mm square shell -- does not. A URDF that carries the mount therefore has
to carry the hand the mount fits.

WHERE THE HAND GOES: READ OFF THE TWO PARTS, NOT ASSUMED
The HV1V2 wrist ends in a plate (right_wrist_yaw_link) with a raised pad whose
face is at x = 50 mm. That pad has four M3 holes on a 10 x 30 mm rectangle and
four 3.9 mm pins on a 20 x 15 mm rectangle. The Dex1 base's back face has four
holes on 10 x 30 mm and four 4.0 mm holes on 20 x 15 mm. They are the same
pattern, so the plate was drawn for this gripper, and the pattern fixes the
hand completely: face to face at x = 50 mm, centred 31 mm below the wrist yaw
link's origin, with the gripper's axes parallel to the wrist's (+X approach,
jaws along +-Y, as on the G1). selfcheck() re-derives all of that from the two
meshes and fails if a new export of the wrist stops agreeing.

MESHES
MuJoCo refuses an STL with more than 200000 faces. Two of the 36 body meshes
are over (torso_link 231991, lidar_link 205097) and are reduced to 190000;
the other 34 are copied byte for byte. The reduction is measured and printed.

THE MOUNT'S COLLISION SHAPE
MuJoCo collides a mesh by its convex hull, and the mount is a thin arm with a
camera head on the end: one hull is 8x its volume and swallows the grasp. So
the mount link carries twelve convex slabs as its <collision> elements (the
decomposition teleop/approach_scene.py arrived at), and the full mesh only as
its <visual>.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import os
import shutil
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from teleop import hand_cam_mount as mount

SRC_DEFAULT = Path.home() / "Downloads" / "URDF_HV1V2_12_12_2026" / "URDF_HV1V2_12_12_2026"
G1_URDF = ROOT / "assets" / "g1_dex1_online" / "g1_29dof_mode_15_with_dex1_1.urdf"
G1_MESHES = G1_URDF.parent / "meshes"

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "urdf"
OUT_MESHES = OUT_DIR / "meshes"
OUT_URDF = OUT_DIR / "HV1V2_with_dex1_1.urdf"
RENDER_DIR = HERE / "renders"

# --- the hand on the wrist (metres, in {side}_wrist_yaw_link) -----------------
# Measured off the two meshes; see the module docstring and selfcheck().
FLANGE_X = 0.050          # the raised pad's face, where the Dex1's back face sits
FLANGE_Z = -0.031         # centre of the bolt and pin patterns
MOUNT_XYZ = (FLANGE_X, 0.0, FLANGE_Z)
BOLT_RECT_MM = (10.0, 30.0)   # y x z spacing of the four M3 holes
PIN_RECT_MM = (20.0, 15.0)    # y x z spacing of the four locating pins

# --- the tool centre point ----------------------------------------------------
# Ahead of the Dex1's back face along its approach axis. This is the number
# teleop/hand_cam_mount.py and view_camera.py already use for this hand, so
# hand_cam_mount.T_tcp_cam() is this model's hand-eye with nothing to convert.
TCP_OFFSET_X = mount.TCP_OFFSET_X

# --- what is bolted to the right hand -----------------------------------------
CAMERA_ARM = "right"
MOUNT_MASS = 0.083        # kg, given by the operator 2026-12-18 (the G1's: 0.065)
D405_MASS = 0.060         # kg, unchanged
MOUNT_SLICES = 12         # collision slabs: teleop/approach_scene.py's choice
MOUNT_OVERLAP_M = 0.002
MOUNT_SAMPLES = 400_000

MAX_FACES = 190_000       # MuJoCo's STL decoder stops at 200000

STL_DTYPE = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])


# --- small helpers ------------------------------------------------------------

def stl_faces(path):
    return (path.stat().st_size - 84) // 50


def write_stl(path, tris, header):
    tris = np.asarray(tris, np.float64)
    rec = np.zeros(len(tris), dtype=STL_DTYPE)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    rec["n"] = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    rec["v"] = tris
    with open(path, "wb") as f:
        f.write(header.encode()[:80].ljust(80, b"\0"))
        f.write(struct.pack("<I", len(tris)))
        f.write(rec.tobytes())


def fmt(values):
    return " ".join(f"{v:.10g}" for v in np.asarray(values, float).ravel())


def rpy_from_matrix(R):
    """URDF fixed-axis roll, pitch, yaw: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    return np.array([np.arctan2(R[2, 1], R[2, 2]),
                     np.arctan2(-R[2, 0], np.hypot(R[2, 1], R[2, 2])),
                     np.arctan2(R[1, 0], R[0, 0])])


def sha12(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


# --- meshes -------------------------------------------------------------------

def reduce_mesh(src, dst, target):
    """
    Bring an STL under MuJoCo's face limit, and say what that cost.

    Quadric decimation after welding the STL's duplicated vertices. Returns
    (faces before, faces after, worst deviation in mm), the deviation measured
    both ways between the two surfaces so a removed feature cannot hide.
    """
    import open3d as o3d
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    full = o3d.io.read_triangle_mesh(str(src))
    n0 = len(full.triangles)
    full.remove_duplicated_vertices()
    full.remove_degenerate_triangles()
    full.remove_duplicated_triangles()
    small = full.simplify_quadric_decimation(int(target))

    def worst(a, b, n=80_000):
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(b))
        p = np.asarray(a.sample_points_uniformly(n).points, np.float32)
        return float(scene.compute_distance(o3d.core.Tensor(p)).numpy().max()) * 1000.0

    dev = max(worst(small, full), worst(full, small))
    V, F = np.asarray(small.vertices), np.asarray(small.triangles)
    write_stl(dst, V[F], f"{src.name} reduced from {n0} faces")
    return n0, len(F), dev


def copy_body_meshes(src_meshes, names):
    """The body's meshes into OUT_MESHES; only the over-limit ones are touched."""
    OUT_MESHES.mkdir(parents=True, exist_ok=True)
    reduced = []
    for name in sorted(names):
        src, dst = src_meshes / name, OUT_MESHES / name
        if not src.exists():
            sys.exit(f"missing mesh {src}")
        n = stl_faces(src)
        if n <= MAX_FACES:
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                shutil.copyfile(src, dst)
            continue
        stamp = dst.with_suffix(".reduced")
        key = f"{sha12(src)} {MAX_FACES}"
        if dst.exists() and stamp.exists() and stamp.read_text().split("|")[0] == key:
            reduced.append((name, n) + tuple(float(x) for x in stamp.read_text().split("|")[1:]))
            continue
        n0, n1, dev = reduce_mesh(src, dst, MAX_FACES)
        stamp.write_text(f"{key}|{n1}|{dev:.4f}")
        reduced.append((name, n0, float(n1), dev))
    return reduced


# --- the mount and the camera, all in the Dex1 base frame ---------------------

def shell_inertial(mesh, mass):
    """
    Mass properties of a mesh treated as a uniform WALL: (com, 3x3 inertia
    about the com). The mount's STL is not watertight, so it cannot be
    integrated as a solid, and a print is a wall with infill anyway -- the
    same choice teleop/payload_model.py makes for its centre of mass.

    Exact for the triangles given: over a triangle (a, b, c) of area A,
    integral(p p^T) = A/12 (aa^T + bb^T + cc^T + (a+b+c)(a+b+c)^T).
    """
    T = np.asarray(mesh.triangles, float)
    A = np.asarray(mesh.area_faces, float)
    com = (T.mean(axis=1) * A[:, None]).sum(0) / A.sum()
    s = T.sum(axis=1)
    S = (np.einsum("n,nki,nkj->ij", A, T, T) + np.einsum("n,ni,nj->ij", A, s, s)) / 12.0
    C = S / A.sum() - np.outer(com, com)
    return com, mass * (np.trace(C) * np.eye(3) - C)


def mount_collision_slabs(mesh):
    """
    The mount as convex slabs along its arm (+X of the Dex1 frame), each the
    hull of the surface points in it, adjacent slabs sharing MOUNT_OVERLAP_M so
    there is no seam. Same construction and parameters as
    teleop/approach_scene.mount_hulls(), in this model's own Dex1 frame.
    """
    import trimesh
    S, _ = trimesh.sample.sample_surface(mesh, MOUNT_SAMPLES, seed=0)
    P = np.vstack([np.asarray(S, float), np.asarray(mesh.vertices, float)])
    edges = np.linspace(P[:, 0].min(), P[:, 0].max(), MOUNT_SLICES + 1)
    slabs = []
    for i in range(MOUNT_SLICES):
        Q = P[(P[:, 0] >= edges[i] - MOUNT_OVERLAP_M) & (P[:, 0] <= edges[i + 1] + MOUNT_OVERLAP_M)]
        if len(Q) >= 4:
            slabs.append(trimesh.Trimesh(vertices=Q).convex_hull)
    return slabs


def d405_body_T():
    """The D405 housing's centre in the Dex1 frame, axes along the optical frame's."""
    T = mount.hand_cam_T_dex1(sensor_dx=0.0).copy()     # the CAD housing, no sensor step
    T[:3, 3] -= mount.D405_CENTRE_TO_LENS * T[:3, 2]
    return T


def box_inertia(mass, size):
    a, b, c = size
    return mass / 12.0 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])


# --- the flange: what fixes the hand's pose -----------------------------------

def _loops(mesh, x):
    """Closed loops of the mesh's section at x: [(y, z, diameter, is_hole)] in mm."""
    sec = mesh.section(plane_origin=[x, 0, 0], plane_normal=[1, 0, 0])
    if sec is None:
        return []
    planar, T = sec.to_2D()
    out = []

    def lift(ring):
        c = np.array(ring.centroid.coords[0])
        p = (T @ np.r_[c, 0.0, 1.0])[:3] * 1000.0
        b = ring.bounds
        return p[1], p[2], 0.5 * ((b[2] - b[0]) + (b[3] - b[1])) * 1000.0

    from shapely.geometry import Polygon
    for poly in planar.polygons_full:
        out.append(lift(poly) + (False,))
        out += [lift(Polygon(h)) + (True,) for h in poly.interiors]
    return out


def _rect(points):
    """Centre and (y, z) spacing of four points that form a rectangle."""
    P = np.array([(p[0], p[1]) for p in points])
    return P.mean(axis=0), P.max(axis=0) - P.min(axis=0)


def flange_patterns(wrist_stl, dex1_stl):
    """The bolt and pin rectangles on the wrist plate and on the Dex1's back face."""
    import trimesh
    wrist = trimesh.load(str(wrist_stl))
    dex1 = trimesh.load(str(dex1_stl))
    nx = np.asarray(wrist.face_normals)[:, 0] > 0.999
    cx = np.round(np.asarray(wrist.triangles_center)[nx, 0], 4)
    area = {x: float(np.asarray(wrist.area_faces)[nx][cx == x].sum()) for x in np.unique(cx)}
    # the pad: the outermost +x face that is a real surface, not a pin's tip
    pad_x = max(x for x, a in area.items() if a > 300e-6)
    w_bolts = [l for l in _loops(wrist, pad_x - 0.001) if l[3] and 2.5 < l[2] < 4.5]
    w_pins = [l for l in _loops(wrist, pad_x + 0.001) if not l[3] and 3.0 < l[2] < 5.0]
    d_holes = [l for l in _loops(dex1, 0.0005) if l[3]]
    d_bolts = [l for l in d_holes if abs(abs(l[0]) - 5.0) < 0.5 and abs(abs(l[1]) - 15.0) < 1.0]
    d_pins = [l for l in d_holes if abs(abs(l[0]) - 10.0) < 0.5 and abs(abs(l[1]) - 7.5) < 1.0]
    return dict(pad_x=pad_x, dex1_back_x=float(dex1.bounds[0, 0]),
                w_bolts=w_bolts, w_pins=w_pins, d_bolts=d_bolts, d_pins=d_pins)


def selfcheck(src_meshes):
    """Re-derive the hand's mount pose from the wrist plate and the Dex1 base."""
    print("flange check: the wrist plate against the Dex1's back face")
    good = True
    for side in ("right", "left"):
        f = flange_patterns(src_meshes / f"{side}_wrist_yaw_link.STL", G1_MESHES / "Dex1_base_link.STL")
        checks = [(f"{side}: pad face at x {f['pad_x']*1000:.2f} mm (stored {FLANGE_X*1000:.1f})",
                   abs(f["pad_x"] - FLANGE_X) < 2e-4),
                  (f"{side}: Dex1 back face at x {f['dex1_back_x']*1000:+.2f} mm of its own frame",
                   abs(f["dex1_back_x"]) < 2e-4)]
        for what, w, d, want in (("bolt holes", f["w_bolts"], f["d_bolts"], BOLT_RECT_MM),
                                 ("locating pins", f["w_pins"], f["d_pins"], PIN_RECT_MM)):
            if len(w) != 4 or len(d) != 4:
                checks.append((f"{side}: {what}: found {len(w)} on the wrist, {len(d)} on the Dex1 (want 4 and 4)", False))
                continue
            (wc, ws), (dc, ds) = _rect(w), _rect(d)
            centre = wc - dc                      # where the Dex1 origin lands on the wrist
            checks.append((f"{side}: {what}: wrist {ws[0]:.2f} x {ws[1]:.2f} mm, Dex1 {ds[0]:.2f} x {ds[1]:.2f} mm "
                           f"(want {want[0]:.0f} x {want[1]:.0f})",
                           float(np.abs(ws - want).max()) < 0.25 and float(np.abs(ds - want).max()) < 0.25))
            checks.append((f"{side}: {what}: put the Dex1 origin at y {centre[0]:+.2f}, z {centre[1]:+.2f} mm "
                           f"(stored {MOUNT_XYZ[1]*1000:+.1f}, {MOUNT_XYZ[2]*1000:+.1f})",
                           abs(centre[0] - MOUNT_XYZ[1] * 1000) < 0.25 and abs(centre[1] - MOUNT_XYZ[2] * 1000) < 0.25))
        for msg, ok in checks:
            print(f"  {'PASS' if ok else 'FAIL'}  {msg}")
            good &= bool(ok)
    return good


# --- the URDF -----------------------------------------------------------------

def add_inertial(link, com, mass, I):
    inert = ET.SubElement(link, "inertial")
    ET.SubElement(inert, "origin", xyz=fmt(com), rpy="0 0 0")
    ET.SubElement(inert, "mass", value=f"{mass:.10g}")
    ET.SubElement(inert, "inertia", ixx=f"{I[0, 0]:.6e}", ixy=f"{I[0, 1]:.6e}", ixz=f"{I[0, 2]:.6e}",
                  iyy=f"{I[1, 1]:.6e}", iyz=f"{I[1, 2]:.6e}", izz=f"{I[2, 2]:.6e}")


def add_geometry(link, tag, geometry, rgba=None):
    e = ET.SubElement(link, tag)
    ET.SubElement(e, "origin", xyz="0 0 0", rpy="0 0 0")
    g = ET.SubElement(e, "geometry")
    ET.SubElement(g, *geometry[:1], **geometry[1])
    if rgba is not None:
        m = ET.SubElement(e, "material", name="")
        ET.SubElement(m, "color", rgba=fmt(rgba))


def add_fixed(robot, name, parent, child, T):
    j = ET.SubElement(robot, "joint", name=name, type="fixed")
    ET.SubElement(j, "origin", xyz=fmt(T[:3, 3]), rpy=fmt(rpy_from_matrix(T[:3, :3])))
    ET.SubElement(j, "parent", link=parent)
    ET.SubElement(j, "child", link=child)


def build_urdf(src):
    src_urdf = next(iter(sorted((src / "urdf").glob("*.urdf"))), None)
    if src_urdf is None:
        sys.exit(f"no URDF under {src / 'urdf'}")
    tree = ET.parse(src_urdf)
    robot = tree.getroot()
    source_name = robot.get("name")
    robot.set("name", "HV1V2_with_dex1_1")

    # the body: mesh paths only
    names = set()
    for mesh in robot.iter("mesh"):
        name = mesh.get("filename").replace("\\", "/").split("/")[-1]
        names.add(name)
        mesh.set("filename", f"meshes/{name}")
    reduced = copy_body_meshes(src / "meshes", names)
    for name, n0, n1, dev in reduced:
        print(f"  {name}: {n0} faces -> {int(n1)} (MuJoCo's limit is 200000), worst deviation {dev:.3f} mm")
    body_links = {l.get("name") for l in robot.findall("link")}

    # the hands, as Unitree ships them
    g1 = ET.parse(G1_URDF).getroot()
    hand_links = [l for l in g1.findall("link") if "_dex1_" in l.get("name")]
    hand_names = {l.get("name") for l in hand_links}
    hand_meshes = set()
    for side in ("right", "left"):
        wrist = f"{side}_wrist_yaw_link"
        assert wrist in body_links, f"{wrist} is not in {src_urdf.name}"
        for link in hand_links:
            if link.get("name").startswith(side):
                new = copy.deepcopy(link)
                hand_meshes |= {Path(m.get("filename")).name for m in new.iter("mesh")}
                robot.append(new)
        T = np.eye(4)
        T[:3, 3] = MOUNT_XYZ
        add_fixed(robot, f"{side}_base_joint", wrist, f"{side}_dex1_base_link", T)
        for joint in g1.findall("joint"):
            parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
            if child in hand_names and child.startswith(side) and parent in hand_names:
                robot.append(copy.deepcopy(joint))
    for name in sorted(hand_meshes):
        shutil.copyfile(G1_MESHES / name, OUT_MESHES / name)

    # the mount and the camera, on one hand
    base = f"{CAMERA_ARM}_dex1_base_link"
    mesh = mount.mount_mesh_dex1()                    # already in the Dex1 frame, metres
    write_stl(OUT_MESHES / "camera_mount.STL", mesh.triangles, "camera mount, Dex1 base frame, metres")
    com, I = shell_inertial(mesh, MOUNT_MASS)
    link = ET.SubElement(robot, "link", name=f"{CAMERA_ARM}_camera_mount")
    add_inertial(link, com, MOUNT_MASS, I)
    add_geometry(link, "visual", ("mesh", {"filename": "meshes/camera_mount.STL"}), rgba=(0.13, 0.13, 0.14, 1))
    slabs = mount_collision_slabs(mesh)
    for old in OUT_MESHES.glob("camera_mount_col_*.STL"):
        old.unlink()
    for i, slab in enumerate(slabs):
        name = f"camera_mount_col_{i:02d}.STL"
        write_stl(OUT_MESHES / name, slab.triangles, f"camera mount collision slab {i}")
        add_geometry(link, "collision", ("mesh", {"filename": f"meshes/{name}"}))
    add_fixed(robot, f"{CAMERA_ARM}_camera_mount_joint", base, f"{CAMERA_ARM}_camera_mount", np.eye(4))

    link = ET.SubElement(robot, "link", name=f"{CAMERA_ARM}_d405_body")
    add_inertial(link, np.zeros(3), D405_MASS, box_inertia(D405_MASS, mount.D405_SIZE))
    box = ("box", {"size": fmt(mount.D405_SIZE)})
    add_geometry(link, "visual", box, rgba=(0.75, 0.76, 0.78, 1))
    add_geometry(link, "collision", box)
    add_fixed(robot, f"{CAMERA_ARM}_d405_body_joint", base, f"{CAMERA_ARM}_d405_body", d405_body_T())

    # the optical frame carries nothing: it is a frame, and the bulk is the link above
    ET.SubElement(robot, "link", name=f"{CAMERA_ARM}_hand_cam_optical")
    add_fixed(robot, f"{CAMERA_ARM}_hand_cam_optical_joint", base, f"{CAMERA_ARM}_hand_cam_optical",
              mount.hand_cam_T_dex1())

    mj = ET.SubElement(robot, "mujoco")
    ET.SubElement(mj, "compiler", meshdir="meshes", discardvisual="false")
    robot.insert(0, ET.Comment(
        f" HV1V2 body ({source_name}, {src_urdf.name} sha256 {sha12(src_urdf)}) with the Dex1-1 hands of Unitree's "
        f"g1_29dof_mode_15_with_dex1_1.urdf, mounted on the wrist plates' own bolt pattern "
        f"(xyz {fmt(MOUNT_XYZ)} in each wrist_yaw_link, no rotation), and on the {CAMERA_ARM} hand the printed "
        f"camera mount ({MOUNT_MASS*1000:.0f} g) and a D405 ({D405_MASS*1000:.0f} g) placed by "
        f"teleop/hand_cam_mount.py. Finger joints: +q opens. "
        f"Generated by hv1v2/make_hv1v2_dex1_urdf.py; edit that, not this. "))
    ET.indent(tree, "  ")
    tree.write(OUT_URDF, encoding="utf-8", xml_declaration=True)
    n_mesh = len({Path(m.get("filename")).name for m in robot.iter("mesh")})
    size = sum(p.stat().st_size for p in OUT_MESHES.glob("*.STL")) + sum(p.stat().st_size for p in OUT_MESHES.glob("*.stl"))
    print(f"wrote {OUT_URDF.relative_to(ROOT)}: {len(robot.findall('link'))} links, {len(robot.findall('joint'))} joints, "
          f"{n_mesh} meshes ({size/1e6:.0f} MB in {OUT_MESHES.relative_to(ROOT)}/)")
    return len(slabs)


def loadable_copy(urdf=OUT_URDF):
    """
    MuJoCo joins meshdir with the filename, so write a copy with bare filenames
    and an absolute meshdir, keeping fixed links as bodies so that frames such
    as right_hand_cam_optical survive the import.
    """
    tree = ET.parse(urdf)
    for mesh in tree.getroot().iter("mesh"):
        mesh.set("filename", os.path.basename(mesh.get("filename")))
    compiler = tree.getroot().find("mujoco").find("compiler")
    compiler.set("meshdir", str(urdf.parent / "meshes"))
    compiler.set("fusestatic", "false")
    path = urdf.parent / "_mujoco_load.urdf"
    tree.write(path)
    return path


# --- looking at it ------------------------------------------------------------

def load_spec():
    import mujoco
    spec = mujoco.MjSpec.from_file(str(loadable_copy()))
    for side in ("left", "right"):
        spec.body(f"{side}_dex1_base_link").add_site(
            name=f"{side}_tcp", pos=[TCP_OFFSET_X, 0, 0], size=[0.004, 0, 0], rgba=[0, 1, 1, 1])
    return spec


def standing_height(model, data):
    """How high the pelvis must sit for the lowest point of the robot to touch the floor."""
    lo = np.inf
    for g in range(model.ngeom):
        mid = model.geom_dataid[g]
        if mid < 0:
            continue
        v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        lo = min(lo, float((data.geom_xpos[g] + v @ data.geom_xmat[g].reshape(3, 3).T)[:, 2].min()))
    return -lo


def finger_geoms(model, side):
    out = []
    for k in (1, 2):
        b = model.body(f"{side}_dex1_finger_link_{k}").id
        out.append(next(g for g in range(model.ngeom) if model.geom_bodyid[g] == b and model.geom_contype[g]))
    return out


def set_grip(model, data, q):
    import mujoco
    for side in ("left", "right"):
        for k in (1, 2):
            data.qpos[model.jnt_qposadr[model.joint(f"{side}_dex1_finger_joint_{k}").id]] = q
    mujoco.mj_forward(model, data)


def verify_and_render():
    import cv2
    import mujoco

    spec = load_spec()
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    pelvis_z = standing_height(model, data)
    spec.body("pelvis").pos = [0, 0, pelvis_z]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1200
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.worldbody.add_light(pos=[1.5, -1.5, 3.0], dir=[-0.4, 0.4, -1], diffuse=[0.6, 0.6, 0.6])
    spec.worldbody.add_light(pos=[-1.5, 1.5, 3.0], dir=[0.4, -0.4, -1], diffuse=[0.3, 0.3, 0.3])
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], rgba=[0.30, 0.33, 0.38, 1])
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    sub = lambda name: float(model.body_subtreemass[model.body(name).id])
    one = lambda name: float(model.body_mass[model.body(name).id])
    print(f"MuJoCo: nq {model.nq}, {model.nbody} bodies, {model.ngeom} geoms; standing pelvis height {pelvis_z:.4f} m")
    print(f"  mass: whole robot {sub('pelvis'):.3f} kg")
    for side in ("right", "left"):
        hand = sub(f"{side}_dex1_base_link")
        extra = ""
        if side == CAMERA_ARM:
            extra = (f", of which mount {one(f'{side}_camera_mount')*1000:.0f} g and camera "
                     f"{one(f'{side}_d405_body')*1000:.0f} g")
        print(f"  mass: on the {side} wrist plate {hand*1000:.0f} g (Dex1 base {one(f'{side}_dex1_base_link')*1000:.0f} g, "
              f"fingers 2 x {one(f'{side}_dex1_finger_link_1')*1000:.0f} g{extra})")

    # the hand on the plate
    good = True
    for side in ("right", "left"):
        w, d = model.body(f"{side}_wrist_yaw_link").id, model.body(f"{side}_dex1_base_link").id
        Rw = data.xmat[w].reshape(3, 3)
        p = Rw.T @ (data.xpos[d] - data.xpos[w])
        same = np.allclose(Rw.T @ data.xmat[d].reshape(3, 3), np.eye(3), atol=1e-9)
        tcp = Rw.T @ (data.site(f"{side}_tcp").xpos - data.xpos[w])
        ok = np.allclose(p, MOUNT_XYZ, atol=1e-9) and same
        good &= bool(ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {side}: Dex1 base at {np.round(p*1000, 2)} mm in the wrist yaw link, "
              f"axes parallel: {same}; TCP at {np.round(tcp*1000, 2)} mm")

    # the jaws: +q opens, and by how much
    fromto = np.zeros(6)
    lo, hi = model.jnt_range[model.joint("right_dex1_finger_joint_1").id]
    gaps = []
    for q in (lo, 0.0, hi):
        set_grip(model, data, q)
        g = finger_geoms(model, "right")
        gaps.append(mujoco.mj_geomDistance(model, data, g[0], g[1], 0.3, fromto) * 1000.0)
    slope = (gaps[2] - gaps[0]) / (hi - lo) / 1000.0
    print(f"  jaws: gap {gaps[0]:.1f} mm at q {lo:+.4f}, {gaps[1]:.1f} mm at 0, {gaps[2]:.1f} mm at q {hi:+.4f}: "
          f"gap = {gaps[1]:.1f} mm + {slope:.3f} x q[mm] per finger pair")
    set_grip(model, data, hi)

    # the camera: this model's hand-eye must be hand_cam_mount's, to the last digit
    b, c = model.body(f"{CAMERA_ARM}_dex1_base_link").id, model.body(f"{CAMERA_ARM}_hand_cam_optical").id
    T_b, T_c = np.eye(4), np.eye(4)
    T_b[:3, :3], T_b[:3, 3] = data.xmat[b].reshape(3, 3), data.xpos[b]
    T_c[:3, :3], T_c[:3, 3] = data.xmat[c].reshape(3, 3), data.xpos[c]
    got = np.linalg.inv(T_b) @ T_c
    err_t = float(np.linalg.norm(got[:3, 3] - mount.hand_cam_T_dex1()[:3, 3])) * 1000
    err_r = float(np.degrees(np.arccos(np.clip((np.trace(got[:3, :3].T @ mount.hand_cam_T_dex1()[:3, :3]) - 1) / 2, -1, 1))))
    ok = err_t < 1e-3 and err_r < 1e-3
    good &= ok
    t = mount.T_tcp_cam()[:3, 3] * 1000
    print(f"  {'PASS' if ok else 'FAIL'}  camera optical frame vs hand_cam_mount.hand_cam_T_dex1(): {err_t:.4f} mm, {err_r:.4f} deg; "
          f"optical origin in the TCP frame [{t[0]:+.1f} {t[1]:+.1f} {t[2]:+.1f}] mm")

    # does the hand clear the forearm over the whole wrist range?
    arm = [g for g in range(model.ngeom) if model.geom_contype[g] and model.body(model.geom_bodyid[g]).name in
           (f"{CAMERA_ARM}_elbow_link", f"{CAMERA_ARM}_wrist_roll_link", f"{CAMERA_ARM}_wrist_pitch_link")]
    hand = [g for g in range(model.ngeom) if model.geom_contype[g] and model.body(model.geom_bodyid[g]).name in
            (f"{CAMERA_ARM}_dex1_base_link", f"{CAMERA_ARM}_dex1_finger_link_1", f"{CAMERA_ARM}_dex1_finger_link_2",
             f"{CAMERA_ARM}_camera_mount", f"{CAMERA_ARM}_d405_body")]
    jp, jy = model.joint(f"{CAMERA_ARM}_wrist_pitch_joint"), model.joint(f"{CAMERA_ARM}_wrist_yaw_joint")
    worst = (np.inf, None, None, None, None)
    for qp in np.linspace(*model.jnt_range[jp.id], 7):
        for qy in np.linspace(*model.jnt_range[jy.id], 9):
            data.qpos[model.jnt_qposadr[jp.id]], data.qpos[model.jnt_qposadr[jy.id]] = qp, qy
            mujoco.mj_forward(model, data)
            for h in hand:
                for a in arm:
                    dist = mujoco.mj_geomDistance(model, data, h, a, 0.2, fromto)
                    if dist < worst[0]:
                        worst = (dist, model.body(model.geom_bodyid[h]).name, model.body(model.geom_bodyid[a]).name, qp, qy)
    data.qpos[model.jnt_qposadr[jp.id]] = data.qpos[model.jnt_qposadr[jy.id]] = 0.0
    mujoco.mj_forward(model, data)
    print(f"  hand to forearm over the whole wrist pitch and yaw range (convex hulls): closest {worst[0]*1000:.1f} mm, "
          f"{worst[1]} to {worst[2]} at pitch {np.degrees(worst[3]):+.0f} deg, yaw {np.degrees(worst[4]):+.0f} deg")

    def cam(lookat, distance, azimuth, elevation):
        c = mujoco.MjvCamera()
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.lookat[:], c.distance, c.azimuth, c.elevation = lookat, distance, azimuth, elevation
        return c

    def tile(r, camera, label, groups=None):
        opt = mujoco.MjvOption()
        if groups is not None:
            opt.geomgroup[:] = 0
            for g in groups:
                opt.geomgroup[g] = 1
        opt.sitegroup[:] = 1
        r.update_scene(data, camera=camera, scene_option=opt)
        img = np.ascontiguousarray(r.render()[..., ::-1])
        cv2.rectangle(img, (0, 0), (img.shape[1], 30), (25, 25, 25), -1)
        cv2.putText(img, label, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    visual = (1,)
    with mujoco.Renderer(model, 900, 640) as r:
        mid = [0.05, 0.0, pelvis_z * 0.92]
        whole = [tile(r, cam(mid, 3.1, az, -8), label, visual) for az, label in
                 ((180, "front"), (135, "front right"), (90, "right side"))]
    cv2.imwrite(str(RENDER_DIR / "hv1v2_dex1_whole.png"), np.hstack(whole))

    with mujoco.Renderer(model, 600, 800) as r:
        p = data.site("right_tcp").xpos.copy()
        w = data.body("right_wrist_yaw_link").xpos.copy()
        c = (p + w) / 2 + [0.03, 0, 0.02]
        hand_tiles = [tile(r, cam(c, 0.62, 90, -8), "right hand, from the robot's right: mount and D405", visual),
                      tile(r, cam(c, 0.62, 150, -25), "right hand, front right", visual),
                      tile(r, cam(c, 0.62, 180, -10), "right hand, from the front", visual),
                      tile(r, cam(c, 0.62, 90, -89), "right hand, from above", visual)]
        pl = data.site("left_tcp").xpos.copy()
        wl = data.body("left_wrist_yaw_link").xpos.copy()
        cl = (pl + wl) / 2
        hand_tiles += [tile(r, cam(cl, 0.55, -90, -8), "left hand, from the robot's left: no camera", visual),
                       tile(r, cam(c, 0.62, 150, -25), "right hand, collision shapes (hulls; mount in 12 slabs)", (0,))]
    cv2.imwrite(str(RENDER_DIR / "hv1v2_dex1_hands.png"),
                np.vstack([np.hstack(hand_tiles[0:3]), np.hstack(hand_tiles[3:6])]))

    # the joint between wrist and hand, close: the plate, the pins, the Dex1's back face
    with mujoco.Renderer(model, 600, 800) as r:
        f = data.body("right_dex1_base_link").xpos.copy()
        model.geom_rgba[[g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name == "right_dex1_base_link"], 3] = 0.45
        seam = [tile(r, cam(f, 0.22, 90, -5), "wrist plate to Dex1, from the right (Dex1 see-through)", visual),
                tile(r, cam(f, 0.22, 90, -80), "the same, from above", visual),
                tile(r, cam(f + [0.02, 0, 0], 0.22, 180, 0), "from the front, along the gripper axis", visual)]
    cv2.imwrite(str(RENDER_DIR / "hv1v2_dex1_flange.png"), np.hstack(seam))
    print(f"renders: {RENDER_DIR.relative_to(ROOT)}/hv1v2_dex1_whole.png, hv1v2_dex1_hands.png, hv1v2_dex1_flange.png")
    return good


def view():
    """The combined URDF in the MuJoCo viewer, standing, joints draggable from the right panel."""
    os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")     # the viewer segfaults on Wayland
    import mujoco
    import mujoco.viewer
    spec = load_spec()
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    spec.body("pelvis").pos = [0, 0, standing_height(model, data)]
    spec.worldbody.add_light(pos=[1.5, -1.5, 3.0], dir=[-0.4, 0.4, -1], diffuse=[0.6, 0.6, 0.6])
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], rgba=[0.30, 0.33, 0.38, 1])
    spec.option.gravity = [0, 0, 0]                            # a look at the model, not a simulation
    model = spec.compile()
    data = mujoco.MjData(model)
    print("viewer: the 'Control' and 'Joint' panels on the right move the joints; group 0 shows the collision shapes.")
    mujoco.viewer.launch(model, data)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=SRC_DEFAULT, help="the SolidWorks URDF package (urdf/ and meshes/)")
    ap.add_argument("--view", action="store_true", help="open the result in the MuJoCo viewer (builds first if needed)")
    args = ap.parse_args()
    if args.view and OUT_URDF.exists():
        return view()
    if not (args.src / "urdf").is_dir():
        sys.exit(f"{args.src} has no urdf/ folder; pass --src")
    ok = selfcheck(args.src / "meshes")
    if not ok:
        sys.exit("the wrist plate and the Dex1 no longer agree with the stored mount pose; nothing written")
    build_urdf(args.src)
    ok = verify_and_render()
    if args.view:
        view()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
