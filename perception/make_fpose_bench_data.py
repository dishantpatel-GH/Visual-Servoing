#!/usr/bin/env python3
"""
Synthetic RGB-D benchmark for FoundationPose on the 50 mm green cube.

Why synthetic: no RealSense is attached to the laptop, and synthetic frames
carry exact ground-truth pose, so accuracy can be measured rather than eyeballed.

What it produces, per sequence, in FoundationPose's YcbineoatReader layout:
    rgb/NNNNNN.png            8-bit RGB
    depth/NNNNNN.png          16-bit, millimetres (what YcbineoatReader expects)
    masks/NNNNNN.png          cube mask (FoundationPose needs frame 0 only)
    annotated_poses/NNNNNN.txt  4x4 T_cam_obj, OpenCV optical frame
    cam_K.txt, meta.json

Camera model is the wrist D405 as used in the sim: 848x480, vertical FOV 58 deg.
The camera follows a servo-like approach -- 30 cm down to 13 cm (the pinch
distance), elevation 45->70 deg, with lateral wander, a target that is NOT kept
centred, and optical-axis roll. Depth gets D405-like noise growing with range^2
and is zeroed outside the D405's 7-50 cm window. Two distractor cubes (red,
yellow) share the table.

Also writes the cube mesh (metres, subdivided faces so vertex normals stay flat,
green vertex colours) and the cube's 24 rotational symmetries as 4x4s.
"""
import os, json, argparse
os.environ.setdefault("MUJOCO_GL", "egl")
from itertools import permutations, product
from pathlib import Path
import numpy as np, mujoco, cv2

ROOT = Path(__file__).resolve().parent.parent
OUT_DATA = ROOT/"data"/"fpose_bench"
OUT_ASSET = Path(__file__).resolve().parent/"assets"
W, H, FOVY = 848, 480, 58.0
HALF = 0.0245
GREEN_RGB = (31, 158, 56)

XML = f"""
<mujoco model="fpose_bench">
  <visual>
    <global offwidth="{W}" offheight="{H}"/>
    <quality shadowsize="2048"/>
    <headlight ambient="0.30 0.30 0.30" diffuse="0.35 0.35 0.35" specular="0.05 0.05 0.05"/>
  </visual>
  <asset>
    <texture name="wood" type="2d" builtin="checker" rgb1="0.55 0.52 0.47" rgb2="0.60 0.57 0.52" width="256" height="256"/>
    <material name="table" texture="wood" texrepeat="10 10" specular="0.1"/>
  </asset>
  <worldbody>
    <light pos="0.30 0.25 1.2" dir="-0.25 -0.2 -1" diffuse="0.55 0.55 0.55" castshadow="true"/>
    <light pos="-0.35 0.15 1.0" dir="0.3 -0.1 -1" diffuse="0.25 0.25 0.25" castshadow="false"/>
    <geom name="table" type="box" size="0.40 0.40 0.02" pos="0 0 -0.02" material="table"/>
    <body name="cube" pos="0 0 {HALF}" euler="0 0 0.35">
      <geom name="cube_geom" type="box" size="{HALF} {HALF} {HALF}" rgba="{GREEN_RGB[0]/255:.3f} {GREEN_RGB[1]/255:.3f} {GREEN_RGB[2]/255:.3f} 1"/>
    </body>
    <body name="distractor_red" pos="0.095 0.055 {HALF}" euler="0 0 -0.4">
      <geom type="box" size="{HALF} {HALF} {HALF}" rgba="0.80 0.12 0.12 1"/>
    </body>
    <body name="distractor_yellow" pos="-0.085 0.075 {HALF}" euler="0 0 0.9">
      <geom type="box" size="{HALF} {HALF} {HALF}" rgba="0.90 0.75 0.10 1"/>
    </body>
    <body name="cam_rig" mocap="true" pos="0 -0.2 0.2">
      <camera name="cam" fovy="{FOVY}" resolution="{W} {H}"/>
    </body>
  </worldbody>
</mujoco>
"""

R_MJ2CV = np.diag([1.0, -1.0, -1.0])

def look_at_R(pos, target, roll=0.0, up=np.array([0.0, 0.0, 1.0])):
    """MuJoCo camera frame: +X right, +Y up, -Z view."""
    f = target - pos; f /= np.linalg.norm(f); z = -f
    x = np.cross(up, z); x /= np.linalg.norm(x); y = np.cross(z, x)
    R = np.column_stack([x, y, z])
    c, s = np.cos(roll), np.sin(roll)
    return R @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def trajectory(n):
    target0 = np.array([0.0, 0.0, HALF])
    for i in range(n):
        s = i / (n - 1)
        dist = 0.30 + (0.13 - 0.30) * s
        elev = np.deg2rad(45 + 25 * s)
        azim = np.deg2rad(-90 + 40 * s + 8 * np.sin(2 * np.pi * 1.5 * s))
        pos = target0 + dist * np.array([np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)])
        look = target0 + np.array([0.020 * np.sin(2 * np.pi * s), 0.015 * np.cos(2 * np.pi * 1.3 * s), 0.0])
        roll = np.deg2rad(10 * np.sin(2 * np.pi * 0.8 * s))
        yield dist, pos, look_at_R(pos, look, roll)

def cube_mesh(half=HALF, n=8):
    """Subdivided faces: after trimesh merges duplicate positions only edge
    vertices get averaged normals, so faces shade flat under nvdiffrast."""
    V, F = [], []
    for k in range(3):
        i, j = [a for a in range(3) if a != k]
        for sgn in (+1.0, -1.0):
            base = len(V)
            for a in range(n + 1):
                for b in range(n + 1):
                    p = [0.0, 0.0, 0.0]
                    p[i] = -half + 2 * half * a / n
                    p[j] = -half + 2 * half * b / n
                    p[k] = sgn * half
                    V.append(p)
            outward = np.zeros(3); outward[k] = sgn
            for a in range(n):
                for b in range(n):
                    v00 = base + a * (n + 1) + b; v10 = v00 + n + 1; v01 = v00 + 1; v11 = v10 + 1
                    for tri in ([v00, v10, v11], [v00, v11, v01]):
                        P = np.array([V[t] for t in tri])
                        if np.cross(P[1] - P[0], P[2] - P[0]) @ outward < 0: tri = tri[::-1]
                        F.append(tri)
    return np.array(V), np.array(F)

def write_ply(path, V, F, rgb):
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(V)}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n")
        for v in V: f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {rgb[0]} {rgb[1]} {rgb[2]}\n")
        for t in F: f.write(f"3 {t[0]} {t[1]} {t[2]}\n")

def cube_symmetries():
    out = []
    for perm in permutations(range(3)):
        for sign in product((1.0, -1.0), repeat=3):
            M = np.zeros((3, 3))
            for i, j in enumerate(perm): M[i, j] = sign[i]
            if abs(np.linalg.det(M) - 1.0) < 1e-9:
                T = np.eye(4); T[:3, :3] = M; out.append(T)
    return np.array(out)

def render_sequence(name, n, seed):
    out = OUT_DATA / name
    for sub in ("rgb", "depth", "masks", "annotated_poses"): (out / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    m = mujoco.MjModel.from_xml_string(XML); d = mujoco.MjData(m)
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "cam")
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
    fy = (H / 2) / np.tan(np.deg2rad(FOVY) / 2)
    K = np.array([[fy, 0, W / 2], [0, fy, H / 2], [0, 0, 1.0]])
    np.savetxt(out / "cam_K.txt", K)
    r_rgb = mujoco.Renderer(m, H, W)
    r_dep = mujoco.Renderer(m, H, W); r_dep.enable_depth_rendering()
    r_seg = mujoco.Renderer(m, H, W); r_seg.enable_segmentation_rendering()
    stats = []
    for i, (dist, pos, R) in enumerate(trajectory(n)):
        q = np.zeros(4); mujoco.mju_mat2Quat(q, R.flatten())
        d.mocap_pos[0] = pos; d.mocap_quat[0] = q
        mujoco.mj_forward(m, d)
        r_rgb.update_scene(d, camera=cid); rgb = r_rgb.render().astype(np.float32)
        r_dep.update_scene(d, camera=cid); z = r_dep.render().astype(np.float64)
        r_seg.update_scene(d, camera=cid); seg = r_seg.render()[:, :, 0]
        rgb = np.clip(rgb + rng.normal(0, 2.0, rgb.shape), 0, 255).astype(np.uint8)
        z = z + rng.normal(0, 1, z.shape) * 0.0005 * (z / 0.15) ** 2          # D405-like, grows with range^2
        z[(z < 0.07) | (z > 0.50)] = 0.0                                          # outside D405 window
        mask = (seg == gid)
        T_wc = np.eye(4); T_wc[:3, :3] = R @ R_MJ2CV; T_wc[:3, 3] = pos
        T_wo = np.eye(4); T_wo[:3, :3] = d.xmat[bid].reshape(3, 3); T_wo[:3, 3] = d.xpos[bid]
        T_co = np.linalg.inv(T_wc) @ T_wo
        assert T_co[2, 3] > 0.05, "cube behind camera"
        uv = K @ (T_co[:3, 3] / T_co[2, 3])
        u, v = int(round(uv[0])), int(round(uv[1]))
        centre_in_mask = bool(0 <= u < W and 0 <= v < H and mask[v, u])
        cv2.imwrite(str(out / "rgb" / f"{i:06d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(out / "depth" / f"{i:06d}.png"), np.round(z * 1000).astype(np.uint16))
        cv2.imwrite(str(out / "masks" / f"{i:06d}.png"), (mask * 255).astype(np.uint8))
        np.savetxt(out / "annotated_poses" / f"{i:06d}.txt", T_co)
        stats.append(dict(i=i, dist_m=round(float(dist), 4), cube_px=int(mask.sum()),
                          centre_in_mask=centre_in_mask, valid_depth_frac=round(float((z > 0).mean()), 3)))
    for r in (r_rgb, r_dep, r_seg): r.close()
    meta = dict(name=name, frames=n, width=W, height=H, fovy_deg=FOVY, K=K.tolist(), depth_png_units="mm",
                depth_noise="sigma = 0.5 mm * (z/0.15 m)^2, zeroed outside [0.07, 0.50] m",
                path="distance 0.30->0.13 m, elevation 45->70 deg, azimuth sweep + wander, off-centre target, +/-10 deg roll",
                cube_half_m=HALF, stats=stats)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    c = [s["cube_px"] for s in stats]
    print(f"  {name:14s} {n:4d} frames | cube area {c[0]} px (30 cm) -> {c[-1]} px (13 cm) | "
          f"GT centre inside mask {sum(s['centre_in_mask'] for s in stats)}/{n} | "
          f"valid depth {stats[0]['valid_depth_frac']:.0%} -> {stats[-1]['valid_depth_frac']:.0%}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--nominal", type=int, default=240); ap.add_argument("--fast", type=int, default=80)
    a = ap.parse_args()
    OUT_ASSET.mkdir(parents=True, exist_ok=True)
    V, F = cube_mesh()
    write_ply(OUT_ASSET / "cube_50mm_green.ply", V, F, GREEN_RGB)
    np.save(OUT_ASSET / "cube_symmetry_tfs.npy", cube_symmetries())
    print(f"mesh: {len(V)} verts, {len(F)} tris -> {OUT_ASSET/'cube_50mm_green.ply'}; symmetries: {len(cube_symmetries())}")
    render_sequence("cube50_nominal", a.nominal, seed=0)   # ~0.7 mm and ~0.17 deg of camera motion per frame
    render_sequence("cube50_fast", a.fast, seed=1)         # same path in 1/3 the frames
    print(f"-> {OUT_DATA}")
