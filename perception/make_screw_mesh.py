#!/usr/bin/env python3
"""
M5 x 40 socket head cap screw, black-oxide steel -- the bench part, modelled
the same way as the 50 mm cube in make_fpose_bench_data.py:

    perception/assets/m5x40_shcs_black.ply          metres, vertex colours (FoundationPose mesh)
    perception/assets/m5x40_shcs_symmetry_tfs.npy   rotations about the screw axis, 4x4
    3d_model/m5x40_shcs.STL                         millimetres, binary STL (CAD / slicer)

The tracker that uses the first two is third_party/FoundationPose/fp_realsense_screw.py
(they are its defaults).

All dimensions below are millimetres. The "measured" ones were calipered on
the physical screw; the rest are ISO 4762 (socket head cap screws) and
ISO 68-1 (M5 x 0.8 thread form) values and are marked "assumed".

Object frame: +Z is the screw axis, pointing from the tip toward the head.
The origin is the mid-point of the overall length (head top <-> tip), so the
mesh is centred on its bounding box exactly like the cube was:
    head top       z = +L_TOTAL/2 = +22.435 mm
    bearing face   z = +L_TOTAL/2 - K = +17.565 mm   (underside of the head)
    thread start   z = bearing face - 16.69 = +0.875 mm
    tip            z = -L_TOTAL/2 = -22.435 mm
The hex socket has a flat centred on +X.
"""
import argparse, struct
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_ASSET = Path(__file__).resolve().parent / "assets"
OUT_STL = ROOT / "3d_model"
NAME = "m5x40_shcs"

# ---- measured on the physical screw -----------------------------------------
D_HEAD  = 8.28    # H: head diameter
K_HEAD  = 4.87    # K: head height
S_HEX   = 4.07    # S: hex socket, distance across flats
D_SHANK = 4.84    # D: plain (unthreaded) shank diameter
L_UNDER = 40.0    # length from the bearing face to the tip
L_PLAIN = 16.69   # plain shank below the head before the thread starts
# ---- assumed: ISO 4762 / ISO 68-1 for M5 x 0.8 -------------------------------
PITCH    = 0.8    # coarse pitch
D_MAJOR  = 4.90   # rolled-thread crest diameter (commercial screws run 4.90-4.98)
D_MINOR  = 3.92   # d3 = d - 1.2269 P, measured from the 4.90 crest
T_SOCKET = 2.5    # hex socket depth (ISO 4762 t_min for M5)
T_CONE   = 1.2    # conical socket bottom below the hex
C_TOP    = 0.4    # 45 deg chamfer on the top edge of the head
R_FILLET = 0.2    # under-head fillet (ISO 4762 r_min)
RUNOUT   = 1.6    # thread depth ramps in over two pitches
R_TIP    = 1.70   # radius of the flat at the tip; 45 deg chamfer above it
RGB = (32, 32, 34)                     # black-oxide steel
N_THETA = 48                           # multiple of 6 so hex corners land on grid lines
ROWS_PER_PITCH = 12                    # axial sampling of the thread (0.067 mm)
N_SYM = 12                             # symmetry copies about the axis (30 deg apart)

L_TOTAL = K_HEAD + L_UNDER
Z_TOP = L_TOTAL / 2
Z_UNDER = Z_TOP - K_HEAD
Z_THREAD = Z_UNDER - L_PLAIN
Z_TIP = -L_TOTAL / 2
R_HEAD, R_SHANK, R_MAJ, R_MIN = D_HEAD / 2, D_SHANK / 2, D_MAJOR / 2, D_MINOR / 2
THETA = np.arange(N_THETA) * 2 * np.pi / N_THETA


def r_hex(theta, across_flats=S_HEX):
    """Radius of a hexagon with flats centred on theta = 0, 60, 120 ... deg."""
    a = across_flats / 2
    t = (theta + np.pi / 6) % (np.pi / 3) - np.pi / 6
    return a / np.cos(t)


def thread_profile(u):
    """ISO external thread: radius vs axial distance u from a crest centre."""
    u = np.abs((u + PITCH / 2) % PITCH - PITCH / 2)               # fold to [0, P/2]
    crest, root = PITCH / 16, PITCH / 2 - PITCH / 8                 # crest flat P/8, root flat P/4
    f = np.clip((u - crest) / (root - crest), 0.0, 1.0)
    return R_MAJ - f * (R_MAJ - R_MIN)


def thread_radius(z, theta):
    """Right-hand helix (crest at z = z0 + P*theta/2pi), run-out at the top, chamfer at the tip."""
    r = thread_profile(z - PITCH * theta / (2 * np.pi))
    f = np.clip((Z_THREAD - z) / RUNOUT, 0.0, 1.0)
    r = (1 - f) * R_SHANK + f * r
    return np.minimum(r, R_TIP + (z - Z_TIP))


def profile_rows():
    """Rings (z, r[N_THETA]) from the bottom of the socket, out over the head, down to the tip."""
    rows = []
    hex_r = r_hex(THETA)
    rows.append((Z_TOP - T_SOCKET, hex_r))                          # bottom of the hex
    rows.append((Z_TOP, hex_r))                                     # top of the hex
    rows.append((Z_TOP, np.full(N_THETA, R_HEAD - C_TOP)))          # top face
    rows.append((Z_TOP - C_TOP, np.full(N_THETA, R_HEAD)))          # chamfer
    rows.append((Z_UNDER, np.full(N_THETA, R_HEAD)))                # head side, then bearing face
    for phi in np.linspace(0, np.pi / 2, 4):                        # under-head fillet
        rows.append((Z_UNDER - R_FILLET + R_FILLET * np.cos(phi),
                     np.full(N_THETA, R_SHANK + R_FILLET - R_FILLET * np.sin(phi))))
    dz = PITCH / ROWS_PER_PITCH                                     # plain shank is one quad strip
    for z in np.arange(Z_THREAD, Z_TIP + dz / 2, -dz):
        rows.append((z, thread_radius(z, THETA)))
    rows.append((Z_TIP, np.full(N_THETA, R_TIP)))                   # tip flat
    return rows


def screw_mesh():
    rows = profile_rows()
    V = [np.array([0.0, 0.0, Z_TOP - T_SOCKET - T_CONE])]           # socket apex
    for z, r in rows:
        V.extend(np.column_stack([r * np.cos(THETA), r * np.sin(THETA), np.full(N_THETA, z)]))
    V.append(np.array([0.0, 0.0, Z_TIP]))                           # tip centre
    V = np.array(V)
    n, m = N_THETA, len(rows) - 1
    ring = lambda i, j: 1 + i * n + (j % n)
    F = [[0, ring(0, j + 1), ring(0, j)] for j in range(n)]
    for i in range(m):
        for j in range(n):
            a, b, c, d = ring(i, j), ring(i, j + 1), ring(i + 1, j + 1), ring(i + 1, j)
            F += [[a, b, c], [a, c, d]]
    last = len(V) - 1
    F += [[last, ring(m, j), ring(m, j + 1)] for j in range(n)]
    F = np.array(F)
    vol = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6
    if vol < 0:                                                     # normals must point outward
        F = F[:, ::-1]
    return V, F


def screw_symmetries(n=N_SYM):
    """Rotations about the screw axis. Head and tip differ, so no flip."""
    out = []
    for k in range(n):
        c, s = np.cos(2 * np.pi * k / n), np.sin(2 * np.pi * k / n)
        T = np.eye(4); T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        out.append(T)
    return np.array(out)


def write_ply(path, V, F, rgb):
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(V)}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n")
        for v in V: f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {rgb[0]} {rgb[1]} {rgb[2]}\n")
        for t in F: f.write(f"3 {t[0]} {t[1]} {t[2]}\n")


def write_stl(path, V, F, name):
    nrm = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    rec = np.zeros(len(F), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = nrm, V[F]
    with open(path, "wb") as f:
        f.write(name.encode().ljust(80, b" ")[:80]); f.write(struct.pack("<I", len(F))); f.write(rec.tobytes())


def check(V_mm, F):
    """Sanity checks with trimesh when it is importable (same loader FoundationPose uses)."""
    try:
        import trimesh
    except ImportError:
        print("trimesh not installed: skipped mesh checks"); return
    m = trimesh.Trimesh(V_mm, F, process=True)
    ext = m.extents
    print(f"watertight={m.is_watertight} winding_consistent={m.is_winding_consistent} "
          f"euler={m.euler_number} volume={m.volume:.1f} mm^3 (~{m.volume*7.85e-3:.1f} g steel)")
    print(f"extents {ext[0]:.2f} x {ext[1]:.2f} x {ext[2]:.2f} mm, bounds z [{m.bounds[0,2]:.3f}, {m.bounds[1,2]:.3f}]")
    assert m.is_watertight and m.is_winding_consistent and m.volume > 0, "bad mesh"
    assert abs(ext[2] - L_TOTAL) < 1e-6 and abs(ext[0] - D_HEAD) < 1e-6, "wrong overall size"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--no-check", action="store_true"); a = ap.parse_args()
    OUT_ASSET.mkdir(parents=True, exist_ok=True); OUT_STL.mkdir(parents=True, exist_ok=True)
    V, F = screw_mesh()
    ply, npy, stl = OUT_ASSET / f"{NAME}_black.ply", OUT_ASSET / f"{NAME}_symmetry_tfs.npy", OUT_STL / f"{NAME}.STL"
    write_ply(ply, V * 1e-3, F, RGB)
    np.save(npy, screw_symmetries())
    write_stl(stl, V, F, NAME)
    print(f"mesh: {len(V)} verts, {len(F)} tris -> {ply} (m), {stl} (mm); symmetries: {N_SYM} -> {npy}")
    if not a.no_check: check(V, F)
