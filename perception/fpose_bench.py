#!/usr/bin/env python3
"""
Benchmark FoundationPose on the synthetic 50 mm cube sequences.
Runs INSIDE the foundationpose container.

Answers three questions:
  1. latency  - init, register (cold and warm), and per-frame track_one, with a
                stage breakdown (depth erode, bilateral filter, refiner). Reported
                as mean / p50 / p90 / p99 / max after a warm-up window.
  2. memory   - torch peak allocated/reserved, and total device use from nvidia-smi
                (which also sees nvdiffrast and warp allocations outside torch).
  3. accuracy - translation error, rotation error MODULO the cube's 24 rotational
                symmetries, and ADD-S, against ground truth, per frame.

Timing wraps every stage in torch.cuda.synchronize() so GPU work is attributed to
the stage that queued it. track_one already syncs when it copies the pose to CPU,
so this adds little overhead.
"""
import argparse, glob, json, logging, os, subprocess, sys, time
from itertools import permutations, product
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--fp_dir", required=True)
ap.add_argument("--scene", required=True)
ap.add_argument("--mesh", required=True)
ap.add_argument("--est_iter", type=int, default=5)
ap.add_argument("--track_iters", default="2,1")
ap.add_argument("--downscale", type=float, default=1.0)
ap.add_argument("--use_sym", type=int, default=1)
ap.add_argument("--warmup", type=int, default=10)
ap.add_argument("--out", required=True)
a = ap.parse_args()

sys.path.insert(0, a.fp_dir); os.chdir(a.fp_dir)
import cv2, imageio, torch, trimesh
import nvdiffrast.torch as dr
import estimater as E
logging.getLogger().setLevel(logging.WARNING)
for h in logging.getLogger().handlers: h.setLevel(logging.WARNING)

def sync(): torch.cuda.synchronize()
def smi_mb():
    try:
        return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).decode().split()[0])
    except Exception:
        return -1

def cube_syms():
    out = []
    for perm in permutations(range(3)):
        for sign in product((1.0, -1.0), repeat=3):
            M = np.zeros((3, 3))
            for i, j in enumerate(perm): M[i, j] = sign[i]
            if abs(np.linalg.det(M) - 1) < 1e-9:
                T = np.eye(4); T[:3, :3] = M; out.append(T)
    return np.array(out)
SYM = cube_syms()

# ---- load everything into RAM first so disk I/O never enters a timing ------
rgb_files = sorted(glob.glob(f"{a.scene}/rgb/*.png"))
K = np.loadtxt(f"{a.scene}/cam_K.txt").reshape(3, 3)
frames = []
for f in rgb_files:
    rgb = imageio.v2.imread(f)[..., :3]
    dep = cv2.imread(f.replace("/rgb/", "/depth/"), -1).astype(np.float32) / 1e3
    msk = cv2.imread(f.replace("/rgb/", "/masks/"), -1) > 0
    gt = np.loadtxt(f.replace("/rgb/", "/annotated_poses/").replace(".png", ".txt")).reshape(4, 4)
    if a.downscale != 1.0:
        h, w = int(rgb.shape[0] * a.downscale), int(rgb.shape[1] * a.downscale)
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        dep = cv2.resize(dep, (w, h), interpolation=cv2.INTER_NEAREST)
        msk = cv2.resize(msk.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    frames.append((rgb, dep, msk, gt))
if a.downscale != 1.0: K[:2] *= a.downscale
H, W = frames[0][0].shape[:2]

mesh = trimesh.load(a.mesh)
pts = np.asarray(mesh.sample(500)) if hasattr(mesh, "sample") else np.asarray(mesh.vertices)

def errors(T, G):
    """Translation, rotation modulo the cube symmetries, and ADD modulo the
    symmetries -- i.e. point error under the best-matching equivalent pose.
    (Plain ADD-S with 500 sparse surface samples bottoms out at the sample
    spacing, ~2.7 mm on a 50 mm cube, whenever the estimate lands on a
    symmetric branch -- a sampling artefact, not pose error.)"""
    t_mm = float(np.linalg.norm(T[:3, 3] - G[:3, 3]) * 1000)
    Rs = [G[:3, :3] @ S[:3, :3] for S in SYM]
    r_deg = min(float(np.degrees(np.arccos(np.clip((np.trace(R.T @ T[:3, :3]) - 1) / 2, -1, 1)))) for R in Rs)
    P = (T[:3, :3] @ pts.T).T + T[:3, 3]
    add_sym_mm = min(float(np.linalg.norm(P - ((R @ pts.T).T + G[:3, 3]), axis=1).mean() * 1000) for R in Rs)
    return t_mm, r_deg, add_sym_mm

def summarise(xs):
    xs = np.asarray(xs) * 1000
    return dict(mean=float(xs.mean()), p50=float(np.percentile(xs, 50)), p90=float(np.percentile(xs, 90)),
                p99=float(np.percentile(xs, 99)), max=float(xs.max()))

stage = {}
def timed(fn, key):
    def g(*args, **kw):
        sync(); t = time.perf_counter(); r = fn(*args, **kw); sync()
        stage.setdefault(key, []).append(time.perf_counter() - t); return r
    return g

# ---- init ------------------------------------------------------------------
E.set_seed(0)
torch.cuda.reset_peak_memory_stats()
sync(); t = time.perf_counter()
scorer = E.ScorePredictor(); refiner = E.PoseRefinePredictor(); glctx = dr.RasterizeCudaContext()
est = E.FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals,
                       symmetry_tfs=SYM if a.use_sym else None, mesh=mesh, scorer=scorer, refiner=refiner,
                       debug_dir="/tmp/fpose_debug", debug=0, glctx=glctx)
sync(); t_init = time.perf_counter() - t
res = dict(gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
           torch=torch.__version__, cuda=torch.version.cuda, amp_refiner=bool(getattr(refiner, "amp", None)),
           amp_scorer=bool(getattr(scorer, "amp", None)), scene=os.path.basename(a.scene.rstrip("/")),
           resolution=[W, H], frames=len(frames), use_symmetry=bool(a.use_sym),
           n_hypotheses=int(est.rot_grid.shape[0]), init_s=t_init, smi_after_init_mb=smi_mb())

# ---- register: cold (includes one-time kernel JIT) then warm ----------------
rgb0, dep0, m0, gt0 = frames[0]
for tag in ("cold", "warm"):
    torch.cuda.reset_peak_memory_stats()
    sync(); t = time.perf_counter()
    pose = est.register(K=K, rgb=rgb0, depth=dep0, ob_mask=m0, iteration=a.est_iter)
    sync(); res[f"register_{tag}_s"] = time.perf_counter() - t
    res[f"register_{tag}_err"] = errors(pose, gt0)
res["register_peak_torch_alloc_mb"] = torch.cuda.max_memory_allocated() / 2**20
res["register_peak_torch_reserved_mb"] = torch.cuda.max_memory_reserved() / 2**20
res["smi_after_register_mb"] = smi_mb()

# ---- track -----------------------------------------------------------------
E.erode_depth = timed(E.erode_depth, "erode_depth")
E.bilateral_filter_depth = timed(E.bilateral_filter_depth, "bilateral_filter")
refiner.predict = timed(refiner.predict, "refiner")
res["track"] = {}
for it in [int(x) for x in a.track_iters.split(",")]:
    est.register(K=K, rgb=rgb0, depth=dep0, ob_mask=m0, iteration=a.est_iter)   # reset, untimed
    stage.clear(); torch.cuda.reset_peak_memory_stats()
    lat, errs = [], []
    for i in range(1, len(frames)):
        rgb, dep, _, gt = frames[i]
        sync(); t = time.perf_counter()
        pose = est.track_one(rgb=rgb, depth=dep, K=K, iteration=it)
        sync(); lat.append(time.perf_counter() - t)
        errs.append(errors(pose, gt))
    w = a.warmup
    e = np.array(errs)
    lost = int(((e[:, 0] > 10) | (e[:, 1] > 10)).sum())
    res["track"][f"iter{it}"] = dict(
        latency_ms=summarise(lat[w:]), fps=float(1.0 / np.mean(lat[w:])), first_frames_ms=[x * 1000 for x in lat[:3]],
        stage_mean_ms={k: float(np.mean(v[w:]) * 1000) for k, v in stage.items()},
        peak_torch_alloc_mb=torch.cuda.max_memory_allocated() / 2**20, smi_mb=smi_mb(),
        trans_mm=dict(median=float(np.median(e[:, 0])), p90=float(np.percentile(e[:, 0], 90)), max=float(e[:, 0].max())),
        rot_deg_mod_sym=dict(median=float(np.median(e[:, 1])), p90=float(np.percentile(e[:, 1], 90)), max=float(e[:, 1].max())),
        add_sym_mm=dict(median=float(np.median(e[:, 2])), p90=float(np.percentile(e[:, 2], 90)), max=float(e[:, 2].max())),
        last_frame_13cm=dict(trans_mm=float(e[-1, 0]), rot_deg=float(e[-1, 1]), add_sym_mm=float(e[-1, 2])),
        frames_over_10mm_or_10deg=lost)

os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)

# ---- report ----------------------------------------------------------------
print(f"\n{res['gpu']} (sm {res['capability'][0]}.{res['capability'][1]}) torch {res['torch']} cuda {res['cuda']}")
print(f"scene {res['scene']} {W}x{H}, {len(frames)} frames, symmetry={res['use_symmetry']}, hypotheses={res['n_hypotheses']}")
print(f"init {res['init_s']:.2f} s | register cold {res['register_cold_s']:.2f} s, warm {res['register_warm_s']:.2f} s "
      f"| register err t={res['register_warm_err'][0]:.2f} mm r={res['register_warm_err'][1]:.2f} deg")
print(f"memory: torch peak {res['register_peak_torch_alloc_mb']:.0f} MB alloc / {res['register_peak_torch_reserved_mb']:.0f} MB reserved; "
      f"device {res['smi_after_register_mb']} MB of 8188")
for k, v in res["track"].items():
    L = v["latency_ms"]
    print(f"track {k}: {v['fps']:5.1f} fps | mean {L['mean']:.1f} p50 {L['p50']:.1f} p90 {L['p90']:.1f} p99 {L['p99']:.1f} max {L['max']:.1f} ms "
          f"| stages " + ", ".join(f"{s} {ms:.1f}" for s, ms in v["stage_mean_ms"].items()))
    print(f"          t median {v['trans_mm']['median']:.2f} p90 {v['trans_mm']['p90']:.2f} mm | "
          f"r median {v['rot_deg_mod_sym']['median']:.2f} p90 {v['rot_deg_mod_sym']['p90']:.2f} deg | "
          f"ADD(sym) median {v['add_sym_mm']['median']:.2f} mm | at 13 cm t={v['last_frame_13cm']['trans_mm']:.2f} mm "
          f"r={v['last_frame_13cm']['rot_deg']:.2f} deg | frames >10mm/10deg: {v['frames_over_10mm_or_10deg']}")
