#!/usr/bin/env python3
"""
Sustained-load check for FoundationPose tracking on a laptop GPU.

The benchmark measures ~10 s of work; laptops throttle on a minutes scale, and a
GPU that idles between paced 30 Hz frames can drop into a lower power state and
wake up slower. So this runs two phases on the synthetic cube sequence, ping-
ponging through the frames so camera motion stays continuous:
  free   - track as fast as possible for --free_s seconds
  paced  - one frame every 1/--pace_hz seconds for --paced_s seconds (real use)
and logs, per window: latency mean/p99/max, GPU temperature, power, utilisation
and active clock-event (throttle) reasons, plus pose error to catch drift.
"""
import argparse, glob, json, os, subprocess, sys, time
from itertools import permutations, product
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--fp_dir", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--mesh", required=True)
ap.add_argument("--iter", type=int, default=2); ap.add_argument("--free_s", type=float, default=60)
ap.add_argument("--paced_s", type=float, default=45); ap.add_argument("--pace_hz", type=float, default=30)
ap.add_argument("--window_s", type=float, default=10); ap.add_argument("--out", required=True)
a = ap.parse_args()
sys.path.insert(0, a.fp_dir); os.chdir(a.fp_dir)
import logging, cv2, imageio, torch, trimesh
import nvdiffrast.torch as dr
import estimater as E
logging.getLogger().setLevel(logging.WARNING)

def sync(): torch.cuda.synchronize()
def smi():
    for fields in ("temperature.gpu,power.draw,utilization.gpu,clocks_event_reasons.active",
                   "temperature.gpu,power.draw,utilization.gpu,clocks_throttle_reasons.active"):
        try:
            v = subprocess.check_output(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]).decode().strip().split(", ")
            return dict(temp_c=float(v[0]), power_w=float(v[1]), util_pct=float(v[2]), throttle=v[3])
        except Exception:
            continue
    return {}
SYM = []
for perm in permutations(range(3)):
    for sign in product((1.0, -1.0), repeat=3):
        M = np.zeros((3, 3))
        for i, j in enumerate(perm): M[i, j] = sign[i]
        if abs(np.linalg.det(M) - 1) < 1e-9:
            T = np.eye(4); T[:3, :3] = M; SYM.append(T)
SYM = np.array(SYM)
def errors(T, G):
    return (float(np.linalg.norm(T[:3, 3] - G[:3, 3]) * 1000),
            min(float(np.degrees(np.arccos(np.clip((np.trace((G[:3, :3] @ S[:3, :3]).T @ T[:3, :3]) - 1) / 2, -1, 1)))) for S in SYM))

files = sorted(glob.glob(f"{a.scene}/rgb/*.png")); K = np.loadtxt(f"{a.scene}/cam_K.txt").reshape(3, 3)
frames = [(imageio.v2.imread(f)[..., :3], cv2.imread(f.replace("/rgb/", "/depth/"), -1).astype(np.float32) / 1e3,
           cv2.imread(f.replace("/rgb/", "/masks/"), -1) > 0,
           np.loadtxt(f.replace("/rgb/", "/annotated_poses/").replace(".png", ".txt")).reshape(4, 4)) for f in files]
mesh = trimesh.load(a.mesh)
est = E.FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, symmetry_tfs=SYM, mesh=mesh,
                       scorer=E.ScorePredictor(), refiner=E.PoseRefinePredictor(), glctx=dr.RasterizeCudaContext(),
                       debug_dir="/tmp/fpose_debug", debug=0)
rgb0, dep0, m0, _ = frames[0]
est.register(K=K, rgb=rgb0, depth=dep0, ob_mask=m0, iteration=5)
N = len(frames); order = list(range(1, N)) + list(range(N - 2, 0, -1))   # ping-pong keeps motion continuous
for i in order[:30]: est.track_one(rgb=frames[i][0], depth=frames[i][1], K=K, iteration=a.iter)  # warm-up

res = dict(iter=a.iter, idle=smi(), phases={})
k = 0
for phase, dur, pace in (("free", a.free_s, None), ("paced", a.paced_s, a.pace_hz)):
    wins, lat, errs = [], [], []; t_start = w0 = time.perf_counter(); n_all = 0; lat_all = []
    while time.perf_counter() - t_start < dur:
        i = order[k % len(order)]; k += 1
        t0 = time.perf_counter()
        sync(); ts = time.perf_counter()
        pose = est.track_one(rgb=frames[i][0], depth=frames[i][1], K=K, iteration=a.iter)
        sync(); l = time.perf_counter() - ts
        lat.append(l); lat_all.append(l); errs.append(errors(pose, frames[i][3])); n_all += 1
        if pace:
            rem = t0 + 1.0 / pace - time.perf_counter()
            if rem > 0: time.sleep(rem)
        if time.perf_counter() - w0 >= a.window_s:
            L = np.array(lat) * 1000; e = np.array(errs)
            wins.append(dict(t_s=round(time.perf_counter() - t_start, 1), frames=len(lat), mean_ms=float(L.mean()),
                             p99_ms=float(np.percentile(L, 99)), max_ms=float(L.max()),
                             t_err_mm_p90=float(np.percentile(e[:, 0], 90)), r_err_deg_p90=float(np.percentile(e[:, 1], 90)), **smi()))
            lat, errs, w0 = [], [], time.perf_counter()
    La = np.array(lat_all) * 1000
    res["phases"][phase] = dict(frames=n_all, achieved_hz=n_all / dur, mean_ms=float(La.mean()), p99_ms=float(np.percentile(La, 99)),
                                max_ms=float(La.max()), windows=wins)
json.dump(res, open(a.out, "w"), indent=1)
print(f"idle GPU: {res['idle']}")
for ph, r in res["phases"].items():
    print(f"\n[{ph}] {r['frames']} frames, {r['achieved_hz']:.1f} Hz achieved | latency mean {r['mean_ms']:.1f} p99 {r['p99_ms']:.1f} max {r['max_ms']:.1f} ms")
    print(f"  {'t s':>5} {'mean':>6} {'p99':>6} {'max':>6} {'t90 mm':>7} {'r90 deg':>8} {'temp C':>7} {'power W':>8} {'util%':>6}  throttle")
    for w in r["windows"]:
        print(f"  {w['t_s']:5.1f} {w['mean_ms']:6.1f} {w['p99_ms']:6.1f} {w['max_ms']:6.1f} {w['t_err_mm_p90']:7.2f} {w['r_err_deg_p90']:8.2f} "
              f"{w.get('temp_c', -1):7.0f} {w.get('power_w', -1):8.1f} {w.get('util_pct', -1):6.0f}  {w.get('throttle', '?')}")
