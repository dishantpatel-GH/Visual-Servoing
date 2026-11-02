#!/usr/bin/env python3
"""
Find a Dex3 preshape that can actually pick a small object off a flat table.

The default wrap grasp cannot: with the fingers curled, the index and middle
PROXIMAL links swing ~20 mm below the pinch point, so driving the TCP onto a
45 mm cube resting on a table buries the knuckles in the surface. A 45 mm cube
simply does not offer enough height for a wrap.

A fingertip pinch does work -- fingers close to extended, only the distal joints
flexed, thumb opposing. This searches the finger joint space for exactly that:

  gap        thumb tip to finger tips, must bracket the object
  overhang   how far any hand geometry protrudes PAST the pinch centre along
             the approach axis (+X). This is what hits the table first, so it
             is the quantity to minimise.
"""
import numpy as np, mujoco, itertools
from pathlib import Path

SRC = Path(__file__).parent.parent/"assets/_unitree_ros/robots/g1_description/g1_29dof_lock_waist_with_hand_rev_1_0.xml"
m = mujoco.MjModel.from_xml_path(str(SRC)); d = mujoco.MjData(m)
jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
W   = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
OBJ = 0.045                      # object size the pinch must accept

def hand_pts():
    Rw, pw = d.xmat[W].reshape(3,3), d.xpos[W]
    out = {}
    for g in range(m.ngeom):
        bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
        if not bn.startswith("right_hand_") or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]; a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        V = m.mesh_vert[a:a+n]; Rg = d.geom_xmat[g].reshape(3,3); pg = d.geom_xpos[g]
        Vl = (Rw.T @ (((Rg @ V.T).T + pg) - pw).T).T
        out.setdefault(bn, []).append(Vl)
    return {k: np.vstack(v) for k, v in out.items()}

def evaluate(cfg):
    mujoco.mj_resetData(m, d)
    for k, v in cfg.items(): d.qpos[m.jnt_qposadr[jid(k)]] = v
    mujoco.mj_forward(m, d)
    P = hand_pts()
    tip_t = P["right_hand_thumb_2_link"][np.argmax(P["right_hand_thumb_2_link"][:,1])]
    ti = P["right_hand_index_1_link"];  tip_i = ti[np.argmax(ti[:,0])]
    tm = P["right_hand_middle_1_link"]; tip_m = tm[np.argmax(tm[:,0])]
    tip_f  = (tip_i + tip_m)/2
    gap    = float(np.linalg.norm(tip_t - tip_f))
    centre = (tip_t + tip_f)/2
    overhang = max(float(v[:,0].max()) for v in P.values()) - float(centre[0])
    return gap, centre, overhang

HI = dict(thumb_0=1.0472, thumb_1=0.724312, index_0=1.5708, index_1=1.74533,
          middle_0=1.5708, middle_1=1.74533)
def cfg(t0, t1, t2, f0, f1):
    return {"right_hand_thumb_0_joint": t0, "right_hand_thumb_1_joint": t1,
            "right_hand_thumb_2_joint": t2,
            "right_hand_index_0_joint": f0, "right_hand_index_1_joint": f1,
            "right_hand_middle_0_joint": f0,"right_hand_middle_1_joint": f1}

rows = []
for t0 in np.linspace(0.4, 1.04, 5):
  for t1 in np.linspace(0.0, 0.72, 5):
    for t2 in np.linspace(-1.6, -0.2, 6):
      for f0 in np.linspace(0.0, 1.5708, 9):
        for f1 in np.linspace(0.0, 1.74533, 9):
            gap, centre, over = evaluate(cfg(t0,t1,t2,f0,f1))
            rows.append((over, gap, centre, (t0,t1,t2,f0,f1)))

# preshape: opens wide enough to clear the object with margin
g = np.array([r[1] for r in rows])
print(f"achievable tip gap over the sampled space: {g.min()*1000:.0f} .. {g.max()*1000:.0f} mm"
      f"  (object is {OBJ*1000:.0f} mm)")
o = np.array([r[0] for r in rows])
print(f"overhang past pinch centre: {o.min()*1000:+.0f} .. {o.max()*1000:+.0f} mm")
feas = [r for r in rows if abs(r[1]-OBJ) < 0.006]
if feas:
    b = min(feas, key=lambda r: r[0])
    print(f"best config that grips {OBJ*1000:.0f} mm: overhang {b[0]*1000:+.1f} mm, gap {b[1]*1000:.1f} mm")
pre = [r for r in rows if OBJ+0.020 <= r[1] <= OBJ+0.045]
# closed: bites on the object
clo = [r for r in rows if OBJ-0.010 <= r[1] <= OBJ+0.004]
assert pre and clo
bp = min(pre, key=lambda r: r[0]); bc = min(clo, key=lambda r: r[0])
for name, r in (("PRE-GRASP", bp), ("CLOSED", bc)):
    t0,t1,t2,f0,f1 = r[3]
    print(f"{name}: tip gap {r[1]*1000:.1f} mm, overhang past pinch {r[0]*1000:+.1f} mm, "
          f"pinch centre {np.round(r[2],4)}")
    print(f"   thumb_0={t0:.4f} thumb_1={t1:.4f} thumb_2={t2:.4f} "
          f"index/middle_0={f0:.4f} index/middle_1={f1:.4f}")
print(f"\nTCP (pinch centre at the CLOSED config): {np.round(bc[2],4)}")
print(f"overhang past the TCP is what hits the table: {bc[0]*1000:+.1f} mm "
      f"(was +29 mm with the wrap preshape)")
