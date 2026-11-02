#!/usr/bin/env python3
"""
Choose the D405 wrist-mount pose by measurement.

Unitree's bracket is a RING that clamps the wrist and must align with the wrist
joint seam. Measured from the meshes, that seam is exactly x = +0.0415 in
right_wrist_yaw_link: the wrist_yaw_link mesh ends there and the palm mesh
begins. Wrist tube radius at the seam is ~30 mm.

So the only free parameters are where the camera sits ON that ring (angle
around the wrist axis) and how far it stands off. This sweeps both and scores:

  vis%   - fraction of a probe block at the pre-grasp volume that survives
           occlusion by the hand  (the thing that actually matters)
  clear  - min distance from the camera body to any hand geom, checked across
           open / pre-grasp / closed finger poses, so the bracket cannot be
           somewhere the thumb sweeps through
  rng    - camera -> TCP distance; must stay in the D405 window (7-50 cm)
  self%  - fraction of frame filled by the hand (context; some is expected)
"""
import os; os.environ.setdefault("MUJOCO_GL","egl")
import mujoco, numpy as np, itertools
from collections import Counter
from pathlib import Path

SRC  = Path(__file__).parent.parent/"assets/_unitree_ros/robots/g1_description/g1_29dof_lock_waist_with_hand_rev_1_0.xml"
SEAM_X = 0.0415          # measured wrist/hand seam
TCP    = np.array([0.094, 0.090, -0.002])   # measured Dex3 pinch centre
HALF   = 0.0225
CAM_BODY_R = 0.022       # half-diagonal of the D405 body, for clearance

HAND_POSES = {
 "open":     {},
 "pregrasp": {"right_hand_thumb_0_joint":0.55,"right_hand_thumb_1_joint":0.15,
              "right_hand_thumb_2_joint":-0.30,"right_hand_index_0_joint":0.25,
              "right_hand_index_1_joint":0.20,"right_hand_middle_0_joint":0.25,
              "right_hand_middle_1_joint":0.20},
 "closed":   {"right_hand_thumb_0_joint":1.00,"right_hand_thumb_1_joint":0.60,
              "right_hand_thumb_2_joint":-1.20,"right_hand_index_0_joint":1.20,
              "right_hand_index_1_joint":1.30,"right_hand_middle_0_joint":1.20,
              "right_hand_middle_1_joint":1.30},
}

def look_at_quat(pos, target, up=np.array([0.,0.,1.])):
    f=target-pos; f/=np.linalg.norm(f); z=-f
    x=np.cross(up,z)
    if np.linalg.norm(x)<1e-6: x=np.cross(np.array([1.,0,0]),z)
    x/=np.linalg.norm(x); y=np.cross(z,x); R=np.column_stack([x,y,z]); t=np.trace(R)
    if t>0:
        s=np.sqrt(t+1)*2; q=np.array([0.25*s,(R[2,1]-R[1,2])/s,(R[0,2]-R[2,0])/s,(R[1,0]-R[0,1])/s])
    else:
        i=int(np.argmax(np.diag(R)))
        if i==0:  s=np.sqrt(1+R[0,0]-R[1,1]-R[2,2])*2; q=np.array([(R[2,1]-R[1,2])/s,0.25*s,(R[0,1]+R[1,0])/s,(R[0,2]+R[2,0])/s])
        elif i==1:s=np.sqrt(1+R[1,1]-R[0,0]-R[2,2])*2; q=np.array([(R[0,2]-R[2,0])/s,(R[0,1]+R[1,0])/s,0.25*s,(R[1,2]+R[2,1])/s])
        else:     s=np.sqrt(1+R[2,2]-R[0,0]-R[1,1])*2; q=np.array([(R[1,0]-R[0,1])/s,(R[0,2]+R[2,0])/s,(R[1,2]+R[2,1])/s,0.25*s])
    return q/np.linalg.norm(q)

os.chdir(SRC.parent); base = SRC.read_text()
ANCHOR = '<body name="right_hand_thumb_0_link"'

def make(pos, tgt, isolated=False):
    q = look_at_quat(pos, tgt)
    inj = (f'<camera name="probe" mode="fixed" pos="{pos[0]} {pos[1]} {pos[2]}" '
           f'quat="{q[0]} {q[1]} {q[2]} {q[3]}" fovy="58" resolution="640 480"/>'
           f'<body name="probe_block" pos="{TCP[0]} {TCP[1]} {TCP[2]}">'
           f'<geom name="probe_block_geom" type="box" size="{HALF} {HALF} {HALF}" '
           f'contype="0" conaffinity="0" rgba="1 0 0 1"/></body>')
    return f'<mujoco><worldbody>{inj}</worldbody></mujoco>' if isolated \
           else base.replace(ANCHOR, inj+ANCHOR, 1)

def measure(xml, pose, want_clear=False, cam_pos=None):
    m = mujoco.MjModel.from_xml_string(xml, {}); d = mujoco.MjData(m)
    mujoco.mj_resetData(m,d)
    for k,v in pose.items():
        j = mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,k)
        if j>=0: d.qpos[m.jnt_qposadr[j]] = v
    mujoco.mj_forward(m,d)
    out = {}
    if want_clear:
        W = mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"right_wrist_yaw_link")
        Rw, pw = d.xmat[W].reshape(3,3), d.xpos[W]
        best = 1e9
        for g in range(m.ngeom):
            bn = mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,m.geom_bodyid[g]) or ""
            if not bn.startswith("right_hand_"): continue
            if m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH: continue
            mid=m.geom_dataid[g]; a,n=m.mesh_vertadr[mid],m.mesh_vertnum[mid]
            V=m.mesh_vert[a:a+n]; Rg=d.geom_xmat[g].reshape(3,3); pg=d.geom_xpos[g]
            Vl=(Rw.T@(((Rg@V.T).T+pg)-pw).T).T
            best = min(best, float(np.linalg.norm(Vl-cam_pos,axis=1).min()))
        out["clear"] = best
        return out
    cid = mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_CAMERA,"probe")
    with mujoco.Renderer(m,height=480,width=640) as r:
        r.enable_segmentation_rendering(); r.update_scene(d,camera=cid); seg=r.render()[:,:,0]
    pb = mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,"probe_block_geom")
    names={g:(mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,m.geom_bodyid[g]) or "") for g in range(m.ngeom)}
    out["blk"]  = int((seg==pb).sum())
    out["self"] = 100.0*sum(c for g,c in Counter(seg.ravel()).items()
                            if 0<=g<m.ngeom and names[g].startswith("right_"))/seg.size
    return out

print(f"ring at the wrist seam x={SEAM_X:.4f} ; angle 0=+Y(thumb) 90=+Z(index) 270=-Z(middle)\n")
print(f"{'ang':>5} {'r mm':>5} {'rng cm':>7} {'vis%':>6} {'self%':>6} {'clear mm':>9}  ")
rows=[]
for ang, r in itertools.product([30,60,90,120,300,330], [0.045,0.055,0.065,0.075]):
    th = np.deg2rad(ang)
    pos = np.array([SEAM_X, r*np.cos(th), r*np.sin(th)])
    if np.linalg.norm(pos-TCP) < 0.07: continue
    clear = min(measure(make(pos,TCP), p, True, pos)["clear"] for p in HAND_POSES.values())
    occ  = measure(make(pos,TCP), HAND_POSES["pregrasp"])
    free = measure(make(pos,TCP,True), {})
    if free["blk"] < 200: continue
    vis = 100.0*occ["blk"]/free["blk"]; rng = np.linalg.norm(TCP-pos)
    rows.append((ang,r,rng,vis,occ["self"],clear,pos))
    flag = "" if clear>CAM_BODY_R else "   <-- bracket fouls the hand"
    print(f"{ang:5d} {r*1000:5.0f} {rng*100:7.1f} {vis:6.1f} {occ['self']:6.1f} {clear*1000:9.1f}{flag}")

# With the TCP at the true pinch centre the object sits close to the palm, so
# partial occlusion is unavoidable -- that is what the EKF coast exists for.
# What is NOT negotiable is depth: the D405 floor is 7 cm, so demand >= 10 cm
# at the pinch point, leaving 3 cm of margin for a deeper grasp or a different
# object.
ok = [x for x in rows if x[5] > CAM_BODY_R and x[3] > 70 and x[2] > 0.10]
assert ok, "no mount satisfies clearance + visibility + depth margin"
best = max(ok, key=lambda x: x[3] - 0.5*x[4] + 300*(x[2]-0.10) + 100*x[5])
print(f"\nBEST: angle {best[0]} deg, radius {best[1]*1000:.0f} mm  ->  pos {np.round(best[6],4)}")
print(f"      range {best[2]*100:.1f} cm | block visible {best[3]:.0f}% | frame self {best[4]:.0f}% | clearance {best[5]*1000:.0f} mm")
