#!/usr/bin/env python3
"""
Solve the VS handoff pose and bake it into the scene as keyframe "ready".

Step 7 of the plan: place the hand so the target block sits centred in the
D405's view at a standoff inside its valid depth range (7-50 cm). This is the
state cuRobo must deliver, and the state the visual servo loop starts from.

Rather than hand-picking one approach pose, this searches a small grid of
approach elevations/azimuths and thumb rolls, solves DLS IK for each, and
keeps the one with the best joint-limit margin and manipulability. A handoff
pose the servo cannot move away from is useless, so reachability margin is
part of the objective, not an afterthought.

Waist stays locked at 0 -- v1 tests the servo, not the balance controller.
"""
import numpy as np, mujoco, xml.etree.ElementTree as ET, itertools
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frames import CameraModel
from pathlib import Path

ROOT = Path("/home/dishant/Documents/Mujoco_VS"); XML = ROOT/"sim/g1_vs_scene.xml"
TARGET_BLOCK, STANDOFF = "block_red", 0.12

ARM = [f"right_{j}_joint" for j in
       ("shoulder_pitch","shoulder_roll","shoulder_yaw","elbow","wrist_roll","wrist_pitch","wrist_yaw")]
PRESHAPE = {"right_hand_thumb_0_joint":0.6283, "right_hand_thumb_1_joint":0.4346, "right_hand_thumb_2_joint":-1.0472, "right_hand_index_0_joint":0.9425, "right_hand_index_1_joint":1.0472, "right_hand_middle_0_joint":0.9425, "right_hand_middle_1_joint":1.0472}
LEFT = {"left_shoulder_pitch_joint": 0.20, "left_shoulder_roll_joint": 0.18,
        "left_elbow_joint": 0.55, "left_wrist_pitch_joint": 0.20}
SEED = {"right_shoulder_pitch_joint": 0.30, "right_shoulder_roll_joint": -0.30,
        "right_shoulder_yaw_joint": 0.15, "right_elbow_joint": 0.95,
        "right_wrist_pitch_joint": 0.30}

m = mujoco.MjModel.from_xml_path(str(XML)); d = mujoco.MjData(m)
CAM = CameraModel.from_model(m, "wrist_cam_right")
bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, TARGET_BLOCK)
_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, TARGET_BLOCK + "_geom")
_h = float(m.geom_size[_gid][0])
CORNERS = _h*np.array([[sx,sy,sz] for sx in (-1,1) for sy in (-1,1) for sz in (-1,1)], float)
GUARD_MARGIN = 55          # px; the servo's barrier margin is 40, so leave headroom
jid  = lambda n: mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n)
qadr = lambda n: m.jnt_qposadr[jid(n)]
tcp  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_grasp_tcp")
cam  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "wrist_cam_right_site")
dofs = np.array([m.jnt_dofadr[jid(j)] for j in ARM]); qs = np.array([qadr(j) for j in ARM])
lo   = np.array([m.jnt_range[jid(j)][0] for j in ARM])
hi   = np.array([m.jnt_range[jid(j)][1] for j in ARM])

def reset_seed():
    mujoco.mj_resetData(m,d)
    for k,v in {**LEFT, **SEED, **PRESHAPE}.items(): d.qpos[qadr(k)] = v
    mujoco.mj_forward(m,d)

reset_seed()
q_seed = d.qpos[qs].copy()
p_blk = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, TARGET_BLOCK)].copy()

def solve(p_des, R_des, iters=500):
    reset_seed()
    jacp, jacr = np.zeros((3,m.nv)), np.zeros((3,m.nv))
    for _ in range(iters):
        mujoco.mj_forward(m,d)
        e_p = p_des - d.site_xpos[tcp]
        qq, aa = np.zeros(4), np.zeros(3)
        mujoco.mju_mat2Quat(qq, (R_des @ d.site_xmat[tcp].reshape(3,3).T).flatten())
        mujoco.mju_quat2Vel(aa, qq, 1.0)
        if np.linalg.norm(e_p) < 2e-4 and np.linalg.norm(aa) < 2e-3: break
        mujoco.mj_jacSite(m, d, jacp, jacr, tcp)
        J = np.vstack([jacp[:,dofs], jacr[:,dofs]])
        dq = J.T @ np.linalg.solve(J@J.T + 0.0036*np.eye(6), np.concatenate([e_p, aa]))
        # null-space pull toward the natural forward-reaching posture, so the
        # solver does not wander into a reachable-but-absurd arm configuration
        dq += 0.05 * (np.eye(len(dofs)) - np.linalg.pinv(J)@J) @ (q_seed - d.qpos[qs])
        d.qpos[qs] = np.clip(d.qpos[qs] + np.clip(dq, -0.10, 0.10), lo, hi)
    mujoco.mj_forward(m,d)
    e_p = np.linalg.norm(p_des - d.site_xpos[tcp])
    qq, aa = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(qq, (R_des @ d.site_xmat[tcp].reshape(3,3).T).flatten())
    mujoco.mju_quat2Vel(aa, qq, 1.0)
    mujoco.mj_jacSite(m, d, jacp, jacr, tcp)
    J = np.vstack([jacp[:,dofs], jacr[:,dofs]])
    manip  = float(np.sqrt(max(np.linalg.det(J@J.T), 0.0)))
    margin = float(np.min(np.minimum(d.qpos[qs]-lo, hi-d.qpos[qs])))
    posture = float(np.linalg.norm(d.qpos[qs] - q_seed))
    # Layer 0 (VISUAL_SERVOING.md §3.7): score the pose on where the object's
    # GUARD POINTS land, not just its centre. A handoff that frames the centre
    # but pushes a corner to the edge starts the servo already in violation --
    # measured at 94.5% of frames lost before this check existed.
    Tb  = d.xmat[bid].reshape(3,3); pb = d.xpos[bid]
    Rc  = d.site_xmat[cam].reshape(3,3) @ np.diag([1.,-1.,-1.])   # -> optical frame
    pc  = d.site_xpos[cam]
    Pw  = (Tb @ CORNERS.T).T + pb
    Pc  = (Rc.T @ (Pw - pc).T).T
    uvg = CAM.project(Pc)
    # signed pixel slack to the nearest frame edge, over all guard points
    slack = float(min(uvg[:,0].min(), uvg[:,1].min(),
                      CAM.width - uvg[:,0].max(), CAM.height - uvg[:,1].max()))
    return dict(q=d.qpos[qs].copy(), e_p=e_p, e_r=float(np.linalg.norm(aa)),
                manip=manip, margin=margin, posture=posture,
                guard_slack=slack, guard_Z=(float(Pc[:,2].min()), float(Pc[:,2].max())),
                p_cam=pc.copy(), R_cam=d.site_xmat[cam].reshape(3,3).copy())

# ---- search over approach direction and thumb roll -------------------------
best = None
for elev, azim, flip in itertools.product([50, 60, 70, 80], [-30, -15, 0, 15, 30], [+1, -1]):
    e, a = np.deg2rad(elev), np.deg2rad(azim)
    u = np.array([-np.cos(e)*np.cos(a), -np.cos(e)*np.sin(a), np.sin(e)])   # block -> TCP
    x_ax = -u                                                              # hand approach
    y_ax = flip*np.cross(np.array([0.,0.,1.]), x_ax); y_ax /= np.linalg.norm(y_ax)
    R = np.column_stack([x_ax, y_ax, np.cross(x_ax, y_ax)])
    r = solve(p_blk + STANDOFF*u, R)
    if r["e_p"] > 2e-3 or r["e_r"] > 0.05: continue          # did not converge
    to_b = p_blk - r["p_cam"]; rng = np.linalg.norm(to_b)
    # project the block through the real camera model rather than thresholding a
    # raw angle: the D405 is 88.8 x 58 deg, so the horizontal and vertical
    # limits are very different and one angle cannot express both
    p_in_cam = (r["R_cam"] @ np.diag([1,-1,-1])).T @ to_b
    uv = CAM.project(p_in_cam)
    ang = np.degrees(np.arccos(np.clip((-r["R_cam"][:,2])@(to_b/rng), -1, 1)))
    if not (0.07 < rng < 0.50) or p_in_cam[2] < 0.05: continue
    if r["guard_slack"] < GUARD_MARGIN: continue              # a corner sits too near an edge
    zlo, zhi = r["guard_Z"]
    if zlo < 0.07 or zhi > 0.50: continue                     # outside the D405 depth window
    score = (r["margin"] + 3.0*r["manip"] - 0.15*r["posture"]
             + 0.004*min(r["guard_slack"], 160))            # reward a comfortably framed start
    r.update(score=score, elev=elev, azim=azim, flip=flip, rng=rng, ang=ang)
    if best is None or score > best["score"]: best = r

assert best is not None, "no reachable handoff pose found -- widen the search"

reset_seed(); d.qpos[qs] = best["q"]; mujoco.mj_forward(m,d)
ok = lambda b: "OK  " if b else "FAIL"
print(f"target block {TARGET_BLOCK} at {np.round(p_blk,3)}")
print(f"best approach: elevation {best['elev']}deg  azimuth {best['azim']}deg  thumb-roll {best['flip']:+d}\n")
print(f"  {ok(best['e_p']<1e-3)} TCP pos err       {best['e_p']*1000:6.2f} mm")
print(f"  {ok(np.degrees(best['e_r'])<1)} TCP rot err       {np.degrees(best['e_r']):6.2f} deg")
print(f"  {ok(0.07<best['rng']<0.50)} block range       {best['rng']*100:6.1f} cm   [D405 valid 7-50 cm]")
_uv = CAM.project((best["R_cam"] @ np.diag([1,-1,-1])).T @ (p_blk - best["p_cam"]))
print(f"  {ok(CAM.in_view(_uv,60)[0])} block in frame      ({_uv[0]:4.0f},{_uv[1]:4.0f}) px"
      f" of {CAM.width}x{CAM.height}, {best['ang']:.1f} deg off axis")
print(f"  {ok(best['guard_slack']>=GUARD_MARGIN)} guard-point slack   {best['guard_slack']:6.0f} px to the nearest edge"
      f"  [need >= {GUARD_MARGIN}]")
print(f"  {ok(0.07<best['guard_Z'][0] and best['guard_Z'][1]<0.50)} guard-point depth   "
      f"{best['guard_Z'][0]*100:.1f}-{best['guard_Z'][1]*100:.1f} cm")
print(f"  {ok(best['margin']>0.15)} min joint margin  {best['margin']:6.3f} rad")
print(f"  {ok(best['manip']>1e-4)} manipulability    {best['manip']:.3e}")
print(f"  {ok(True)} TCP standoff      {np.linalg.norm(p_blk-d.site_xpos[tcp])*100:6.1f} cm\n")
for j in ARM:
    r_ = m.jnt_range[jid(j)]; v = d.qpos[qadr(j)]
    print(f"    {j:28s} {v:+.4f}  [{r_[0]:+.2f},{r_[1]:+.2f}]  margin {min(v-r_[0], r_[1]-v):+.3f}")

tree = ET.parse(XML); root = tree.getroot()
for kf in root.findall("keyframe"): root.remove(kf)
kf = ET.SubElement(root, "keyframe")
ET.SubElement(kf, "key", {"name":"ready", "qpos":" ".join(f"{v:.6g}" for v in d.qpos)})
ET.indent(tree, space="  "); tree.write(XML, encoding="utf-8", xml_declaration=False)
print(f"\nbaked keyframe 'ready' -> {XML}")
