import numpy as np, mujoco
P="/home/dishant/Documents/Mujoco_VS/assets/_unitree_ros/robots/g1_description/g1_29dof_lock_waist_with_hand_rev_1_0.xml"
m=mujoco.MjModel.from_xml_path(P); d=mujoco.MjData(m)
mujoco.mj_forward(m,d)
print(f"nq={m.nq} nv={m.nv} nu={m.nu} nbody={m.nbody}")
names=["pelvis","torso_link","head_link" if "head_link" in [mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,i) for i in range(m.nbody)] else "torso_link",
       "right_shoulder_pitch_link","right_elbow_link","right_wrist_roll_link","right_wrist_pitch_link","right_wrist_yaw_link",
       "right_hand_thumb_2_link","right_hand_index_1_link","right_hand_middle_1_link"]
print("\n--- world positions at qpos0 ---")
for n in names:
    i=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,n)
    if i<0: print(f"  {n:32s} MISSING"); continue
    print(f"  {n:32s} {d.xpos[i]}")

W=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"right_wrist_yaw_link")
Rw=d.xmat[W].reshape(3,3); pw=d.xpos[W]
def local(n):
    i=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,n)
    return Rw.T@(d.xpos[i]-pw)
print("\n--- IN right_wrist_yaw_link LOCAL FRAME (m) ---")
for n in ["right_hand_thumb_0_link","right_hand_thumb_1_link","right_hand_thumb_2_link",
          "right_hand_index_0_link","right_hand_index_1_link",
          "right_hand_middle_0_link","right_hand_middle_1_link"]:
    print(f"  {n:32s} {np.round(local(n),4)}")

# fingertip estimates: tip is ~0.035 beyond the distal link origin along its own +x/+y
print("\n--- all body names containing 'head' or 'torso' ---")
for i in range(m.nbody):
    n=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,i)
    if n and ("head" in n or "torso" in n): print("   ",n, d.xpos[i])
print("\n--- existing cameras ---", m.ncam)
print("--- keyframes ---", m.nkey)
