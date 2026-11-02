#!/usr/bin/env python3
"""
Interactive viewer for the VS scene.

Uses launch_passive, not launch(). The managed viewer blocks inside a C event
loop on the main thread, so Python never gets a chance to run its SIGINT
handler and Ctrl-C does nothing -- you have to pkill it. Passive mode drives
the loop from Python, so Ctrl-C and closing the window both exit cleanly.

  python scripts/view.py            # physics running, PD holding the ready pose
  python scripts/view.py --static   # no physics, just look at the pose
"""
import sys, time, signal, argparse
from pathlib import Path
import numpy as np, mujoco, mujoco.viewer

sys.path.insert(0, str(Path(__file__).parent))
from joint_pd import JointPD

ap = argparse.ArgumentParser()
ap.add_argument("--static", action="store_true", help="freeze physics")
ap.add_argument("--xml", default=str(Path(__file__).parent.parent/"sim/g1_vs_scene.xml"))
a = ap.parse_args()

m = mujoco.MjModel.from_xml_path(a.xml)
d = mujoco.MjData(m)
if m.nkey: mujoco.mj_resetDataKeyframe(m, d, 0)
mujoco.mj_forward(m, d)

pd = JointPD(m)
q_des = pd.q(d)

stop = False
def _sigint(*_):
    global stop; stop = True
    print("\ninterrupted, closing viewer...")
signal.signal(signal.SIGINT, _sigint)
signal.signal(signal.SIGTERM, _sigint)

print(f"cameras: {[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]}")
print("Tab = panel, '[' / ']' = cycle cameras, Ctrl-C here or close the window to exit")

try:
    with mujoco.viewer.launch_passive(m, d, show_left_ui=True, show_right_ui=False) as v:
        # show the TCP / camera-frame sites
        v.opt.sitegroup[3] = 1
        t = time.time()
        while v.is_running() and not stop:
            if not a.static:
                for _ in range(int(0.02/m.opt.timestep)):     # ~50 Hz sync
                    pd.step(d, q_des, tau_ff=d.qfrc_bias[pd.vadr])
                    mujoco.mj_step(m, d)
            v.sync()
            dt = m.opt.timestep*int(0.02/m.opt.timestep) - (time.time()-t)
            if dt > 0: time.sleep(dt)
            t = time.time()
except KeyboardInterrupt:
    pass
print("viewer closed")
