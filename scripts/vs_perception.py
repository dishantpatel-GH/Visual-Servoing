#!/usr/bin/env python3
"""
Stand-in for FoundationPose, so the controller can be debugged before the
perception stack exists.

Reproduces the properties that actually break servo loops, measured or taken
from the FoundationPose literature:
  * 30 Hz update, asynchronous to the control loop
  * 50-100 ms end-to-end latency (inference + USB transport)
  * per-frame pose noise
  * dropouts, and loss when the hand occludes the target
  * discrete symmetry flips -- a cube has 24 equivalent orientations, and an
    estimator will happily return a different branch frame to frame

Swapping in the real estimator later means replacing this class only.
"""
import numpy as np, mujoco
from collections import deque
from frames import make_T

# The rotation group of a cube is exactly the 3x3 signed permutation matrices
# with determinant +1 -- 24 of them (identity, 9 face, 8 vertex, 6 edge).
def cube_symmetries():
    from itertools import permutations, product
    out = []
    for perm in permutations(range(3)):
        for sign in product((1.0, -1.0), repeat=3):
            M = np.zeros((3,3))
            for i, j in enumerate(perm): M[i, j] = sign[i]
            if abs(np.linalg.det(M) - 1.0) < 1e-9: out.append(M)
    return out
CUBE_SYM = cube_symmetries()


class FakePoseEstimator:
    def __init__(self, frames, cam, cam_name, body_name, geom_name, dt_ctrl,
                 rate_hz=30.0, latency_s=0.070,
                 sigma_t=0.0025, sigma_r_deg=1.5,
                 dropout_p=0.02, symmetry=True, occlusion_check=True, seed=0):
        self.F, self.cam = frames, cam
        self.cam_name, self.body, self.geom = cam_name, body_name, geom_name
        self.period = max(1, int(round(1.0/(rate_hz*dt_ctrl))))
        self.delay  = max(1, int(round(latency_s/dt_ctrl)))
        self.sig_t, self.sig_r = sigma_t, np.deg2rad(sigma_r_deg)
        self.p_drop, self.symmetry, self.occ = dropout_p, symmetry, occlusion_check
        self.rng = np.random.default_rng(seed)
        self.pipe = deque(); self.k = 0
        self.latest = None            # (T_cam_obj, age_steps) or None
        self.n_meas = self.n_drop = self.n_occ = 0

    def _occluded(self, renderer, model, data):
        """Is the target's centre hidden by the robot's own hand?"""
        if renderer is None: return False
        T = self.F.T_cam_obj(self.cam_name, self.body)
        if T[2,3] < 0.03: return True
        uv = self.cam.project(T[:3,3])
        if not self.cam.in_view(uv, 2)[0]: return True
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, self.cam_name)
        renderer.enable_segmentation_rendering(); renderer.update_scene(data, camera=cid)
        seg = renderer.render()[:,:,0]
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, self.geom)
        return seg[int(uv[1]), int(uv[0])] != gid

    def step(self, model, data, renderer=None):
        """Call once per control step. Returns a measurement when one is ready."""
        self.k += 1
        if self.k % self.period == 0:
            T = self.F.T_cam_obj(self.cam_name, self.body).copy()
            bad = self.rng.random() < self.p_drop
            if not bad and self.occ and self._occluded(renderer, model, data):
                bad = True; self.n_occ += 1
            if bad:
                self.n_drop += 1
                self.pipe.append((self.k, None))
            else:
                T[:3,3] += self.rng.normal(0, self.sig_t, 3)
                w = self.rng.normal(0, self.sig_r, 3)
                q = np.zeros(4); dR = np.zeros(9)
                mujoco.mju_axisAngle2Quat(q, w/(np.linalg.norm(w)+1e-12), np.linalg.norm(w))
                mujoco.mju_quat2Mat(dR, q)
                T[:3,:3] = dR.reshape(3,3) @ T[:3,:3]
                if self.symmetry:
                    T[:3,:3] = T[:3,:3] @ CUBE_SYM[self.rng.integers(len(CUBE_SYM))]
                self.pipe.append((self.k, T))
                self.n_meas += 1
        if self.pipe and self.k - self.pipe[0][0] >= self.delay:
            _, T = self.pipe.popleft()
            self.latest = T
            return T
        return None


def canonicalise(T, T_ref, syms=CUBE_SYM):
    """Pick the symmetry branch closest to T_ref. Without this the servo chases
    a goal that jumps discontinuously between equivalent cube orientations."""
    best, best_tr = None, -np.inf
    for S in syms:
        R = T[:3,:3] @ S
        tr = np.trace(R @ T_ref[:3,:3].T)
        if tr > best_tr: best_tr, best = tr, R
    return make_T(best, T[:3,3])
