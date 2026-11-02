#!/usr/bin/env python3
"""
Position-based visual servo on the wrist camera, with the estimator coupled in.

The error is defined entirely in the camera optical frame:

    T_move = T_cam_obj  @  inv(T*_cam_obj)          (required camera motion)
    v_cam  = lambda * log(T_move)

Because goal and measurement come from the same camera, hand-eye error, arm
kinematic error and torso sway cancel out of the loop instead of biasing its
fixed point. That is the reason for this formulation, not elegance.

Two things sit between the estimator and the law, both from the literature:
  * an error-state EKF whose motion prior is the commanded camera twist, so
    latency is predicted forward and dropouts coast instead of stalling
  * a gain scheduled by distance band, so close-range precision is not drowned
    out by the far-range error signal
"""
import numpy as np, mujoco
from frames import make_T, inv_T, adjoint, se3_error


def _exp_so3(w):
    q = np.zeros(4); R = np.zeros(9); n = np.linalg.norm(w)
    if n < 1e-12: return np.eye(3)
    mujoco.mju_axisAngle2Quat(q, w/n, n); mujoco.mju_quat2Mat(R, q)
    return R.reshape(3,3)

def _boxplus(T, dx):
    return make_T(_exp_so3(dx[3:]) @ T[:3,:3], T[:3,3] + dx[:3])


class PoseEKF:
    """Tracks T_cam_obj. Prediction is driven by the commanded camera twist:
    the object is static, so all apparent motion is the camera's own."""
    def __init__(self, sigma_t=0.0025, sigma_r_deg=1.5,
                 q_t=0.004, q_r_deg=3.0):
        self.T = None
        self.P = np.eye(6)
        self.R = np.diag([sigma_t**2]*3 + [np.deg2rad(sigma_r_deg)**2]*3)
        self.Q = np.diag([q_t**2]*3 + [np.deg2rad(q_r_deg)**2]*3)

    @property
    def ready(self): return self.T is not None

    def predict(self, v_cam, dt):
        if self.T is None: return
        T_c_cp = make_T(_exp_so3(v_cam[3:]*dt), v_cam[:3]*dt)   # camera moved
        Ti = inv_T(T_c_cp)
        self.T = Ti @ self.T
        F = adjoint(Ti)
        self.P = F @ self.P @ F.T + self.Q * dt

    def update(self, T_meas):
        if self.T is None:
            self.T = T_meas.copy(); self.P = self.R * 4.0; return
        y = se3_error(self.T, T_meas)
        S = self.P + self.R
        K = self.P @ np.linalg.inv(S)
        self.T = _boxplus(self.T, K @ y)
        self.P = (np.eye(6) - K) @ self.P

    @property
    def entropy(self):
        """Differential entropy of the pose estimate, up to a constant. Used to
        scale the gain down when the estimate is not trustworthy."""
        sign, logdet = np.linalg.slogdet(self.P)
        return 0.5*logdet if sign > 0 else 50.0


class PBVSController:
    # (upper bound on ||e_t|| in metres, gain). Four bands, following the
    # multi-perception-head idea: precision near contact must not be swamped
    # by the far-range signal.
    BANDS = ((0.016, 3.0), (0.032, 2.4), (0.064, 1.8), (np.inf, 1.2))

    def __init__(self, cam, T_star, v_max=0.25, w_max=1.5,
                 dls=0.05, fov_margin=40, entropy_gate=-28.0):
        self.cam, self.T_star = cam, T_star
        self.v_max, self.w_max, self.dls = v_max, w_max, dls
        self.fov_margin, self.entropy_gate = fov_margin, entropy_gate
        self.last_v = np.zeros(6)

    def error(self, T_cam_obj):
        return se3_error(np.eye(4), T_cam_obj @ inv_T(self.T_star))

    def gain(self, e_norm):
        for hi, g in self.BANDS:
            if e_norm < hi: return g
        return self.BANDS[-1][1]

    def camera_twist(self, T_cam_obj, entropy=None):
        e = self.error(T_cam_obj)
        lam = self.gain(np.linalg.norm(e[:3]))
        if entropy is not None and entropy > self.entropy_gate:
            lam *= 0.3                       # estimate is untrustworthy: back off
        v = lam * e
        # FOV guard: if the target is drifting toward the frame edge, damp the
        # motion that is pushing it there rather than servoing it out of view
        uv = self.cam.project(T_cam_obj[:3,3])
        if not self.cam.in_view(uv, self.fov_margin)[0]:
            v *= 0.35
        n_v, n_w = np.linalg.norm(v[:3]), np.linalg.norm(v[3:])
        if n_v > self.v_max: v[:3] *= self.v_max/n_v
        if n_w > self.w_max: v[3:] *= self.w_max/n_w
        self.last_v = v
        return v

    @staticmethod
    def twist_to_dq(v_cam, R_world_cam, J_world, dls):
        """Camera-frame twist -> joint velocities. The camera site and the
        optical frame share an origin, so only the rotation differs."""
        Rb = np.zeros((6,6)); Rb[:3,:3] = R_world_cam; Rb[3:,3:] = R_world_cam
        v_w = Rb @ v_cam
        return J_world.T @ np.linalg.solve(J_world @ J_world.T + dls**2*np.eye(6), v_w)
