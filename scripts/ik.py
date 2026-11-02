#!/usr/bin/env python3
"""Damped-least-squares IK on a MuJoCo site, shared by the pose solvers."""
import numpy as np, mujoco
from frames import se3_error, make_T

def dls_ik(m, d, site, T_des, qadr, dofs, lo, hi, q_seed=None,
           iters=600, lam=0.06, k_null=0.05, step=0.10, tol_p=2e-4, tol_r=2e-3):
    """Drive `site` to T_des using the joints at (qadr, dofs). Modifies d.qpos.
    Returns (converged, pos_err_m, rot_err_rad, iterations)."""
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for it in range(iters):
        mujoco.mj_forward(m, d)
        T_cur = make_T(d.site_xmat[site].reshape(3,3).copy(), d.site_xpos[site].copy())
        e = se3_error(T_cur, T_des)
        if np.linalg.norm(e[:3]) < tol_p and np.linalg.norm(e[3:]) < tol_r:
            return True, float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:])), it
        mujoco.mj_jacSite(m, d, jp, jr, site)
        J = np.vstack([jp[:, dofs], jr[:, dofs]])
        dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), e)
        if q_seed is not None:
            dq += k_null * (np.eye(len(dofs)) - np.linalg.pinv(J) @ J) @ (q_seed - d.qpos[qadr])
        d.qpos[qadr] = np.clip(d.qpos[qadr] + np.clip(dq, -step, step), lo, hi)
    mujoco.mj_forward(m, d)
    T_cur = make_T(d.site_xmat[site].reshape(3,3).copy(), d.site_xpos[site].copy())
    e = se3_error(T_cur, T_des)
    return False, float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:])), iters
