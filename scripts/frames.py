#!/usr/bin/env python3
"""
One module that owns every transform and every frame convention.

Roughly half of all visual-servoing bugs are a transposed rotation or an
optical-frame mix-up, and they present as "the servo runs backwards" rather
than as an exception. So all of it lives here, and test_frames.py checks it
against MuJoCo ground truth and against actual rendered pixels.

Conventions
-----------
MuJoCo camera frame : +X right, +Y up,   -Z view direction
OpenCV optical frame: +X right, +Y down, +Z view direction   <- what
    FoundationPose, OpenCV and every intrinsics matrix assume.
The two differ by a 180 deg rotation about X:  R_cv = R_mj @ diag(1,-1,-1)

Everything this module returns is in the OpenCV optical convention unless the
name says otherwise. Poses are 4x4 homogeneous, named T_a_b = pose of b in a.
"""
from dataclasses import dataclass
import numpy as np
import mujoco

# MuJoCo camera frame -> OpenCV optical frame
R_MJ2CV = np.diag([1.0, -1.0, -1.0])


# ------------------------------------------------------------------- SE(3) --
def make_T(R, p):
    T = np.eye(4); T[:3,:3] = R; T[:3,3] = p; return T

def inv_T(T):
    R, p = T[:3,:3], T[:3,3]
    return make_T(R.T, -R.T @ p)

def adjoint(T):
    """6x6 adjoint. Maps a twist expressed in frame b to frame a, given T_a_b.
    Twist ordering is [v; w] (linear first) throughout this project."""
    R, p = T[:3,:3], T[:3,3]
    S = np.array([[0,-p[2],p[1]],[p[2],0,-p[0]],[-p[1],p[0],0]])
    A = np.zeros((6,6))
    A[:3,:3] = R; A[:3,3:] = S @ R; A[3:,3:] = R
    return A

def se3_error(T_cur, T_des):
    """Pose error driving T_cur -> T_des, as [v; w] in the CURRENT frame.
    Translation is the plain difference; rotation is the axis-angle of the
    residual, which is what the PBVS control law consumes."""
    R_err = T_des[:3,:3] @ T_cur[:3,:3].T
    q = np.zeros(4); w = np.zeros(3)
    mujoco.mju_mat2Quat(q, R_err.flatten())
    mujoco.mju_quat2Vel(w, q, 1.0)
    return np.concatenate([T_des[:3,3] - T_cur[:3,3], w])


# ------------------------------------------------------------------ camera --
@dataclass
class CameraModel:
    """Pinhole model derived from a MuJoCo camera's vertical FOV."""
    width: int
    height: int
    fovy_deg: float

    @property
    def fy(self):  return (self.height/2.0) / np.tan(np.deg2rad(self.fovy_deg)/2.0)
    @property
    def fx(self):  return self.fy                      # square pixels
    @property
    def cx(self):  return self.width/2.0
    @property
    def cy(self):  return self.height/2.0

    @property
    def K(self):
        return np.array([[self.fx, 0, self.cx],
                         [0, self.fy, self.cy],
                         [0, 0, 1.0]])

    @property
    def fovx_deg(self):
        return float(np.degrees(2*np.arctan(self.width/(2*self.fx))))

    def project(self, p_cam):
        """OpenCV optical-frame points (..,3) -> pixels (..,2). +Z is forward."""
        p = np.atleast_2d(np.asarray(p_cam, float))
        z = np.clip(p[:,2], 1e-9, None)
        uv = np.stack([self.fx*p[:,0]/z + self.cx,
                       self.fy*p[:,1]/z + self.cy], axis=-1)
        return uv[0] if np.ndim(p_cam) == 1 else uv

    def unproject(self, uv, depth):
        """Pixels + metric depth along +Z -> OpenCV optical-frame points."""
        uv = np.atleast_2d(np.asarray(uv, float))
        d  = np.atleast_1d(np.asarray(depth, float))
        p  = np.stack([(uv[:,0]-self.cx)*d/self.fx,
                       (uv[:,1]-self.cy)*d/self.fy, d], axis=-1)
        return p[0] if np.ndim(uv) == 1 and np.ndim(depth) == 0 else p

    def in_view(self, uv, margin=0):
        uv = np.atleast_2d(uv)
        return ((uv[:,0] >= margin) & (uv[:,0] < self.width-margin) &
                (uv[:,1] >= margin) & (uv[:,1] < self.height-margin))

    @staticmethod
    def from_model(m, cam_name):
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        assert cid >= 0, f"no camera {cam_name!r}"
        w, h = m.cam_resolution[cid]
        if w == 0 or h == 0: w, h = 640, 480
        return CameraModel(int(w), int(h), float(m.cam_fovy[cid]))


# ------------------------------------------------------------------ frames --
class Frames:
    """Every pose the servo loop needs, read off one MjModel/MjData pair.

    On hardware the same interface is backed by pinocchio FK over the URDF plus
    the calibrated hand-eye extrinsic; nothing above this class changes.
    """
    def __init__(self, m, d):
        self.m, self.d = m, d

    # --- raw lookups --------------------------------------------------------
    def T_world_body(self, name):
        i = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)
        assert i >= 0, f"no body {name!r}"
        return make_T(self.d.xmat[i].reshape(3,3).copy(), self.d.xpos[i].copy())

    def T_world_site(self, name):
        i = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, name)
        assert i >= 0, f"no site {name!r}"
        return make_T(self.d.site_xmat[i].reshape(3,3).copy(), self.d.site_xpos[i].copy())

    def T_world_cam_mj(self, name):
        """Camera pose in the MUJOCO camera convention (-Z view)."""
        i = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, name)
        assert i >= 0, f"no camera {name!r}"
        return make_T(self.d.cam_xmat[i].reshape(3,3).copy(), self.d.cam_xpos[i].copy())

    def T_world_cam(self, name):
        """Camera pose in the OPENCV optical convention (+Z view). Use this."""
        T = self.T_world_cam_mj(name)
        return make_T(T[:3,:3] @ R_MJ2CV, T[:3,3])

    # --- the ones the servo actually uses -----------------------------------
    def T_cam_obj(self, cam_name, body_name):
        """Object pose in the camera optical frame. This is what FoundationPose
        estimates on hardware, and the quantity the servo goal is defined in."""
        return inv_T(self.T_world_cam(cam_name)) @ self.T_world_body(body_name)

    def T_cam_site(self, cam_name, site_name):
        return inv_T(self.T_world_cam(cam_name)) @ self.T_world_site(site_name)

    def T_wrist_cam(self, wrist_body, cam_name):
        """The hand-eye extrinsic. Constant by construction; on hardware this is
        what calibration estimates, and the servo is designed to be insensitive
        to error in it (goal and measurement share the camera frame)."""
        return inv_T(self.T_world_body(wrist_body)) @ self.T_world_cam(cam_name)

    def jac_site(self, site_name, dof_ids):
        """6 x ndof site Jacobian, rows ordered [v; w] to match se3_error."""
        i = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, site_name)
        jp = np.zeros((3, self.m.nv)); jr = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jp, jr, i)
        return np.vstack([jp[:, dof_ids], jr[:, dof_ids]])
