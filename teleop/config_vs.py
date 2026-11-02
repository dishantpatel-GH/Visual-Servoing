#!/usr/bin/env python3
import numpy as np

# Derived via ChArUco - Mean Error: 4.54 mm, Max Error: 9.20 mm
T_TCP_CAM = np.array([
    [-0.00807, -0.50079,  0.86553, -0.04725],
    [-0.99818,  0.05570,  0.02292,  0.00778],
    [-0.05969, -0.86378, -0.50033,  0.05644],
    [ 0.00000,  0.00000,  0.00000,  1.00000]
])

def get_pbvs_gain(error_norm_m):
    """Band-scheduled gain from VISUAL_SERVOING.md Section 3.2"""
    err_mm = error_norm_m * 1000.0
    if err_mm < 16.0:
        return 3.0
    elif err_mm < 32.0:
        return 2.4
    elif err_mm < 64.0:
        return 1.8
    else:
        return 1.2

def adjoint_se3(T):
    """Maps twist [v, w] from one frame to another."""
    R = T[:3, :3]
    p = T[:3, 3]
    S_p = np.array([
        [ 0,    -p[2],  p[1]], 
        [ p[2],  0,    -p[0]], 
        [-p[1],  p[0],  0   ]
    ])
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[3:, 3:] = R
    Ad[:3, 3:] = S_p @ R
    return Ad