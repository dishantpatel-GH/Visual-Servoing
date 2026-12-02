#!/usr/bin/env python3
"""
curobo_esdf.py -- head-camera depth straight into cuRobo's native TSDF/ESDF,
as an alternative to the cuboid fitting in approach_scene.obstacle_boxes.

Why this exists
---------------
cuRoboV2-Fast (v0.9.0, which is what third_party/curobo is on) ships a
GPU-native volumetric mapper: depth frames fuse into a block-sparse TSDF and an
ESDF is generated on demand, which the planner queries directly as
``Scene(voxel=[grid])``. Measured on one 848x480 head-cam frame on this machine:

    our cuboid fitting   1916 ms   -> 821 cuboids
    native TSDF + ESDF      10 ms   -> one ESDF grid

Both end up describing the same depth image; the native one is ~190x cheaper
and gives the planner smooth distance gradients instead of 821 discrete boxes.

The shell problem, and truncation_distance
------------------------------------------
A TSDF built from a single viewpoint can only observe front faces, so by
default everything behind a surface reads as FREE. Probing straight down
through the table top with the stock 20 mm truncation that cuRobo's own example
uses, the space under the table came back at +22 to +184 mm, i.e. wide open.
That is the same failure that ray_extrude() and the column extrusion exist to
prevent in the cuboid path, and dropping the ESDF in naively reintroduces it.

``truncation_distance`` sets how deep behind an observed surface stays solid.
Swept on this scene:

    trunc    table solid   prop tail   escape corridor
     20 mm      0 mm (!)     0 mm         +160 mm
     40 mm      0 mm (!)     0 mm         +160 mm
     60 mm      0 mm (!)    40 mm         +160 mm
     80 mm     70 mm        40 mm         +160 mm
    100 mm     90 mm        40 mm         +160 mm
    140 mm    120 mm        40 mm         +160 mm

So 100 mm: the table (a ~40 mm slab) is solid with margin, the cost of
fattening obstacles away from the camera saturates at 40 mm rather than growing
with truncation, and the corridor the arm needs is untouched -- the rest pose
puts the TCP 163 mm BELOW the table top, so it starts under table height and
must come up past the edge, and that route stays open at every setting tested.

Rejected alternative: ``Mapper.extract_mesh()`` into ``Scene(mesh=[...])``
works and the planner accepts it, but takes 46.8 s for 201k vertices. The ESDF
is 4700x faster for the same information.

Pair this with a 35 mm sphere buffer
------------------------------------
curobo_robot.SPHERE_BUFFER_M is 25 mm, which is correct for the cuboid path
because that path silently self-pads ~10 mm. This ESDF is accurate to 2 mm, so
at a 25 mm buffer the planner spends the recovered room and realised clearance
falls to a +18.6 mm minimum over the 10-scene set -- inside the 20-30 mm pose
error the blind approach has to survive. At 35 mm the minimum is +29.1 mm and
nothing is lost: 10/10 still plan, every scene picks the same pose, same wall
clock. So if this becomes the default obstacle model, set SPHERE_BUFFER_M to
0.035 in the same change.

One frame or many
-----------------
``integrate()`` may be called once or repeatedly -- the TSDF is an accumulator,
so a live feed fuses views and fills occlusion holes. Nothing ever observes the
underside of a table, though, so truncation is still needed either way.

With the arm in frame a feed also needs the robot masked out of every frame,
or the arm maps itself as an obstacle. This is not a small correction: on a
real capture with the right arm reaching into view
(data/head_cam_real/arm_box_848.npz) the arm is **2461 of the 5839 occupied
voxels standing on the table, 42% of the scene** -- more than the actual box
obstacle, which is 1678. Unmasked, the planner refuses to move because its own
arm is in the way. head_depth() below does the masking in sim with a two-render
trick; the real robot needs cuRobo's RobotSegmenter driven by the measured
joint state, which is NOT yet wired up here.

Real depth, and why FilterDepth is on by default
------------------------------------------------
MuJoCo's rendered depth is exact. A real D435i is not, and the TSDF believes
whatever it is handed, so sensor artefacts turn straight into geometry. The
one that matters is flying pixels: at every depth discontinuity the stereo
matcher returns points interpolated between foreground and background, which
hang in free space along the silhouette of every object, and the TSDF fuses
them into phantom surfaces where there is nothing.

``FilterDepth`` is cuRobo's own, a single fused Warp kernel, and it is on by
default here with only its flying-pixel stage enabled -- see DEPTH_FILTER for
the measurement that chose that. It costs 1.6 ms on an 848x480 frame.

What it does NOT fix, measured on the same data: range noise. The table comes
back with a 2.8 mm plane-fit RMS, and essentially all of it survives both
spatial filtering (the noise is correlated at r=0.99 between neighbours) and
temporal averaging (30 frames gets 2.78 -> 2.63 mm). It is structured sensor
error, not something to filter out, so the obstacle margin has to absorb it
rather than the pipeline pretending it is gone.

Set ``depth_filter=False`` to bypass it; sim depth needs no filtering, and the
sim A/B in scripts/compare_ab.py was run without it.
"""

import copy
import time
from pathlib import Path

import numpy as np

CFG = dict(
    voxel_size=0.005,
    esdf_voxel_size=0.01,      # cuRobo's 50 mm default is far too coarse for
                               # the 22-47 mm clearances this task runs at
    truncation_distance=0.100,  # see the sweep above; 20 mm leaves a shell
    depth_max=1.6,             # the head cam also sees floor and walls out to
                               # 2.9 m; the arm's reach is 853 mm
    depth_min=0.05,
    extent=(1.6, 1.6, 1.4),
    centre=(0.55, 0.0, -0.30),  # pelvis frame
    device="cuda:0",
    depth_filter=True,          # see DEPTH_FILTER; harmless on sim depth, and
                                # the real sensor is unusable without it
)

# Parameters for cuRobo's FilterDepth. The bilateral stage is deliberately OFF,
# which is not the obvious choice, so the measurement is recorded here. All
# numbers from scripts/eval_depth_filter.py on 30 frames of the real head
# camera at 848x480 (data/head_cam_real/fixture_848.npz), a table with the
# tibial fixture on it at ~0.6 m:
#
#   config                        table RMS   object h   object px   phantom
#                                      (mm)       (mm)                voxels
#   raw                                2.82       68.4      33574        730
#   flying only                        2.82       67.9      32825        698
#   flying + bilateral                 2.79       67.8      32825        708
#   bilateral only                     2.79       68.2      33574        738
#
# "phantom" counts occupied ESDF voxels floating in free space 60-400 mm above
# the table, which is where the arm flies. The real objects are identical in
# every row, so differences are artefact.
#
# Re-run on the harder scene it deserved -- the arm in frame at 0.4 m against a
# 1.2 m background, plus a tall box with sharp edges
# (data/head_cam_real/arm_box_848.npz) -- the conclusion holds and in fact
# weakens: flying=0.5 removes 7 of 1424 phantom voxels, and cuRobo's defaults
# ADD 6. The reason there is so little to remove is that this D435i already
# refuses the pixels that would have become flying pixels: valid depth falls
# from 88% to 76% in that scene, and the discontinuities come back as holes
# rather than as interpolated geometry. The filter is cheap insurance against
# a sensor that is less conservative, not a fix for a problem this one has.
#
#   bilateral_kernel_size=None  Turning the bilateral OFF. It buys 0.03 mm of
#       plane RMS, because this sensor's range noise is spatially CORRELATED --
#       measured autocorrelation on the table is 0.987 at one pixel and still
#       0.50 at sixteen. A 5x5 average of 25 samples that are 99% the same
#       sample cannot reduce it. Worse, smoothing across depth steps partly
#       rebuilds the interpolated geometry the flying-pixel stage just removed:
#       phantom voxels go back UP from 698 to 708. It costs ~0.4 ms to make the
#       map slightly worse.
#   flying_pixel_threshold=0.5  This is the stage that earns its place: 32 of
#       730 phantom voxels gone (-4.4%) for 0.5 mm of object height and 2.2% of
#       object pixels. Swept 0.3/0.5/0.7 -- 0.3 is too timid (-15 voxels), 0.7
#       removes more phantoms (-52) but eats 6.8% of the real object's pixels,
#       which is the wrong direction to trade. 0.5 means a pixel is dropped
#       when a 4-neighbour differs by more than 2% of its range, 20 mm at 1 m.
#
# Do not "improve" this by re-enabling the bilateral without re-running the
# eval; on a different sensor or a textured scene the correlation may differ,
# but on this one it has been measured and it does not help.
DEPTH_FILTER = dict(
    flying_pixel_threshold=0.5,
    bilateral_kernel_size=None,
)


def quat_wxyz(R):
    """Rotation matrix -> (w, x, y, z), which is cuRobo's Pose convention."""
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(np.asarray(R, float)).as_quat()
    return np.array([w, x, y, z], dtype=np.float32)


class RobotMasker:
    """
    Delete the robot's own body from a REAL depth frame, from joint state.

    This is the hardware counterpart of head_depth() below. In sim the robot
    is found by rendering the scene twice and keeping the pixels that differ;
    on the robot there is only one image, so cuRobo's RobotSegmenter poses the
    robot's collision spheres from the measured joint angles, projects the
    depth into the same frame, and drops every point that lands inside a
    sphere.

    It is not optional when the arm can be in shot. Measured on a real capture
    with the right arm reaching into view, the arm is 2461 of the 5839 occupied
    voxels standing on the table -- 42% of the scene, more than the real
    obstacle. Unmasked, the planner finds its own arm in the way of its start
    state and declines to plan.

    When the arm is out of frame this costs one kernel launch and removes
    nothing, so it is safe to leave on for the one-shot capture the approach
    takes before it moves.

    Validated against the exact two-render sim mask, which is ground truth:
    0 of 202102 robot pixels missed over every pose where the arm was in view
    (scripts/eval_robot_mask.py). End to end on one scene, occupied voxels in
    the finished ESDF:

        no masking                      59181
        this masker                     54873
        two-render sim masking (exact)  56744

    i.e. it removes the arm and lands 3.3% below the exact answer -- it takes
    slightly too much rather than too little, which is the right direction.

        masker = RobotMasker()
        depth, mask = masker.mask(depth_m, K, T_pelvis_cam, q)

    `q` is every joint in `masker.joint_names`, as a dict or a sequence. The
    whole robot is posed, not just the right arm, because the head camera also
    sees the torso, the left arm and the legs.
    """

    def __init__(self, cfg=None, distance_threshold=0.03, sphere_buffer=None,
                 use_cuda_graph=False, device=None):
        """
        distance_threshold  extra slop in metres around every collision sphere.
            Swept against exact sim ground truth by scripts/eval_robot_mask.py
            over 4 poses with the arm in the head camera's view, 202102 robot
            pixels in total:

                threshold   robot px MISSED   world px deleted
                   0 mm       3287  (1.63%)      0.7 - 0.9%
                  10 mm        102  (0.05%)      1.3 - 1.9%
                  20 mm          0  (0.00%)      2.3 - 3.1%
                  30 mm          0  (0.00%)      3.7 - 4.3%
                  50 mm          0  (0.00%)      7.1 - 7.7%   <- cuRobo default

            The two errors are not symmetric. A missed robot pixel becomes the
            robot's own body in the obstacle map and makes the planner reject
            its own start state; a deleted world pixel is only a hole, and the
            TSDF's truncation already reads unseen space as solid. So the
            threshold has to be past the knee, not on it.

            20 mm is where sim first reaches zero. The default is 30 mm because
            the real robot adds error sim does not have: ~3 mm of depth noise
            (measured), plus hand-eye calibration and any URDF-to-real joint
            mismatch. 30 mm keeps the sim margin at zero with headroom and
            still deletes half of what cuRobo's default would.

            The deleted pixels are a dilation of the robot's own silhouette,
            not scattered over the scene, so they cost table around the arm
            rather than geometry elsewhere. The exception is an object touching
            the gripper, which gets partly eaten -- lower this if you ever map
            something held in the hand.
        sphere_buffer  overrides the config's collision_sphere_buffer for
            masking only. None keeps the file's value (25 mm).
        """
        import yaml
        from curobo.perception import RobotSegmenter

        if cfg is None:
            from teleop import curobo_robot as CR
            cfg = yaml.safe_load(Path(CR.CONFIG_OUT).read_text())
        cfg = copy.deepcopy(cfg)
        if "robot_cfg" in cfg:
            cfg = cfg["robot_cfg"]
        # Deliberately NOT curobo_approach.robot_cfg(): that locks everything
        # but the right arm at its home values, and a locked joint is posed
        # from the file rather than from the robot. The camera sees the real
        # torso and the real left arm, so every joint has to be free and fed
        # its measured value.
        cfg["kinematics"]["lock_joints"] = {}

        self.seg = RobotSegmenter.from_robot_file(
            cfg,
            collision_sphere_buffer=sphere_buffer,
            distance_threshold=distance_threshold,
            use_cuda_graph=use_cuda_graph)

        # Work around a cuRobo bug. RobotSegmenter defaults ops_dtype to
        # bfloat16 and from_robot_file does not forward the argument, so there
        # is no supported way to change it. Its own _mask_op then casts the
        # spheres to bfloat16 and hands them to a checker that accepts only
        # float16 or float32, and every call dies with
        #   "robot_spheres: expected dtype torch.float32, got torch.bfloat16"
        # on the non-torch.compile path, which is the path this install takes.
        # Setting it before the first call is safe: the projection rays and
        # every buffer are allocated lazily from this attribute.
        import torch as _torch
        self.seg._ops_dtype = _torch.float32

        self.joint_names = list(self.seg.kinematics.joint_names)
        self.device = device or CFG["device"]
        self.distance_threshold = distance_threshold

    def q_vector(self, q):
        """A dict or sequence of joint values -> the order the segmenter wants."""
        if isinstance(q, dict):
            missing = [n for n in self.joint_names if n not in q]
            if missing:
                raise KeyError(
                    "joint state is missing %d of the robot's joints, starting "
                    "with %s. Masking with a wrong pose is worse than not "
                    "masking, so this is refused rather than defaulted to zero."
                    % (len(missing), missing[:4]))
            return np.array([float(q[n]) for n in self.joint_names], np.float32)
        v = np.asarray(q, np.float32).ravel()
        if v.size != len(self.joint_names):
            raise ValueError("expected %d joint values, got %d"
                             % (len(self.joint_names), v.size))
        return v

    def mask(self, depth_m, K, T_robot_cam, q):
        """
        Returns (depth_without_robot HxW float32, robot_mask HxW bool).

        T_robot_cam is the camera pose in the ROBOT BASE frame (pelvis), the
        same frame HeadCamEsdf works in -- not the MuJoCo world.
        """
        import torch
        from curobo.types import CameraObservation, JointState, Pose

        depth_m = np.ascontiguousarray(np.asarray(depth_m, np.float32))
        T = np.asarray(T_robot_cam, float)
        dev = self.device

        obs = CameraObservation(
            name="head",
            depth_image=torch.from_numpy(depth_m).to(dev, torch.float32).unsqueeze(0),
            intrinsics=torch.from_numpy(
                np.ascontiguousarray(np.asarray(K, np.float32))).to(dev).unsqueeze(0),
            pose=Pose(
                position=torch.tensor(T[:3, 3], dtype=torch.float32,
                                      device=dev).view(1, 3),
                quaternion=torch.tensor(quat_wxyz(T[:3, :3]),
                                        device=dev).view(1, 4)),
            # depth is already metres, so the raw-units scale must be 1.0;
            # leaving cuRobo's 0.001 default here shrinks the cloud by 1000x
            # and the mask silently comes back empty.
            depth_to_meter=1.0,
        )
        js = JointState.from_position(
            torch.from_numpy(self.q_vector(q)).to(dev).view(1, -1),
            joint_names=self.joint_names)

        mask, filtered = self.seg.get_robot_mask(obs, js)
        return (filtered[0].detach().cpu().numpy().astype(np.float32).copy(),
                mask[0].detach().cpu().numpy().astype(bool).copy())


def fit_table(points, tol=0.012, iters=300, seed=0):
    """
    The dominant near-horizontal plane in an Nx3 cloud: (normal, d, inliers).

    In the pelvis frame the table top is horizontal, so candidates whose
    normal is tilted more than 25 deg from vertical are rejected outright --
    that stops a big vertical surface (a wall, the side of a box) winning the
    vote and the "table" ending up on its edge.
    """
    P = np.asarray(points, float)
    rng = np.random.default_rng(seed)
    best = (None, None, None, -1)
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln < 1e-9:
            continue
        n = n / ln
        if abs(n[2]) < np.cos(np.radians(25.0)):
            continue
        d = -float(n @ a)
        inl = np.abs(P @ n + d) < tol
        k = int(inl.sum())
        if k > best[3]:
            best = (n, d, inl, k)
    if best[0] is None:
        raise RuntimeError("no near-horizontal plane in this cloud")
    n, d, inl, _ = best
    q = P[inl]
    cen = q.mean(axis=0)
    _, _, vt = np.linalg.svd(q - cen, full_matrices=False)
    n = vt[-1] / np.linalg.norm(vt[-1])
    if n[2] < 0:
        n = -n
    d = -float(n @ cen)
    return n, d, np.abs(P @ n + d) < tol


def table_extension(points, half_y=1.2, x_far=1.5, thickness=0.5,
                    margin=0.0, tol=0.012, pad=0.01, skin=True):
    """
    Cuboids for the parts of the table the camera could NOT see.

    The head camera's field of view cuts the table off at about +/-0.7 m
    laterally at this range. That is where the VIEW ends, not where the table
    ends, so the map reports free space beside the table and a planner is
    entitled to swing the arm out through that gap and into the real thing.

    The fix is NOT one big slab over the whole table. The depth already has
    the observed part, accurately and with the fixture and plate standing on
    it; replacing that with a box both throws away real detail and -- because
    a thick slab fills the volume under and in front of the near edge, which
    is exactly where the arm hangs -- walls the arm into its own start pose.
    Measured: a single slab from the observed near edge made every one of the
    top 12 goal poses unplannable.

    So only the UNSEEN parts are declared, as wings beyond the observed
    footprint:

        left wing    y from  y_max  to +half_y
        right wing   y from -half_y to  y_min
        far wing     x from  x_max  to  x_far, across the observed y band

    Each is oriented to the fitted table plane -- the table comes back tilted
    a degree or two, and over a metre that is 30 mm, the whole clearance
    budget -- and extends downward by `thickness` so going under the unseen
    table is not a route either.

    Returns (list[Cuboid], info).
    """
    from curobo.scene import Cuboid

    P = np.asarray(points, float)
    n, d, inl = fit_table(P, tol=tol)
    tbl = P[inl]
    x0 = float(np.percentile(tbl[:, 0], 1.0))
    x1 = float(np.percentile(tbl[:, 0], 99.0))
    y0 = float(np.percentile(tbl[:, 1], 1.0))
    y1 = float(np.percentile(tbl[:, 1], 99.0))

    z_axis = n / np.linalg.norm(n)
    x_axis = np.array([1.0, 0.0, 0.0]) - z_axis * z_axis[0]
    nx = np.linalg.norm(x_axis)
    x_axis = (x_axis / nx) if nx > 1e-6 else np.array([1.0, 0.0, 0.0])
    y_axis = np.cross(z_axis, x_axis)
    R = np.column_stack([x_axis, y_axis, z_axis])
    qw, qx, qy, qz = quat_wxyz(R)

    def make(name, xa, xb, ya, yb, thick=None):
        if xb - xa < 1e-3 or yb - ya < 1e-3:
            return None
        th = float(thickness if thick is None else thick)
        cx, cy = 0.5 * (xa + xb), 0.5 * (ya + yb)
        cz = (-d - n[0] * cx - n[1] * cy) / n[2]
        # top face sits `margin` above the fitted plane, body hangs below it
        c = np.array([cx, cy, cz]) + z_axis * (margin - 0.5 * th)
        return Cuboid(name=name, dims=[xb - xa, yb - ya, th],
                      pose=[float(c[0]), float(c[1]), float(c[2]),
                            float(qw), float(qx), float(qy), float(qz)])

    # `margin` lifts every top face and pulls the near edge toward the robot.
    # Both directions matter and for the same reason: the real gripper grazed
    # the table while the map said it was clear, so the modelled table has to
    # sit slightly proud of the measured one, and start slightly sooner.
    x_near = x0 - margin

    parts = [
        make("table_wing_left", x_near, float(x_far), y1 - pad, float(half_y)),
        make("table_wing_right", x_near, float(x_far), -float(half_y), y0 + pad),
        make("table_wing_far", x1 - pad, float(x_far), y0 + pad, y1 - pad),
    ]
    if skin and margin > 0:
        # A thin slab over the table the camera DID see, with its top face
        # `margin` above the fitted plane. The depth already has that surface;
        # this is a safety skin on top of it, and it is thin so it cannot
        # swallow the fixture (top ~32 mm) or the plate (~54 mm) standing on
        # the table.
        parts.append(make("table_skin", x_near, x1 + pad, y0 + pad, y1 - pad,
                          thick=margin + 0.02))
    cubs = [c for c in parts if c is not None]

    info = dict(normal=[float(v) for v in n], inliers=int(inl.sum()),
                tilt_deg=float(np.degrees(np.arccos(min(1.0, abs(n[2]))))),
                observed_x=[x0, x1], observed_y=[y0, y1],
                margin=float(margin), near_edge=float(x0 - margin),
                wxyz=[float(qw), float(qx), float(qy), float(qz)],
                thickness=float(thickness), half_y=float(half_y),
                x_far=float(x_far),
                parts=[dict(name=c.name, dims=list(c.dims),
                            centre=list(c.pose[:3])) for c in cubs])
    return cubs, info


def joints_from_mujoco(model, data, names):
    """Joint values for `names`, read out of a MuJoCo model. For testing."""
    out = {}
    for n in names:
        try:
            out[n] = float(data.qpos[model.jnt_qposadr[model.joint(n).id]])
        except (KeyError, ValueError):
            out[n] = 0.0
    return out


def make_depth_filter(image_hw, depth_min=None, depth_max=None, device=None,
                      **kw):
    """A configured cuRobo FilterDepth, with this module's parameters.

    Separate from HeadCamEsdf so the filter can be measured on its own -- see
    scripts/eval_depth_filter.py -- without building a mapper.
    """
    from curobo.perception import FilterDepth

    fkw = dict(DEPTH_FILTER)
    fkw.update(kw)
    return FilterDepth(
        image_shape=(int(image_hw[0]), int(image_hw[1])),
        depth_minimum_distance=CFG["depth_min"] if depth_min is None else depth_min,
        depth_maximum_distance=CFG["depth_max"] if depth_max is None else depth_max,
        device=CFG["device"] if device is None else device,
        num_batch=1,
        **fkw)


def filter_depth_np(depth_m, flt=None, **kw):
    """Filter one HxW metre-valued depth image, numpy in and numpy out."""
    import torch

    depth_m = np.ascontiguousarray(np.asarray(depth_m, np.float32))
    if flt is None:
        flt = make_depth_filter(depth_m.shape, **kw)
    t = torch.from_numpy(depth_m).to(flt.device, torch.float32).unsqueeze(0)
    out, valid = flt(t)
    return (out[0].detach().cpu().numpy().copy(),
            valid[0].detach().cpu().numpy().copy())


def head_depth(model, data, camera=None, depth_max=None):
    """
    The head camera's depth with the robot removed, plus K and the camera pose.

    Same two-render masking as approach_scene.scene_points -- full scene, then
    the robot alone, and a pixel whose range matches the robot's own range is
    the robot. scene_points returns the back-projected points and throws the
    image away; the mapper wants the image.

    Returns (depth_metres HxW float32, K 3x3, T_world_cam 4x4).
    """
    from teleop import approach_scene as AS

    camera = AS.HEAD_CAM if camera is None else camera
    depth_max = CFG["depth_max"] if depth_max is None else depth_max

    cid = model.camera(camera).id
    K = AS.intrinsics(float(model.cam_fovy[cid]), AS.CAM_W, AS.CAM_H)
    T = AS.camera_pose(model, data, camera)          # OpenCV optical frame

    full = AS.render_depth(model, data, camera, AS.CAM_W, AS.CAM_H, groups=None)
    own = AS.render_depth(model, data, camera, AS.CAM_W, AS.CAM_H,
                          groups=set(AS.GROUP_ROBOT))
    is_robot = (np.isfinite(own) & (own < 3.0)
                & (np.abs(full - own) <= AS.ROBOT_DEPTH_TOL_M))

    d = np.where(is_robot, 0.0, full).astype(np.float32)
    d[~np.isfinite(d)] = 0.0
    d[d > depth_max] = 0.0
    return d, K, T


class HeadCamEsdf:
    """
    A persistent TSDF of what the head camera has seen, as a cuRobo Scene.

    Frames are given in the MuJoCo world and converted to cuRobo's pelvis frame
    here, so callers never have to think about the offset.

        m = HeadCamEsdf(image_hw=(480, 848), offset=CA.pelvis_offset(xml))
        m.integrate(depth, K, T_world_cam)      # once, or every frame
        scene = m.scene()
    """

    def __init__(self, image_hw, offset, K=None, filter_kw=None, masker=None,
                 inflate=0.0, **kw):
        import torch

        cfg = dict(CFG)
        cfg.update(kw)
        self.cfg = cfg
        self.offset = np.asarray(offset, float)
        self.device = cfg["device"]
        self.image_hw = (int(image_hw[0]), int(image_hw[1]))
        self.n_frames = 0
        self._grid = None
        self._rgb = None
        # Real depth only. Sim callers use head_depth(), which has already
        # removed the robot by the time the image gets here.
        self.masker = masker
        self.n_masked_px = 0
        # Grow every mapped surface by this many metres. Real depth puts the
        # surface where the sensor says it is, which on a grazing incidence
        # and a dark edge is a centimetre optimistic.
        self.inflate_m = float(inflate)

        from curobo.perception import Mapper, MapperCfg

        self.filter = None
        if cfg.get("depth_filter", True):
            from curobo.perception import FilterDepth

            fkw = dict(DEPTH_FILTER)
            fkw.update(filter_kw or {})
            self.filter_kw = fkw
            # Share the mapper's range so the two stages cannot disagree about
            # what counts as a valid pixel.
            self.filter = FilterDepth(
                image_shape=self.image_hw,
                depth_minimum_distance=cfg["depth_min"],
                depth_maximum_distance=cfg["depth_max"],
                device=self.device,
                num_batch=1,
                **fkw)
        else:
            self.filter_kw = None

        self.mapper = Mapper(MapperCfg(
            voxel_size=cfg["voxel_size"],
            esdf_voxel_size=cfg["esdf_voxel_size"],
            extent_meters_xyz=tuple(cfg["extent"]),
            extent_esdf_meters_xyz=tuple(cfg["extent"]),
            grid_center=torch.tensor(cfg["centre"], dtype=torch.float32),
            truncation_distance=cfg["truncation_distance"],
            depth_minimum_distance=cfg["depth_min"],
            depth_maximum_distance=cfg["depth_max"],
            num_cameras=1,
            image_height=self.image_hw[0],
            image_width=self.image_hw[1],
            device=self.device,
            block_size=2,
        ))

    # -- building -------------------------------------------------------------

    def integrate(self, depth_m, K, T_world_cam, q=None):
        """
        Fuse one frame. depth_m is metres, zero where there is no return.

        `q` is the robot's joint state, required when this mapper was built
        with a masker and rejected when it was not -- silently skipping the
        mask is the failure this whole path exists to prevent.
        """
        import torch
        from curobo.types import CameraObservation, Pose

        depth_m = np.ascontiguousarray(np.asarray(depth_m, np.float32))
        if depth_m.shape != self.image_hw:
            raise ValueError("depth is %s, mapper was built for %s"
                             % (depth_m.shape, self.image_hw))

        T = np.asarray(T_world_cam, float).copy()
        T[:3, 3] = T[:3, 3] - self.offset          # MuJoCo world -> pelvis

        if self.masker is not None:
            if q is None:
                raise ValueError(
                    "this mapper has a RobotMasker, so integrate() needs the "
                    "joint state. Without it the robot's own arm is fused in "
                    "as an obstacle and the planner will refuse its own start "
                    "state.")
            before = int((depth_m > 0).sum())
            depth_m, robot_px = self.masker.mask(depth_m, K, T, q)
            self.n_masked_px = int(robot_px.sum())
            del before
        elif q is not None:
            raise ValueError(
                "joint state was passed but this mapper has no masker; build "
                "it with HeadCamEsdf(..., masker=RobotMasker()) or drop q.")

        # The camera integrator dereferences rgb_images.shape unconditionally,
        # so an RGB plane is not optional even when only geometry is wanted.
        if self._rgb is None:
            self._rgb = torch.zeros((1, self.image_hw[0], self.image_hw[1], 3),
                                    dtype=torch.uint8, device=self.device)

        depth_t = torch.from_numpy(depth_m).to(self.device,
                                               torch.float32).unsqueeze(0)
        if self.filter is not None:
            # FilterDepth is strictly batched (B, H, W) and returns a view into
            # its own pre-allocated buffer, so there is no allocation here and
            # the result must be consumed before the next call.
            depth_t, _valid = self.filter(depth_t)

        obs = CameraObservation(
            name="head",
            depth_image=depth_t,
            rgb_image=self._rgb,
            pose=Pose(
                position=torch.tensor(T[:3, 3], dtype=torch.float32,
                                      device=self.device).view(1, 3),
                quaternion=torch.tensor(quat_wxyz(T[:3, :3]),
                                        device=self.device).view(1, 4)),
            intrinsics=torch.from_numpy(
                np.ascontiguousarray(np.asarray(K, np.float32))
            ).to(self.device).unsqueeze(0),
        )
        self.mapper.integrate(obs)
        self.n_frames += 1
        self._grid = None          # the ESDF is now stale
        return self

    def voxel_grid(self):
        """The ESDF, recomputed only when a new frame has come in."""
        if self._grid is None:
            self._grid = self.mapper.compute_esdf()
            if self.inflate_m:
                self._apply_inflation(self._grid, self.inflate_m)
        return self._grid

    @staticmethod
    def _apply_inflation(vg, margin):
        """
        Grow every surface in the ESDF outward by `margin` metres.

        The grid stores a signed distance, so subtracting a constant moves the
        zero crossing outward by exactly that much: everything within `margin`
        of a real surface now reads as inside it. One subtraction dilates the
        table, the box, the fixture and anything else the camera saw, with no
        assumption about what they are -- which is the point, because the
        thing the gripper grazed need not be the thing anyone modelled.

        This is NOT the same as raising the robot's collision_sphere_buffer.
        That inflates the robot and so also inflates it against itself; this
        inflates only what the camera saw.
        """
        f = vg.feature_tensor
        f -= float(margin)
        return vg

    def inflate(self, margin):
        """Set the surface inflation, in metres. Applies on the next build."""
        self.inflate_m = float(margin)
        self._grid = None
        return self

    def scene(self, extra_cuboids=None):
        """A cuRobo Scene holding the ESDF, plus any analytic boxes."""
        from curobo.scene import Scene
        if extra_cuboids:
            return Scene(voxel=[self.voxel_grid()], cuboid=list(extra_cuboids))
        return Scene(voxel=[self.voxel_grid()])

    def reset(self):
        self.mapper.reset()
        self.n_frames = 0
        self._grid = None
        return self

    # -- inspection -----------------------------------------------------------

    def occupied_points(self, budget=20000):
        """
        Surface samples in the PELVIS frame, for sanity checks and plots.

        A SAMPLE, not an inventory: cuRobo's sample_budget defaults to 2000,
        which silently looks like "the map has 2000 voxels". Use
        occupied_voxel_count() when you want the actual number.
        """
        occ = self.mapper.extract_occupied_points(sample_budget=int(budget))
        n = int(occ.count[0].item())
        return occ.positions[:n].detach().cpu().numpy()

    def occupied_voxel_count(self):
        """How many ESDF voxels are at or inside a surface. Exact, not sampled."""
        vg = self.voxel_grid()
        f = vg.feature_tensor
        while f.dim() > 3:
            f = f[0]
        return int((f <= 0).sum().item())

    def distance_at(self, p_world):
        """
        Signed distance at a MuJoCo-world point, metres. Negative is inside.

        Nearest-voxel lookup, validated against 400 known-occupied surface
        points (median error 0.0 mm).
        """
        import torch

        vg = self.voxel_grid()
        f = vg.feature_tensor
        while f.dim() > 3:
            f = f[0]
        f = f.detach().cpu().numpy()
        vs = float(vg.voxel_size)
        pose = vg.pose
        centre = (pose[:3].detach().cpu().numpy().astype(float)
                  if torch.is_tensor(pose) else np.asarray(pose[:3], float))
        dims = np.array(f.shape)
        lo = centre - (dims - 1) * vs / 2.0
        idx = np.rint((np.asarray(p_world, float) - self.offset - lo) / vs)
        idx = idx.astype(int)
        if np.any(idx < 0) or np.any(idx >= dims):
            return np.nan
        return float(f[idx[0], idx[1], idx[2]])


def scene_from_head_depth(model, data, offset, **kw):
    """One-shot convenience: render, mask, integrate, return (scene, map, dt)."""
    t0 = time.time()
    depth, K, T = head_depth(model, data, depth_max=kw.get("depth_max",
                                                           CFG["depth_max"]))
    m = HeadCamEsdf(depth.shape, offset, **kw)
    m.integrate(depth, K, T)
    scene = m.scene()
    return scene, m, time.time() - t0
