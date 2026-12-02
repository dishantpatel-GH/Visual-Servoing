#!/usr/bin/env python3
"""
Teleop + Visual Servoing for the G1 -- TIBIAL BASE PLATE, PICK *AND* PLACE
-----------------------------------------------------------------------------
tibial_base_plate_VS.py with a second servo added: after the plate is picked up
and teleoped over to the fixture, 'f' drives its stem into the fixture's hole.
The pick half is unchanged, so if the place half misbehaves the original file
still picks exactly as it did.

    'y'  PICK   -> the taught pre-grasp (data/teach/pregrasp_goal_tibial_plate.json)
    'f'  PLACE  -> the stem into the fixture's hole, then release
    't'  stops whichever is running and hands the arm back to teleop

Needs third_party/FoundationPose/fp_realsense_tibial_plate_fixture.py on 5555 --
the MERGED runner. 'y' works against the plate-only runner too, but 'f' cannot:
it needs the hole, which only the merged runner publishes (under "fixture").

PICK, unchanged from tibial_base_plate_VS.py
--------------------------------------------
Teach-and-repeat on T_cam_obj: standoff -> insert -> pre-grasp, gated on
rotation alone (there is no lateral gate; see the comment on the constants).

PLACE, new here
---------------
NOT teach-and-repeat: nothing is taught, and there is no goal file. The target
is a geometric relation between two things the camera measures at the same
instant --

    the stem tip  msg["T_cam_stem_tip"]        from the plate runner
    the hole      msg["fixture"]["T_cam_obj"]  from the fixture runner

-- which the two runners deliberately publish in matching axes: seated, the two
frames are EQUAL and the tip lies 17.00 mm down the hole's axis. So "placed" is
one SE(3) condition, and matching the full rotation (not just the axis) is what
lines the stem's fins up with the pocket.

Because both frames come from the same camera at the same instant, their
relative pose is independent of where the camera actually is -- so, as with the
taught pre-grasp, the hand-eye in hand_cam_mount.py shapes the PATH and not the
convergence point.

Four phases:
    HOVER    PBVS, full 6-DoF authority, to --hover above the mouth with the
             axes aligned. Gated on lateral, rotation AND standoff distance.
             This is the ONLY phase with undamped gain -- see the note on the
             constants about why the descent is damped.
    DESCEND  a depth ramp at --descend-vel down the HOLE's axis (not the
             world vertical: the hole leans 3 deg), with lateral and
             rotational authority damped at the STEM TIP. The ramp is clamped
             to stay within --descend-lead of where the stem actually is, so a
             blocked stem stops the goal instead of being pushed.
    MOUTH    stops --mouth-depth above the lip and holds station until the
             lateral error and the tilt have both been inside a TIGHT gate
             continuously for --settle. Nothing used to re-check alignment
             between the hover and the lip, and that is what put one plate of
             five on the rim. A jam lifts back here and tries again.
    RELEASE  open the jaws at --insert-depth, then back off along the same
             axis. Full seating is 17.0 mm; the default stops at 8.

Usage:
    python teleop/tibial_base_plate_pick_place_VS.py --debug --hold
    python teleop/tibial_base_plate_pick_place_VS.py --debug --stop-at-hover
"""

import argparse
import datetime
import json
import sys
import threading
import time
import zmq
import cv2
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R

import mink
import mujoco

# Path resolution to the Mujoco_VS root workspace
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from teleop.make_g1_dex1_urdf import Q_CLOSED, Q_OPEN, jaw_gap_mm
from teleop import goals
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
from config_vs import get_pbvs_gain, adjoint_se3
# NOT config_vs.T_TCP_CAM. That is the old wrist bracket, where the camera sat
# 47 mm BEHIND the pinch point looking forward along the gripper. This plate rig
# has the camera 240 mm out in front on the neck mount, looking BACK at the jaws
# -- the two optical axes are 98 deg apart. Servoing on the old value does not
# just drift: "advance along the optical axis" maps to a TCP motion with a
# component pointing the other way, so the arm walks away from the goal instead
# of reaching it (measured: 61 mm error grows to 843 mm in 20 s).
# The pose is CAD intent, measured off the mount's STL, plus the 8.75 mm step
# from the housing centreline to the imager (hand_cam_mount.SENSOR_DX, confirmed
# on the rig 2026-11-17). That is enough here: the hand-eye only shapes the PATH,
# because the fixed point is where the camera sees T_cam_obj_star, which is
# calibration-free by construction.
#
# The SENSOR OFFSET DOES NOT GO IN THE GOAL. data/teach/pregrasp_goal_tibial_plate
# .json is measured in the sensor's own frame and compared against live frames
# from that same sensor, so this correction cancels out of the error and would
# only corrupt it. It belongs here, in the camera-twist-to-arm-motion mapping,
# and nowhere else.
from teleop.hand_cam_mount import T_tcp_cam
T_TCP_CAM = T_tcp_cam()

# Which taught pre-grasp this runner drives to. A constant, not a flag: the
# standoff and trim numbers below are object-specific, so being able to point
# the script at another object's goal would only ever be a bug.
OBJECT = "tibial_plate"

XML = ROOT / "sim" / "g1_dex1_teleop.xml"
TEACH_DIR = ROOT / "data" / "teach"
GOAL_FILE = goals.goal_path(OBJECT)
DEBUG_DIR = ROOT / "data" / "debug_vs"
TRIAL_DIR = ROOT / "data" / "trials"

EMA_ALPHA = 0.35
# Convergence is judged on the GRASP, not on err_norm_mm. err_norm is the
# translation of the camera-frame error transform, i.e. how far the CAMERA has
# to move -- and because the plate sits ~130 mm away, a rotation error shows up
# in it multiplied by that range. Measured over 1020 settled frames on
# 2026-11-21: err_norm median 4.19 mm, of which rot x range accounts for
# 2.20 mm, while the actual grasp position error was 3.26 mm.
#
# Gating on err_norm < 1 mm therefore demanded better than ~0.4 deg of
# rotation, which the tracker does not deliver: only 2.7% of settled frames
# met it. Across five INSERT episodes it fired on three, after a mean of
# 25.7 s of waiting, and the other two never converged at all -- the operator
# stopped them. The hand was not still hunting by then; it had been within a
# few mm for half a minute waiting for a scalar to dip.
#
# These are the quantities that decide whether the grasp works, the same ones
# view_camera_tibial_plate.py reports. The jaws leave 9.05 mm per side on the
# squared grasp, so 4 mm of position error is a sound grip, not a marginal
# one. On the same five episodes this fires after a mean of 5.5 s.
CONVERGENCE_POS_M = 0.004      # hypot(lateral, along-approach) at the grasp
CONVERGENCE_ROT_DEG = 2.0      # ...and the gripper actually pointing at it
# Nothing gates on this any more; kept only so old telemetry stays readable
# against the same name. --stop-at-standoff uses --standoff-tol.
CONVERGENCE_THRESHOLD = 0.001
# An INSERT that cannot satisfy that should say so, not hunt until someone
# notices. Two of the five episodes above ran until the operator intervened.
INSERT_TIMEOUT_S = 20.0
POSE_TIMEOUT = 0.15            # s without a valid pose before the twist is zeroed
                               # (VISUAL_SERVOING.md / REAL_ROBOT_PLAN.md section 5)
GRIPPER_STALE_S = 0.5          # ignore rt/dex1 state older than this

# --- Phase 2: standoff then insert -------------------------------------------
# ##### CARRIED OVER FROM THE CUBE -- partly checked against the plate #####
# Re-derive these with `python view_camera_tibial_plate.py`, which measures the
# real mesh at the taught goal. Against the goal taught 2026-11-03 it says:
#
#   standoff AXIS  OK as it stands. standoff_goal() backs off along the object's
#     +Y, and the plate's +Y sits 2.4 deg off the gripper approach -- as close as
#     the cube's 2.0 deg, because the taught grasp comes in across the tray. No
#     change needed, despite the two objects' CAD frames being unrelated.
#   STANDOFF_M     OK. The plate's near face sits at -10.5 mm, so the open jaws
#     overlap it by 37.7 mm; +20 mm of margin gives 0.058 against the 0.060 here.
#   LATERAL_M      NOT NEEDED, now 0. The plate's centre sits 0.7 mm off the TCP
#     approach axis, against 2.4 mm for the cube -- there is nothing to correct.
#   VERTICAL_M     NOT NEEDED, now 0. The cube's -6 mm bought palm-to-table
#     clearance at a grasp 1.1 mm off the table; the plate's tray top sits above
#     ~39 mm of stem down in the fixture, so the grasp is far higher. Inferred,
#     not measured -- if the palm touches, this is the first thing to put back.
#
# The LATERAL GATE IS GONE (was GATE_LAT_M / RETREAT_LAT_M, 10 / 15 mm). The
# insertion is now gated on rotation alone, so nothing bounds the lateral error
# at the moment it commits, and the jaws leave only 8.9 mm per side on the
# plate's 72.3 mm grip. Deliberate, so a first run is not blocked by a gate
# whose numbers are untested; the lateral error is still measured, printed every
# 200 ms and logged, so it can be read back and the gate set from real data.
#
# All of those are read through T_TCP_CAM, which is now the neck mount's CAD
# geometry (teleop/hand_cam_mount.py), not a calibration. Run with
# --stop-at-standoff and look, first.
#
# Measured on sim/g1_dex1_teleop.xml against data/teach/pregrasp_goal_cube.json:
#   open jaws reach +27.2 mm past the TCP, the cube's near face sits at -5.1 mm,
#   so the jaws overlap the cube by 32.3 mm at the grasp. Backing off by that
#   plus 20 mm clears the cube entirely and leaves ~24 mm of margin.
# The cube's +Y (green) axis is 2.0 deg from the gripper approach axis, so
# backing off along it IS backing off along the approach.
# MEASURED on the real gripper, not inherited (view_pick_standoff.py prints the
# working): at Q_OPEN the jaw tips reach +39.8 mm past the TCP along the
# approach, and the plate at the taught grasp spans -5.4 .. +45.4 mm on that
# same axis. The two therefore OVERLAP BY 45.2 mm -- the jaws are wrapped
# around the plate, which is the point of a grasp and also why the hand cannot
# simply fly to it from an arbitrary direction.
#
# Backing off 45.2 mm puts the jaw tips level with the plate's near face. 50 mm
# leaves ~5 mm beyond that on the approach axis alone; the vertical offset
# below supplies the rest, and the MEASURED gap from the plate to the nearest
# jaw surface at the standoff is 22.4 mm (the mount is 88.7 mm clear).
STANDOFF_M = 0.050
# ...and up, along the plate's +Z (out of the tray), applied to the STANDOFF
# ONLY -- it is a staging offset, not a trim of the grasp (that is --vertical).
# The hand stages above and behind, then takes one straight line in.
#
# 25 mm is safe here because the jaws are tall: they span Z -31 .. +31 mm while
# the tray is thin. The moment that decides it is not the standoff but when the
# jaw tips first reach the plate's near face, by which point the straight line
# has given part of the lift back: the tray is then at Z -20.0 mm, still
# 11.0 mm clear of the jaws' lower edge. Past about 30 mm of up, or under
# ~50 mm of standoff, that margin goes and the tray has to be lifted through
# the jaw opening instead. view_pick_standoff.py re-derives all of this.
STANDOFF_UP_M = 0.025
STANDOFF_TOL_M = 0.006        # how close counts as "at the standoff"
# Sideways and vertical trim of the grasp, along the object's +X and +Z. Both 0
# for the plate: it is already centred on the approach axis and its grasp is
# well clear of the table, so there is nothing to correct. The knobs remain, so
# a trim can be dialled in with --lateral / --vertical without a code change.
LATERAL_M = 0.0
VERTICAL_M = 0.0
GATE_ROT_DEG = 10.0            # rotation alignment needed to enter the insertion
RETREAT_ROT_DEG = 15.0         # ...and the rotation error that abandons it
# Worst clearance along the insertion was measured for the cube with a lateral
# gate in place; with that gate removed there is no equivalent bound, which is
# why --stop-at-standoff exists and why the lateral reading is still printed.
STANDOFF_TIMEOUT_S = 15.0      # give up aligning rather than grind forever
# --- what the three "give up" limits actually measure ------------------------
# STANDOFF_TIMEOUT_S, INSERT_TIMEOUT_S and PLACE_TIMEOUT_S used to be wall-clock
# time since the phase began. The 2026-11-27 14:52 pick showed what is wrong
# with that: it was cut off at 15 s, 80 mm from the standoff and closing at
# 29 mm/s. Of those 15 s the tracker had been silent for 5.4 (two 2.7 s pauses,
# the servo correctly holding still through both), and the arm had started
# fully straight, so the first second moved the hand 3 mm. Replayed on the IK
# model with no pauses it reaches the standoff in 6.6 s.
#
# So a limit now counts only time spent servoing on a live pose, and it can
# only fire once the error has also stopped improving. An arm that is still
# closing is never cut off; one that is stuck still gets told so after the same
# 15-20 s it always did. PHASE_HARD_CAP_S is wall-clock and unconditional, so
# nothing can run on indefinitely.
PROGRESS_MIN_M = 0.003         # "improving" = the error got at least this much better
PROGRESS_WINDOW_S = 5.0        # ...within this much live servo time
PHASE_HARD_CAP_S = 60.0
# Rotation counts as progress too: far out the hand turns before it travels
# (that 14:52 pick took 9 deg off in its first second and 3 mm). A radian is
# worth the camera-to-plate range, which is what it costs the camera to swing.
PROGRESS_ROT_M_PER_RAD = 0.13
V_MAX = 0.04  # 4 cm/s for safe debugging
W_MAX = 0.25  # rad/s

# --- PLACE: the stem into the fixture's hole ---------------------------------
# Nothing below is tuned; it is the two trackers' own published geometry.
#
#   msg["T_cam_stem_tip"]          (fp_realsense_tibial_plate.py)
#       origin   the centre of the stem's flat bottom face, 39.0 mm below the
#                tray's rim top
#       +Z       up the stem's axis into the plate (it leans 3.000 deg off the
#                tray's Z, top towards +Y)
#       +X       across the fins
#   msg["fixture"]["T_cam_obj"]    (fp_realsense_tibial_fixture.py)
#       origin   on the hole's axis where it meets the block's top face
#       +Z       out of the hole -- INSERT ALONG -Z. The axis leans the same
#                3.000 deg, so "straight down" is NOT the world vertical:
#                going down the world Z would drift ~0.9 mm across the 17 mm.
#       +X       across the fins
#
# Seated, the two frames have EQUAL AXES and the tip lies SEATED_DEPTH_M down
# the hole's axis. That is the whole specification of a successful place.
SEATED_DEPTH_M = 0.017
# The stem is 7.500 mm in radius and the round end of the pocket 8.000, so the
# radial clearance is 0.500 mm -- less than this loop will hold on vision alone.
# PLACE_GATE_LAT_M is therefore WIDER THAN THE HOLE on purpose: the insertion
# leans on the pocket's lead-in and on the jaws giving a little, and the gate is
# only there to stop a grossly misaimed descent. The real lateral error is
# printed every 200 ms and logged on every frame; set this from what the rig
# actually shows, exactly as the pick side's missing lateral gate is meant to be
# set. --stop-at-hover exists to read that number without committing.
STEM_RADIUS_MM, HOLE_RADIUS_MM = 7.500, 8.000

HOVER_M = 0.040                # where the stem tip waits above the mouth
INSERT_DEPTH_M = 0.008         # how far in before letting go (seated is 17.0)
DESCEND_VEL = 0.006            # m/s the depth goal walks down the hole's axis
DESCEND_V_MAX = 0.012          # m/s cap while descending (V_MAX is for the pick)
DESCEND_LEAD_M = 0.003         # how far the goal may run ahead of the real stem
PLACE_GATE_LAT_M = 0.0020      # see above: wider than the 0.5 mm clearance
PLACE_GATE_ROT_DEG = 3.0       # axes together: tilt AND spin about the axis
PLACE_GATE_AXIAL_M = 0.004     # ...and actually BE at the hover height
# Back to 6 mm after the 2026-11-19 14:50 run. It was briefly 3 mm, which was
# a mistake: the hover re-entry gate is PLACE_GATE_LAT_M (2 mm), so a 3 mm
# retreat gate left ONE MILLIMETRE of hysteresis around an oscillation that
# still peaks near 2 mm. The run chattered -- six DESCEND -> HOVER retreats in
# nine seconds, every one of them at 3.01-3.29 mm lateral, the arm climbing 20-40
# mm each time before coming back down. The retreat gate is there to catch gross
# misaiming; precision at the lip is the MOUTH phase's job now, so this wants to
# sit well OUTSIDE the oscillation envelope, not inside it.
PLACE_RETREAT_LAT_M = 0.006
PLACE_RETREAT_ROT_DEG = 8.0
# ...and whatever it is set to, it must be exceeded CONTINUOUSLY for this long.
# A single frame poking through the gate is the oscillation, not a lost plate.
RETREAT_DWELL_S = 0.3

# --- why the descent is damped, from 5 real runs (2026-11-19) ----------------
# Measured in data/debug_vs/vs_telemetry_20261119_*.jsonl: the stem's SIGNED
# offset in the hole's frame, averaged in 10 mm depth bands on the way down, ran
#   ep4   -2.60  +2.46  -1.62  +1.61  -0.36  -1.35 mm
# and every other run did the same thing -- the sign flips band to band and the
# amplitude decays. That is an UNDER-DAMPED LOOP, not drift and not a biased
# pose estimate: a viewpoint-dependent bias would lean the same way in all five
# runs, and the net excursions were -0.12, -0.32, +1.56, -1.30, +2.33 mm, mixed.
# Resolved at the stem tip, the commanded lateral speed was 4-8 mm/s against
# 5 mm/s of descent, so the tip was travelling at roughly 45 degrees to the hole
# for most of the descent -- about half of it from the camera's translation and
# half from its rotation through the ~140 mm lever arm to the tip.
#
# The one jam of the five was that oscillation caught at a bad phase: it reached
# the lip at 2.57 mm lateral and 3.22 deg of tilt, where the four that went in
# arrived at 0.17-0.76 mm and 0.97-2.10 deg. Nothing re-checked alignment
# between the hover and the lip.
#
# So: damp the whole descent rather than just the engaged part, and stop just
# above the mouth until the oscillation has actually decayed.
#
# NOT the cause, checked in the same data: the arm tracks what it is told.
# Commanded camera travel vs the hole's measured travel came to 0.85-0.95 on the
# four good runs, which is the 183 Hz loop against the 200 Hz core.dt it assumes
# (183/200 = 0.915), not gravity. The jammed run reads 0.58 because the stem was
# physically stopped -- the ratio detects the jam rather than explaining it.
DESCEND_LAT_GAIN = 0.40        # sideways authority at the tip while descending
DESCEND_ROT_GAIN = 0.35        # ...and rotational
ENGAGE_MARGIN_M = 0.002        # within 2 mm of the mouth, treat as engaged
ENGAGE_LAT_GAIN = 0.25         # ...and damp sideways correction further
ENGAGE_ROT_GAIN = 0.18         # ...and rotation further

# --- the stop just above the mouth -------------------------------------------
# The descent pauses here, holds station, and does not commit until the lateral
# error and the tilt have BOTH been inside the gate continuously for SETTLE_S.
# This is what the four good runs got by luck and the fifth did not.
MOUTH_DEPTH_M = 0.003          # stop with the tip 3 mm above the mouth
# 1.0 mm was unreachable: in the 15:57 run the lateral error spent only 10%
# and 29% of the two mouth holds under it, and the longest continuous stretch
# inside both gates was 0.80 and 0.79 s against a 0.80 s requirement -- it
# missed by a hundredth of a second, sat there 8 s, and flew back to the hover.
# The error has a run-constant component (mean offset x -1.35, y +0.77 mm in
# BOTH holds of that run) that the loop does not remove, so the gate has to sit
# above it or it can only ever time out.
MOUTH_GATE_LAT_M = 0.0015
MOUTH_GATE_TILT_DEG = 1.5      # the good runs were all under 2.1 deg here
SETTLE_S = 0.6                 # held continuously, so a passing swing cannot pass
SETTLE_TIMEOUT_S = 8.0         # not settling -> back to the hover and re-aim
JAM_RETRIES = 2                # a jam lifts back to the mouth and re-settles
RETRY_NUDGE_M = 0.0004         # ...with a small lateral nudge, turned 120 deg
                               # each time, in case the estimate is the thing
                               # that is off rather than the arm
# The phases that run the servo against the hole. RELEASE and RETREAT do not:
# the plate has left the jaws by then and the goal means nothing.
PLACE_ACTIVE = ("HOVER", "MOUTH", "DESCEND")
PLACE_TIMEOUT_S = 20.0         # give up hovering rather than hunt forever
INSERT_REACHED_M = 0.0005      # "at --insert-depth" to within half a mm
JAM_TIMEOUT_S = 4.0            # depth stopped advancing this long -> jammed
JAM_PROGRESS_M = 0.001         # ...where "advancing" means at least this much
# A stem that stops going in but is already MIN_RELEASE_DEPTH_M down is not a
# failure: the operator's requirement is "some insertion, then let go", and the
# alternative -- aborting with the plate still gripped and the stem in the hole
# -- leaves them teleoping out of a hole. Shallower than this and it really has
# jammed on the lip, so the arm stops instead and keeps hold of the plate.
MIN_RELEASE_DEPTH_M = 0.004
RELEASE_WAIT_S = 0.8           # let the jaws actually open before moving
PLACE_RETREAT_M = 0.080        # back off this far after releasing
RETREAT_VEL = 0.030            # m/s
RETREAT_TIMEOUT_S = 8.0
STEM_SLIP_MM = 6.0             # plate moved this much in the jaws -> abort
STEM_ALPHA = 0.05              # slow EMA: the stem tip should not be moving
PLACE_OPEN_WARN_MM = 80.0      # jaws wider than this: probably holding nothing
# The jaws read ~91 mm fully open and 1.1 mm shut on nothing (jaw_gap_mm =
# 50.1 - 2000 q); the plate is 72.2 mm across them, so the jaws only actually
# HOLD it in a narrow band just under that.
#
# This band was first set to (60, 84) and that was wrong, in a way worth
# recording. The operator's close sequence is 100 -> 85 -> 82 -> 80 percent,
# which is 91.4 -> 77.9 -> 75.2 -> 73.4 mm. 77.9 mm is nowhere near touching a
# 72.2 mm plate, but it sat inside (60, 84): the step to 85% latched the
# plate's 150 g into the gravity model, the feed-forward torque jumped about
# 0.5 Nm at the shoulder in one cycle, and THE ARM LIFTED. That is the "hand
# moves up when I command the gripper" the operator reported.
#
# So the band now means what it says -- the jaws closed onto something the
# size of the plate -- and it is not enough on its own: the gap must also have
# STOPPED MOVING, which is what distinguishes jaws resting on the plate from
# jaws sweeping past that width on their way shut.
PLATE_GRIP_GAP_MM = (67.0, 76.0)
GRIP_SETTLED_MM = 0.6          # gap must move less than this while settling
GRIP_DEBOUNCE_S = 0.3          # hold the verdict this long before acting on it
# ...and no matter what changes the gravity model, the torque that reaches the
# motors slews rather than steps. 150 g appearing in one cycle is a jolt
# whatever triggered it.
FF_SLEW_NM_PER_S = 2.0

# --- closing on the plate once the pre-grasp is reached ----------------------
# The place phase opens the jaws by itself at the insertion depth; the pick had
# no equivalent, so the operator drove the gripper from a second script. This
# closes it here instead, on convergence, with the arm held still.
#
# The target is a JAW GAP, not a percentage, on purpose. The operator's script
# calls 100% 5.40 rad while this repo's DEX1_OPEN is 5.32, so "80%" means two
# different openings depending on who is asked -- about 1.3 mm of gap apart. A
# gap in mm is the same number on both sides. 73.4 mm is what their 80% gives,
# and the plate is 72.2 mm across the jaws.
#
# No ramp is written here: Dex1Gripper._loop already slews the command at
# DEX1_SPEED = 3.0 rad/s, which is the same rate their script uses, so one
# command IS a smooth close.
GRASP_GAP_MM = 73.4
# "Gripped" is NOT "the jaws reached GRASP_GAP_MM". It was, to within 1.5 mm,
# and on 2026-11-27 three picks in a row closed onto the plate, stopped at
# 75.2, 75.2 and 75.4 mm -- on the plate, which is what stopped them -- missed
# that window by 0.3-0.5 mm, waited out the full 5 s and reported a failure
# with the plate held. The jaws stop where the plate is, not where they were
# sent. So gripped now means what follow_grip() already takes it to mean for
# the gravity model: stopped inside PLATE_GRIP_GAP_MM, for GRIP_DEBOUNCE_S.
GRASP_TIMEOUT_S = 5.0          # the jaws stalling early is a result, not a hang

# --- damping the endgame of both VS phases -----------------------------------
# config_vs.get_pbvs_gain RAISES the gain as the error falls: 1.2 far out, then
# 1.8, 2.4, and 3.0 inside 16 mm. For a loop with no delay that is sensible.
# This loop has ~230 ms of it (95 ms camera-to-control, measured over 1240
# frames, plus the EMA), and 3.0 x 0.23 = 0.69 rad of loop gain x delay is
# well into ringing -- the same number that explained the place descent.
#
# It shows in the pick exactly as it did there. Measured over three runs on
# 2026-11-20, once inside 12 mm of the pre-grasp the error stops decaying and
# bounces: 11.9 10.2 8.7 2.2 7.9 9.9 9.5 4.6 5.6 4.9 3.2 mm, with the
# along-approach component flipping sign throughout. The hand spent 61-100% of
# each INSERT hunting between 2 and 10 mm -- 25 s of it in one run. That is the
# "too much movement at the pre-grasp", and the standoff could never fix it,
# because the standoff decides where the approach STARTS, not how it ends.
#
# So: full authority while there is distance to cover, damped once close. The
# scale is the same 0.40 the place descent uses, giving 3.0 x 0.40 = 1.2 /s and
# 0.28 rad against the delay.
VS_NEAR_M = 0.030              # "close" -- inside this the twist is scaled
VS_NEAR_GAIN = 0.40
# ...and convergence must HOLD. A loop that bounces between 2 and 10 mm crosses
# 1 mm on the way past, and an instantaneous test calls that converged.
CONVERGE_HOLD_S = 0.3

KEY_HELP = """
=============================================================================
Keys -- the TERMINAL needs keyboard focus:
    w / s    TCP forward / back           robot +x / -x   (pelvis frame)
    a / d    TCP left / right             robot +y / -y
    q / e    TCP up / down                robot +z / -z
    z / x    turn gripper about vertical  counter-clockwise / clockwise
    u / o    turn gripper about vertical  (same as z / x)
    i / k    tilt gripper tip up / down   
    j / l    roll gripper about its axis  
    [ / ]    halve / double speed         v / b   open / close gripper
    h        re-anchor target on TCP      r       record pose      p   print pose
    m        MARK trial start (saves hand + plate pose before you press y)

    y        START PICK  -- VS to the taught pre-grasp, then grip with 'b'
    f        START PLACE -- VS the held stem into the fixture's hole, release
    t        STOP whichever servo is running (back to Teleop)
    esc      QUIT completely

    The run is: teleop roughly over the plate -> 'y' -> 'b' to grip -> teleop
    roughly over the fixture -> 'f'. Both servos always hand back to teleop.
=============================================================================
"""

TORSO_BODIES = ["pelvis", "waist_yaw_link", "waist_roll_link", "torso_link", "head_link"]
LEG_BODIES = [f"{s}_{b}" for s in ("left", "right") for b in ("hip_pitch_link", "hip_roll_link", "hip_yaw_link", "knee_link")]
MIRROR = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
GRIP_OPEN, GRIP_CLOSED = Q_OPEN + 0.0005, Q_CLOSED - 0.0005
MOTION_KEYS = {"w": (0, +1), "s": (0, -1), "a": (1, +1), "d": (1, -1), "q": (2, +1), "e": (2, -1),
               "z": (3, +1), "x": (3, -1), "u": (3, +1), "o": (3, -1),
               "i": (4, -1), "k": (4, +1), "j": (5, -1), "l": (5, +1)}
MAX_TILT = np.deg2rad(89.5)
LIMIT_WARN = 0.2                                              
R_MJ2CV = np.diag([1.0, -1.0, -1.0])
TRACK_WARN, TRACK_ABORT, TRACK_ABORT_S = 0.25, 0.5, 0.5

# --- the elbow against the torso (2026-11-27 14:54 place) ---------------------
# The hole was well inside reach (464 mm from the shoulder). The IK took the
# hand to it by rolling the shoulder inwards, and the UPPER ARM met the torso
# 6.1 s in. The IK never knew: its collision pairs were the forearm, wrist and
# gripper against the torso and legs, and the upper arm was in neither list.
# What followed, from the telemetry:
#
#     shoulder roll   fell 12 deg behind its command  = ~20 Nm into the torso
#     shoulder pitch  wound up to 9.4 deg             = ~16 Nm
#     14.8 s          the pitch let go: the hand dropped 39 mm in 0.4 s, at up
#                     to 187 mm/s against a 40 mm/s cap
#
# Replayed on the IK model the upper arm ends 35 mm INSIDE the torso -- and
# 34 mm with the posture task as it was before 2026-11-27, so posture tracking
# is not what caused it. With the upper arm in the collision check the same
# place finishes in the same time (hover 5.8 s, inserted 15.0 s) with the arm
# held off the body, as do the other seven picks and places of that session,
# with no IK failures. A pick that SUCCEEDED the same afternoon had passed
# 3.6 mm from the torso, so this was a matter of time.
#
# 20 mm rather than the hand's 5: the real arm sits 1-3 deg off its command at
# the shoulder, which is up to 10 mm at the elbow. A pose that STARTS inside
# the margin is not pushed out -- mink only forbids getting closer -- so this
# cannot jolt an arm that is already resting near the body.
UPPER_ARM_CLEAR_M = 0.020

# ...and nothing reacted to a joint held 12 deg from its command for 14 s. The
# only guard was TRACK_ABORT at 0.5 rad, which is 28.6 deg, and its response
# was to leave the loop -- which in debug mode stops the motor commands and
# drops the arm. So: a joint that stays this far from its command is pushing on
# something. Stop servoing, move the COMMAND back onto the arm (the same
# re-sync start-up does, so the push is released and the arm is held where it
# is), and hand back to teleop. Normal tracking here is 1-3 deg with gravity
# compensation on; without it the arm droops 6-7 deg by itself, hence the
# second number. TRACK_ABORT now does the same thing instead of exiting.
PUSH_LIMIT_DEG = 6.0
PUSH_LIMIT_NO_FF_DEG = 12.0
PUSH_HOLD_S = 0.5
# The first three times the guard fired on the robot (2026-11-27 15:53) it was
# not the arm against the body at all. Each time it was the WRIST YAW being
# driven towards the model's limit of -92.5 deg and the real joint not going:
#
#     commanded  -91.0   -92.5   -92.3 deg
#     measured   -82.2   -83.9   -85.6 deg   (never below -77 in any earlier log)
#
# The real joint runs out of travel 7-10 deg before the model says it should.
# Stopping was right; saying "pressing on its own body" was not, and it sends
# the operator looking for a contact that is not there. So a joint that will
# not follow AND sits this close to the limit it is being driven towards is
# reported as what it is. (In the elbow-against-torso case the stalled joint
# was 84 deg from its limit, so the two do not get confused.)
END_STOP_NEAR_DEG = 15.0


def at_end_stop(q_meas, q_cmd, lo, hi):
    """
    Is a joint that is not following its command sitting at the end of its
    travel? Returns (verdict, the limit it is being driven towards), in rad.
    """
    limit = hi if q_cmd > q_meas else lo
    return bool(abs(limit - q_meas) <= np.radians(END_STOP_NEAR_DEG)), float(limit)

# --- the control loop's own rate ---------------------------------------------
# servo_step integrates core.dt per CYCLE, so the hand moves at (real rate /
# --rate) of the speed it was asked for, and the place descent ramp slows the
# same way. Over every run with a battery record: charging, 157-173 cycles/s;
# on battery, 95-107 -- with 40% of the time in cycles of 15-40 ms and the
# tracker at half its pose rate as well. The descent set to 6 mm/s ran at
# 3.5 mm/s plugged in and 1.9 mm/s on battery. Both "slow and jerky" sessions
# on record (2026-11-21, 2026-11-27 afternoon) were on battery, so say so
# while it is happening.
LOOP_WARN_FRACTION = 0.70      # of --rate: 140 cycles/s at the default 200


def on_battery(root="/sys/class/power_supply"):
    """True / False / None (cannot tell): is this machine running off its battery?"""
    try:
        states = []
        for p in Path(root).glob("*"):
            if (p / "type").read_text().strip() != "Battery":
                continue
            scope = p / "scope"                 # "Device" = a mouse or headset
            if scope.exists() and scope.read_text().strip() == "Device":
                continue
            states.append((p / "status").read_text().strip())
        return any(s == "Discharging" for s in states) if states else None
    except OSError:
        return None


MOTOR_KP = [150,150,150,200,40,40, 150,150,150,200,40,40, 250,250,250,
            100,100,40,40,20,20,20, 100,100,40,40,20,20,20]
MOTOR_KD = [2,2,2,4,2,2, 2,2,2,4,2,2, 5,5,5,
            5,5,2,2,2,2,2, 5,5,2,2,2,2,2]

def release_mode():
    try:
        msc = MotionSwitcherClient()
        msc.SetTimeout(5.0)
        msc.Init()
        status, result = msc.CheckMode()
        tries = 0
        while result and result.get("name"):
            msc.ReleaseMode()
            status, result = msc.CheckMode()
            time.sleep(1.0)
            tries += 1
            if tries > 5: break
        print("[mode] low-level enabled (motion service released)")
    except Exception as e:
        print(f"[mode] switcher unreachable ({e}); assuming already low-level")

class UnifiedBody:
    def __init__(self, mode="debug"):
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber

        self.mode = mode
        topic = "rt/lowcmd" if mode == "debug" else "rt/arm_sdk"
        self.crc = CRC()
        self.pub = ChannelPublisher(topic, LowCmd_)
        self.pub.Init()
        self._st = None
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self._cb, 10)
        self.cmd = unitree_hg_msg_dds__LowCmd_()
        self.cmd.mode_pr = 0
        
        for i in range(29):
            self.cmd.motor_cmd[i].mode = 1
            self.cmd.motor_cmd[i].kp = float(MOTOR_KP[i])
            self.cmd.motor_cmd[i].kd = float(MOTOR_KD[i])
            self.cmd.motor_cmd[i].dq = 0.0
            self.cmd.motor_cmd[i].tau = 0.0

    def _cb(self, m):
        self._st = m

    def read(self, timeout=5.0):
        t0 = time.time()
        while self._st is None and time.time() - t0 < timeout: 
            time.sleep(0.02)
        if self._st is None: 
            return None, None
        q = np.array([self._st.motor_state[i].q for i in range(29)], dtype=np.float64)
        return q, int(self._st.mode_machine)

    def send(self, q29, dq29=None, tau29=None):
        # tau is a FEED-FORWARD torque added to the joint's PD output. It is
        # written every cycle, and explicitly zeroed when none is supplied, so
        # a stale torque can never be left latched on a motor.
        for i in range(29):
            self.cmd.motor_cmd[i].q = float(q29[i])
            self.cmd.motor_cmd[i].dq = float(dq29[i]) if dq29 is not None else 0.0
            self.cmd.motor_cmd[i].tau = float(tau29[i]) if tau29 is not None else 0.0
        if self.mode == "motion":
            self.cmd.motor_cmd[29].q = 1.0  
        self.cmd.crc = self.crc.Crc(self.cmd)
        self.pub.Write(self.cmd)

    def release(self):
        if self.mode != "motion": return
        for weight in np.linspace(1.0, 0.0, num=101):
            self.cmd.motor_cmd[29].q = float(weight)
            self.cmd.crc = self.crc.Crc(self.cmd)
            self.pub.Write(self.cmd)
            time.sleep(0.02)

    def close(self):
        self.pub.Close()

def arm_joint_names(side):
    return [f"{side}_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw",
                                          "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]

def rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

def rot_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

def axis_angle(axis, angle):
    quat, mat = np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(quat, np.asarray(axis, float), float(angle))
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)

def rotvec(R_mat):
    quat, vec = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(quat, np.asarray(R_mat, float).flatten())
    if quat[0] < 0: quat = -quat
    mujoco.mju_quat2Vel(vec, quat, 1.0)
    return vec

def orthonormal(R_mat):
    quat, mat = np.zeros(4), np.zeros(9)
    mujoco.mju_mat2Quat(quat, np.asarray(R_mat, float).flatten())
    mujoco.mju_normalize4(quat)
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)

def tilted(R_mat, delta):
    approach = R_mat[:, 0]
    tilt = np.arcsin(np.clip(-approach[2], -1.0, 1.0))
    delta = float(np.clip(tilt + delta, -MAX_TILT, MAX_TILT) - tilt)
    across = np.cross([0.0, 0.0, 1.0], approach)
    n = np.linalg.norm(across)
    across = across / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])
    return axis_angle(across, delta) @ R_mat

def gripper_angles(R_mat):
    approach, jaw = R_mat[:, 0], R_mat[:, 1]
    return (float(np.degrees(np.arcsin(np.clip(-approach[2], -1.0, 1.0)))),
            float(np.degrees(np.arctan2(approach[1], approach[0]))),
            float(np.degrees(np.arcsin(np.clip(jaw[2], -1.0, 1.0)))))

def collidable(model, geoms):
    return [g for g in geoms if model.geom_contype[g] or model.geom_conaffinity[g]]

def subtree_geoms(model, root_name):
    root = model.body(root_name).id
    out = []
    for g in range(model.ngeom):
        b = model.geom_bodyid[g]
        while b not in (0, root): b = model.body_parentid[b]
        if b == root: out.append(g)
    return collidable(model, out)

def body_geoms(model, body_names):
    ids = {model.body(n).id for n in body_names}
    return collidable(model, [g for g in range(model.ngeom) if model.geom_bodyid[g] in ids])

def pose(xpos, xmat):
    T = np.eye(4)
    T[:3, :3] = np.asarray(xmat).reshape(3, 3)
    T[:3, 3] = xpos
    return T

class TeleopCore:
    def __init__(self, xml=XML, arm="right", rate_hz=200.0, lin_speed=0.03, ang_speed_deg=20.0, step_lin=0.005,
                 step_ang_deg=2.0, hold_delay=0.30, leash_lin=0.04, leash_ang_deg=15.0, max_joint_vel=1.5,
                 virtual_scene=True, upper_arm_clear=UPPER_ARM_CLEAR_M):
        m = self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.arm, self.arm_joints = arm, arm_joint_names(arm)
        self.tcp_site = f"{arm}_tcp"
        self.virtual_scene = virtual_scene
        self.cfg = mink.Configuration(m)
        self.cfg.update_from_keyframe("home")
        if arm == "left" and virtual_scene:
            qpos = self.cfg.q.copy()
            right = [m.jnt_qposadr[m.joint(j).id] for j in arm_joint_names("right")]
            left = [m.jnt_qposadr[m.joint(j).id] for j in arm_joint_names("left")]
            qpos[left], qpos[right] = MIRROR * qpos[right], MIRROR * qpos[left]
            self.cfg.update(qpos)
        self.data = self.cfg.data
        self.data_measured = mujoco.MjData(m)
        self.dt = 1.0 / rate_hz
        self.lin_speed, self.ang_speed = lin_speed, np.deg2rad(ang_speed_deg)
        self.step_lin, self.step_ang = step_lin, np.deg2rad(step_ang_deg)
        self.hold_delay = hold_delay
        self.leash_lin, self.leash_ang = leash_lin, np.deg2rad(leash_ang_deg)
        self.speed_scale = 1.0

        from teleop.g1_real import BODY_JOINTS
        self.body_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in BODY_JOINTS])
        self.body_is_arm = np.array([j in self.arm_joints for j in BODY_JOINTS])
        self.arm_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in self.arm_joints])
        self.arm_range = np.array([m.jnt_range[m.joint(j).id] for j in self.arm_joints])
        self.finger_qadr = [m.jnt_qposadr[m.joint(f"{arm}_dex1_finger_joint_{k}").id] for k in (1, 2)]
        arm_dofs = {int(m.jnt_dofadr[m.joint(j).id]) for j in self.arm_joints}

        self.tcp_task = mink.FrameTask(self.tcp_site, "site", position_cost=1.0, orientation_cost=0.5, lm_damping=1e-2)
        self.posture = mink.PostureTask(m, cost=1e-3)
        self.posture.set_target_from_configuration(self.cfg)
        self.constraints = [mink.DofFreezingTask(m, dof_indices=[i for i in range(m.nv) if i not in arm_dofs])]

        self.hand_geoms = subtree_geoms(m, f"{arm}_elbow_link")
        self.robot_geoms = body_geoms(m, TORSO_BODIES + LEG_BODIES)
        # The upper arm is the link ABOVE the elbow, so it is not in the
        # subtree above and was never checked -- see UPPER_ARM_CLEAR_M.
        self.upper_geoms = body_geoms(m, [f"{arm}_shoulder_yaw_link"])
        self.table_geom = m.geom("table").id
        pairs = [(self.hand_geoms, self.robot_geoms)]
        if virtual_scene:
            pairs.append((self.hand_geoms, [self.table_geom]))
        else:
            for name in ("table", "cube"):
                bid = m.body(name).id
                m.geom_rgba[[g for g in range(m.ngeom) if m.geom_bodyid[g] == bid], 3] = 0.0
        self.limits = [mink.ConfigurationLimit(m),
                       mink.VelocityLimit(m, {j: max_joint_vel for j in self.arm_joints}),
                       mink.CollisionAvoidanceLimit(m, geom_pairs=pairs, minimum_distance_from_collisions=0.005,
                                                    collision_detection_distance=0.05)]
        # A second limit rather than one more pair in the first, because the
        # margin is different: a limit has one minimum distance for all its pairs.
        if upper_arm_clear and self.upper_geoms:
            self.limits.append(mink.CollisionAvoidanceLimit(
                m, geom_pairs=[(self.upper_geoms, self.robot_geoms)],
                minimum_distance_from_collisions=upper_arm_clear,
                collision_detection_distance=upper_arm_clear + 0.05))
        self.target_mocap = m.body("tcp_target").mocapid[0]
        self.grip_q = float(self.data.qpos[self.finger_qadr[0]])
        self.ik_failures = 0
        self.solve_times = []
        self.anchor()

    def tcp_pose(self): return self.cfg.get_transform_frame_to_world(self.tcp_site, "site").as_matrix()
    def pelvis_pose(self): return pose(self.data.body("pelvis").xpos, self.data.body("pelvis").xmat)
    def arm_q(self): return self.cfg.q[self.arm_qadr].copy()

    def anchor(self):
        T = self.tcp_pose()
        self.p_t = T[:3, 3].copy()
        self.R_t = T[:3, :3].copy()

    def reset_posture(self):
        self.posture.set_target_from_configuration(self.cfg)

    def set_body_joints(self, q29, include_arm):
        qpos = self.cfg.q.copy()
        mask = np.ones(29, bool) if include_arm else ~self.body_is_arm
        qpos[self.body_qadr[mask]] = np.asarray(q29)[mask]
        self.cfg.update(qpos)

    def fk_measured(self, q29):
        d = self.data_measured
        d.qpos[:] = self.cfg.q
        d.qpos[self.body_qadr] = q29
        mujoco.mj_kinematics(self.model, d)
        return (pose(d.body("pelvis").xpos, d.body("pelvis").xmat), pose(d.body("torso_link").xpos, d.body("torso_link").xmat),
                pose(d.site(self.tcp_site).xpos, d.site(self.tcp_site).xmat))

    def min_body_distance(self, data=None):
        d = self.data if data is None else data
        fromto = np.zeros(6)
        # The upper arm too, so the "body" figure in the status line is the
        # nearest any part of the arm is to the body, elbow included.
        dist, g = min((mujoco.mj_geomDistance(self.model, d, h, o, 0.5, fromto), o)
                      for h in self.hand_geoms + self.upper_geoms for o in self.robot_geoms)
        return dist, self.model.body(self.model.geom_bodyid[g]).name

    def min_hand_table_distance(self):
        if not self.virtual_scene: return None
        fromto = np.zeros(6)
        return min(mujoco.mj_geomDistance(self.model, self.data, g, self.table_geom, 1.0, fromto)
                   for g in self.hand_geoms)

    def limiting_joint(self):
        q = self.cfg.q[self.arm_qadr]
        margins = np.minimum(q - self.arm_range[:, 0], self.arm_range[:, 1] - q)
        i = int(np.argmin(margins))
        return self.arm_joints[i], float(margins[i])

    def arm_limit_margin(self): return self.limiting_joint()[1]

    def tracking_error(self):
        T = self.tcp_pose()
        return (float(np.linalg.norm(self.p_t - T[:3, 3])),
                float(np.degrees(np.linalg.norm(rotvec(self.R_t @ T[:3, :3].T)))))

    def set_gripper(self, q):
        self.grip_q = float(np.clip(q, GRIP_OPEN, GRIP_CLOSED))
        qpos = self.cfg.q.copy()
        qpos[self.finger_qadr] = self.grip_q
        self.cfg.update(qpos)

    def change_speed(self, factor):
        self.speed_scale = float(np.clip(self.speed_scale * factor, 0.125, 4.0))

    def apply(self, dt, held, taps):
        v, w = self.lin_speed * self.speed_scale, self.ang_speed * self.speed_scale
        steps = [(k, self.step_lin * self.speed_scale, self.step_ang * self.speed_scale) for k in taps]
        steps += [(k, v * dt, w * dt) for k in held]
        for key, amount_lin, amount_ang in steps:
            axis, sign = MOTION_KEYS[key]
            if axis < 3: self.p_t[axis] += sign * amount_lin
            elif axis == 3: self.R_t = rot_z(sign * amount_ang) @ self.R_t            
            elif axis == 4: self.R_t = tilted(self.R_t, sign * amount_ang)
            else: self.R_t = self.R_t @ rot_x(sign * amount_ang)            
        self.R_t = orthonormal(self.R_t)

        T_now = self.tcp_pose()
        offset = self.p_t - T_now[:3, 3]
        n = np.linalg.norm(offset)
        if n > self.leash_lin:
            self.p_t = T_now[:3, 3] + offset * (self.leash_lin / n)
        err = rotvec(self.R_t @ T_now[:3, :3].T)
        angle = np.linalg.norm(err)
        if angle > self.leash_ang:
            self.R_t = axis_angle(err / angle, self.leash_ang) @ T_now[:3, :3]

        self.data.mocap_pos[self.target_mocap] = self.p_t
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.R_t.flatten())
        self.data.mocap_quat[self.target_mocap] = quat

        self.tcp_task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(self.R_t), self.p_t))
        t0 = time.perf_counter()
        try:
            vel = mink.solve_ik(self.cfg, [self.tcp_task, self.posture], dt, "daqp", damping=1e-3, limits=self.limits, constraints=self.constraints)
        except mink.NoSolutionFound:
            vel = np.zeros(self.model.nv)
            self.ik_failures += 1
        self.solve_times.append(time.perf_counter() - t0)
        self.cfg.integrate_inplace(vel, dt)

    def record(self, path, extra=None):
        m, d = self.model, self.data
        T_w_tcp = self.tcp_pose()
        T_w_pelvis = self.pelvis_pose()
        T_p_tcp = np.linalg.inv(T_w_pelvis) @ T_w_tcp
        tilt, heading, roll = gripper_angles(T_p_tcp[:3, :3])
        pos_err, rot_err = self.tracking_error()
        joint, margin = self.limiting_joint()
        rec = dict(
            time=datetime.datetime.now().isoformat(timespec="seconds"),
            arm=self.arm,
            frames="pelvis = robot base (x forward, y left, z up); camera in OpenCV optical convention",
            T_pelvis_tcp=T_p_tcp.tolist(),
            tcp_xyz_in_pelvis_m=T_p_tcp[:3, 3].tolist(),
            gripper_tilt_deg=tilt, gripper_heading_deg=heading, jaw_roll_deg=roll,
            arm_q={j: float(self.cfg.q[a]) for j, a in zip(self.arm_joints, self.arm_qadr)},
            gripper_q_urdf=self.grip_q, gripper_gap_mm=jaw_gap_mm(self.grip_q),
            limiting_joint=joint, arm_limit_margin_rad=margin,
            tracking_error=dict(pos_mm=pos_err * 1000, rot_deg=rot_err),
        )
        rec.update(extra or {})
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f: f.write(json.dumps(rec) + "\n")
        return rec

    def status(self, n_recorded, extra=""):
        T = np.linalg.inv(self.pelvis_pose()) @ self.tcp_pose()
        tilt, heading, roll = gripper_angles(T[:3, :3])
        pos_err, rot_err = self.tracking_error()
        joint, margin = self.limiting_joint()
        short = joint.replace(f"{self.arm}_", "").replace("_joint", "")
        limit = f"| NEAR LIMIT {short} {margin:.2f} rad  " if margin < LIMIT_WARN else f"| margin {margin:.2f} rad  "
        return (f"{self.arm} TCP x{T[0, 3]:+.3f} y{T[1, 3]:+.3f} z{T[2, 3]:+.3f} m  "
                f"tilt{tilt:+4.0f}° head{heading:+5.0f}° roll{roll:+4.0f}°  "
                f"| err {pos_err*1000:4.1f} mm {rot_err:4.1f}°  "
                + f"| body {self.min_body_distance()[0]*1000:4.0f} mm  "
                + limit + f"| speed x{self.speed_scale:g}  | grip {jaw_gap_mm(self.grip_q):3.0f} mm  "
                f"| recorded {n_recorded}{extra}")

class TerminalKeys:
    def __init__(self, hold_delay=0.3, release_delay=0.55):
        self.hold_delay, self.release_delay = hold_delay, release_delay
        self.lock = threading.Lock()
        self.pressed, self.taps, self.commands = {}, [], []
        self.finished = False

    def _on_press(self, key):
        with self.lock:
            if key in MOTION_KEYS:
                if key not in self.pressed:
                    self.pressed[key] = time.perf_counter()
                    self.taps.append(key)
            else:
                self.commands.append(key)

    def _on_release(self, key):
        with self.lock:
            self.pressed.pop(key, None)

    def _listen(self):
        from sshkeyboard import listen_keyboard
        try:
            listen_keyboard(on_press=self._on_press, on_release=self._on_release, until="esc", sequential=True, delay_second_char=self.release_delay)
        finally:
            self.finished = True

    def start(self):
        threading.Thread(target=self._listen, daemon=True).start()

    def poll(self):
        now = time.perf_counter()
        with self.lock:
            taps, commands = self.taps, self.commands
            self.taps, self.commands = [], []
            held = [k for k, t in self.pressed.items() if now - t >= self.hold_delay]
        return taps, held, commands

def open_viewer(core):
    import mujoco.viewer
    viewer = mujoco.viewer.launch_passive(core.model, core.data, show_left_ui=False, show_right_ui=False)
    viewer.cam.lookat[:] = core.tcp_pose()[:3, 3]
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.3, 140, -22
    return viewer

# ==============================================================================
# CORRECTED PBVS MATHEMATICS
# ==============================================================================
def load_goal():
    return goals.load_goal(OBJECT)

def compute_pbvs_twist(T_cam_obj, T_cam_obj_star):
    """
    T_move = T_cam_obj @ inv(T_cam_obj_star)
    T_move describes how the target pre-grasp frame c* looks from current camera c.
    To move toward c*, the camera must move ALONG t_move:
        v_cam = +lambda * t_move
        w_cam = +lambda * rotvec(R_move)
    """
    T_star_inv = np.linalg.inv(T_cam_obj_star)
    T_err = T_cam_obj @ T_star_inv
    
    t_err = T_err[:3, 3]
    w_err = R.from_matrix(T_err[:3, :3]).as_rotvec()
    
    err_norm = np.linalg.norm(t_err)
    rot_err_deg = float(np.degrees(np.linalg.norm(w_err)))
    lambda_gain = get_pbvs_gain(err_norm)
    
    # SIGN MUST BE POSITIVE:
    # When current Z (173 mm) > target Z (90 mm), t_err[2] > 0.
    # Moving along +t_err drives the camera forward (+Z) toward the cube.
    v_cam_raw = np.zeros(6)
    v_cam_raw[:3] = +lambda_gain * t_err
    v_cam_raw[3:] = +lambda_gain * w_err
    
    # Safety clamping
    v_lin = v_cam_raw[:3]
    v_ang = v_cam_raw[3:]
    if np.linalg.norm(v_lin) > V_MAX:
        v_lin = v_lin * (V_MAX / np.linalg.norm(v_lin))
    if np.linalg.norm(v_ang) > W_MAX:
        v_ang = v_ang * (W_MAX / np.linalg.norm(v_ang))
        
    v_cam_clamped = np.concatenate([v_lin, v_ang])
    return v_cam_clamped, err_norm, rot_err_deg, t_err

def offset_goal(T_cam_obj_star, d, axis):
    """
    Shift a goal `d` metres along one of the cube's OWN axes, resolved into the
    camera frame.  axis: 0 = +X (red), 1 = +Y (green), 2 = +Z (blue).

    The cube is static, so moving the gripper (and the camera rigidly attached to
    it) by -d along that axis makes the cube appear +d further along it in the
    camera frame. Only the goal's translation changes.

    Sign, in the terms that matter at the gripper:
      axis 1, d>0  -> the gripper sits d BEHIND the grasp (the standoff)
      axis 0, d<0  -> the gripper moves away from the red-side jaw, giving that
                      jaw more clearance
      axis 2, d<0  -> the gripper rises, lifting the palm off the table
    """
    e = np.zeros(3)
    e[axis] = 1.0
    T = T_cam_obj_star.copy()
    T[:3, 3] = T_cam_obj_star[:3, 3] + d * (T_cam_obj_star[:3, :3] @ e)
    return T


def standoff_goal(T_cam_obj_star, d):
    """
    The goal that holds the gripper `d` behind the grasp, backed off along the
    cube's own +Y (green) axis -- the direction the jaws travel in. The
    orientation we present to the cube is the same at the standoff as at the grasp.
    """
    return offset_goal(T_cam_obj_star, d, 1)


def grasp_alignment(T_cam_obj, T_cam_obj_star, T_tcp_cam, T_cam_tcp):
    """
    Gripper pose error relative to the GRASP pose, resolved in the TCP frame:
        (lateral m, along-approach m, rotation deg)

    Always measured against the grasp goal, never the standoff, because that is
    the frame the clearance envelope was measured in. +X_tcp is the approach
    axis, so `lateral` is the component that eats into the 8.9 mm the open jaws
    leave either side of the plate's 72.3 mm grip.

    Signs follow t_err: this is the displacement still to be travelled, so
    `along` is POSITIVE when the gripper is short of the grasp (+60 mm at the
    standoff) and goes to zero as it arrives.

    Note `lateral` has a 2.5 mm floor while sitting at the standoff: the plate's
    +Y axis is 2.4 deg off the TCP approach axis, and 60 mm * sin(2.4 deg) =
    2.5 mm. That is a constant bias, not a real misalignment, and the insertion
    corrects it on the way in. Nothing gates on `lateral` in this runner -- that
    floor is one reason why -- but it is printed and logged on every frame, so a
    gate can be set from what real runs actually show.

    The camera-frame error T_c_c* becomes a TCP-frame error by conjugation:
        T_t_t* = T_tcp_cam . T_c_c* . T_cam_tcp
    """
    T_err_cam = T_cam_obj @ np.linalg.inv(T_cam_obj_star)
    T_err_tcp = T_tcp_cam @ T_err_cam @ T_cam_tcp
    t = T_err_tcp[:3, 3]
    rot = float(np.degrees(np.linalg.norm(R.from_matrix(T_err_tcp[:3, :3]).as_rotvec())))
    return float(np.linalg.norm(t[1:])), float(t[0]), rot


# ==============================================================================
# PLACE: driving the held stem into the fixture's hole
# ==============================================================================
def gap_to_dex1_motor(gap_mm):
    """
    Jaw gap in mm -> Dex1 motor angle, inverting the two mappings the repo
    already has (jaw_gap_mm, then dex1_motor_to_urdf). Expressed this way
    round so a target can be given in the units the part is measured in.
    """
    from teleop.g1_real import DEX1_OPEN, Q_URDF_CLOSED, Q_URDF_STROKE
    q_urdf = (50.1 - float(gap_mm)) / 2000.0
    return (Q_URDF_CLOSED - q_urdf) * DEX1_OPEN / Q_URDF_STROKE


def jaws_on_plate(gap_mm, ref_mm):
    """
    Are the jaws resting on the plate? Returns (verdict, new reference gap).

    Two conditions. The gap must be in the band where the jaws can only be on
    something plate-sized (the plate is 72.2 mm across them), AND it must have
    stopped moving. Jaws travelling shut sweep through that width in a
    fraction of a second; jaws holding the plate sit there.

    The second condition is not pedantry. Without it, the operator's close
    sequence 100 -> 85 -> 82 -> 80 percent (91.4 -> 77.9 -> 75.2 -> 73.4 mm)
    latches on the way past, and whatever the gravity model gains at that
    moment is handed to the motors as a step.
    """
    in_band = PLATE_GRIP_GAP_MM[0] <= gap_mm <= PLATE_GRIP_GAP_MM[1]
    steady = abs(gap_mm - ref_mm) <= GRIP_SETTLED_MM
    return (in_band and steady), (ref_mm if steady else gap_mm)


def slew(applied, want, rate, dt):
    """Move `applied` toward `want` at no more than `rate` per second."""
    step = rate * dt
    return applied + np.clip(np.asarray(want) - applied, -step, step)


def se3_ema(T_prev, T_new, alpha):
    """
    One EMA step on a pose: translation linearly, rotation through the shorter
    of the two quaternions. The same filter the pick phase runs inline, pulled
    out because the place phase needs it on two different poses at two
    different rates.
    """
    T = np.asarray(T_prev, float).copy()
    T[:3, 3] = alpha * T_new[:3, 3] + (1.0 - alpha) * T_prev[:3, 3]
    q_new = R.from_matrix(T_new[:3, :3]).as_quat()
    q_prev = R.from_matrix(T_prev[:3, :3]).as_quat()
    if np.dot(q_new, q_prev) < 0.0:
        q_new = -q_new
    q = (1.0 - alpha) * q_prev + alpha * q_new
    T[:3, :3] = R.from_quat(q / np.linalg.norm(q)).as_matrix()
    return T


def clamp_twist(V, v_max, w_max):
    """Cap a camera twist's linear and angular parts separately."""
    V = np.asarray(V, float).copy()
    n = np.linalg.norm(V[:3])
    if n > v_max:
        V[:3] *= v_max / n
    n = np.linalg.norm(V[3:])
    if n > w_max:
        V[3:] *= w_max / n
    return V


def hole_goal_for_depth(T_cam_stem, depth_m, offset_xy=(0.0, 0.0)):
    """
    Where the HOLE has to appear in the camera for the stem tip to sit `depth_m`
    down it, and `offset_xy` across it. Negative depth is above the mouth, 0 is
    at it, SEATED_DEPTH_M is home. The offset is the retry nudge and is zero on
    a normal descent.

    THE HOLE IS THE OBJECT BEING SERVOED, NOT THE STEM. The plate is in the
    jaws, so T_cam_stem_tip is rigid with the camera and no arm motion changes
    it at all: an error written as "stem vs. where the stem should be" would
    command a twist that cannot move its own error, and the loop would push
    until it hit a limit. The hole is the thing that is static in the WORLD and
    therefore the thing that moves in the camera frame, so it is the one that
    gets a goal. That goal is recomputed from the measured stem every frame,
    which is also what makes a slipped plate dangerous -- see STEM_SLIP_MM.

    Wanting  T_cam_stem = T_cam_hole @ Trans(dx, dy, -depth)  makes the hole's
    goal  T_cam_stem @ Trans(-dx, -dy, +depth): the stem's own orientation, its
    origin pushed `depth` back up the stem's +Z and `-offset` across it. (The
    offset is written in the stem's axes rather than the hole's; at convergence
    they are the same frame, which is the approximation the depth term already
    makes.)
    """
    T = np.asarray(T_cam_stem, float).copy()
    v = np.array([-offset_xy[0], -offset_xy[1], depth_m], float)
    T[:3, 3] = T_cam_stem[:3, 3] + T_cam_stem[:3, :3] @ v
    return T


def stem_vs_hole(T_cam_stem, T_cam_hole):
    """
    The stem tip expressed in the HOLE's frame -- how far in, how far off-axis,
    how skew. This is a relative measurement between two objects seen in the
    same frame at the same instant, so it does not depend on where the camera
    is: the hand-eye cannot bias it.

        depth_m    POSITIVE is inside: 0 at the mouth, SEATED_DEPTH_M home
        lateral_m  off the hole's axis. The radial clearance is 0.500 mm.
        tilt_deg   between the two axes -- the stem cocked in the hole
        spin_deg   about the hole's axis -- the fins against the pocket
        rot_deg    both as a single angle; this is what the gates use, so one
                   gate bounds the cock and the twist together
    """
    T = np.linalg.inv(T_cam_hole) @ T_cam_stem
    t = T[:3, 3]
    return {"depth_m": float(-t[2]),
            "lateral_m": float(np.hypot(t[0], t[1])),
            "tilt_deg": float(np.degrees(np.arccos(np.clip(T[2, 2], -1.0, 1.0)))),
            "spin_deg": float(np.degrees(np.arctan2(T[1, 0], T[0, 0]))),
            "rot_deg": float(np.degrees(np.linalg.norm(
                R.from_matrix(T[:3, :3]).as_rotvec()))),
            "T_hole_stem": T}


# RULED OUT, recorded here so it is not re-attempted.
# The descent's hunting is NOT the control law mis-referencing its error.
# Two reformulations were written and replayed against 7024 recorded frames of
# the 2026-11-19 runs:
#   (a) forming the error about the HOLE instead of the camera -- that is a
#       conjugate transform, so the adjoint maps it to the identical screw;
#       commands matched the existing law to 0%.
#   (b) building translation and rotation INDEPENDENTLY at the stem tip --
#       also matched to 0%, because the goal is already derived FROM the stem,
#       which makes the existing law's rotation tip-centred by construction.
#       Checked directly: a pure 1 deg rotation error moves the tip 0.07 mm/s
#       while swinging the camera at 7.85 mm/s, i.e. it already rotates about
#       the tip.
# compute_pbvs_twist is correct here and stays.


def shape_descent(V_cam, T_cam_stem, z_hole_cam, lat_gain, rot_gain):
    """
    Keep travel along the hole's axis whole and damp everything else -- measured
    AT THE STEM TIP, which is the only place the damping means anything.

    PBVS hands back a twist of the CAMERA, and the camera sits ~130 mm from the
    TCP and further still from the stem tip. A harmless-looking 0.05 rad/s there
    is several mm/s of sideways travel at the tip, and sideways travel at the
    tip is exactly what levers a 7.500 mm stem against an 8.000 mm hole. So the
    twist is resolved into a frame at the tip, split there against the HOLE's
    axis (not the stem's: it is the hole that constrains the motion, and the two
    differ by whatever tilt error is left), scaled, and mapped back.

    With both gains 1.0 this returns V_cam untouched, which is the case while
    the stem is still clear of the mouth and free to be centred.
    """
    if lat_gain >= 1.0 and rot_gain >= 1.0:
        return np.asarray(V_cam, float)
    V = adjoint_se3(np.linalg.inv(T_cam_stem)) @ V_cam        # camera -> stem tip
    axis = np.asarray(T_cam_stem[:3, :3]).T @ np.asarray(z_hole_cam, float)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
    v_ax = float(np.dot(V[:3], axis)) * axis
    V = np.concatenate([v_ax + lat_gain * (V[:3] - v_ax), rot_gain * V[3:]])
    return adjoint_se3(T_cam_stem) @ V                        # stem tip -> camera


def servo_step(core, Ad_tcp_cam, V_cam, track_posture=True):
    """
    One servo iteration: camera twist -> TCP twist -> IK. Shared by the pick and
    the place so the two cannot drift apart in how they drive the arm.

    track_posture re-anchors the IK's posture task on the CURRENT configuration
    before every solve, so while servoing that task only damps and never pulls.

    It used to pull, and that was the cause of the place that "kept trying".
    The posture target was only ever reset at start-up and when a servo episode
    ENDED, never when 'y' or 'f' started one, so after any teleop in between
    the IK was still hauling the joints back towards wherever the previous
    episode had finished. A posture task is meant to act in the null space,
    but with a 1e-3 cost against 1e-3 of solver damping some of it leaks into
    hand motion. Measured by replaying data/debug_vs/vs_telemetry_20261127_
    112750.jsonl through this same IK:

        place attempt 3, at the mouth, posture target 46 deg away on the elbow
        and 51 deg on the wrist yaw (the stretched-out pose attempt 2 ended in)

            hand drift with ZERO commanded twist      1.9 mm/s, sideways
            steady stem offset measured in that hold  2.58 mm, same direction

    1.9 mm/s against the damped endgame gain there (3.0 x 0.25 = 0.75 /s)
    predicts 2.5 mm. The mouth gate is 1.5 mm, so it could only time out, climb
    back to the hover and come down into the same offset -- five times. The
    attempt that went in first try happened to start 6 deg from its stale
    target: drift 0.4 mm/s, offset 0.2 mm.

    Resetting once on 'y'/'f' is not enough: the arm travels another 40 deg on
    the way down and the pull regrows to 0.6-0.8 mm/s. Tracking every cycle
    leaves exactly zero, and it also makes a zero twist HOLD: before this, a
    stale pose (twist zeroed) let the hand creep at ~1.5 mm/s -- 23 mm in 14 s
    in one logged run -- which is not what "holding" should mean.

    Teleop does not come through here and keeps its posture task as it was.
    """
    if track_posture:
        core.reset_posture()
    T_tcp_des = core.tcp_pose() @ se3_exp((Ad_tcp_cam @ V_cam) * core.dt)
    core.p_t = T_tcp_des[:3, 3]
    core.R_t = T_tcp_des[:3, :3]
    core.apply(core.dt, held=[], taps=[])


# --- reach: is the goal inside the arm's workspace at all? --------------------
# The other half of the 2026-11-27 analysis. In place attempt 1 the servo
# commanded its full 40 mm/s for 20 s and the hand did not move: the hole was
# 582 mm from the right shoulder and the arm was fully stretched. No joint was
# near a limit (the nearest was 41 deg away) and the hand was 158 mm from the
# body; replaying that configuration the IK delivered 4% of the step, and
# still 4% with every limit removed. It was geometry, not tuning. Over the
# runs that recorded joint angles:
#
#     shoulder -> TCP at the end      result
#       417, 434, 448 mm              converged / went in first try
#       485 mm (elbow near straight)  stalled 58 mm short
#       499-508 mm                    retreats, mouth timeouts, never lined up
#
# with the arm topping out near 510 mm FOR THE HAND ORIENTATIONS THESE TASKS USE
# (hanging straight at rest the same distance is 550 mm, so there is no single
# "maximum reach" to compare against -- which is why the check below solves for
# the actual goal pose rather than measuring a distance). Before committing to
# a servo, ask
# whether its FINAL goal can be reached from here, and say so in millimetres
# instead of grinding against the workspace boundary until a timeout fires.
#
# The measure of "near the edge" is the smallest singular value of the TCP
# Jacobian over the seven arm joints: how much hand motion the worst direction
# gets per radian of joint motion. Logged values: 0.069-0.084 on the runs that
# worked, 0.044-0.055 on the marginal place (which failed on the posture pull
# above, so its reach was probably adequate), and 0.001-0.008 on every hard
# stall. The two thresholds sit in the gaps between those groups.
#
# THIS CHECK REPORTS. IT DOES NOT STOP ANYTHING, and it must not be given that
# authority back without new evidence. It did stop the servo for one afternoon
# (2026-11-27, beyond 8 mm / 4 deg after two looks) and was wrong at least four
# times out of five: each time a later attempt at the same plate or hole went
# straight in. The solver is not the weak part -- 1500 iterations and 25 random
# starting postures return the same answer as its 80 -- the INPUT is. The goal
# is predicted from the first look, through the CAD hand-eye, from 170-270 mm
# away, and over the six episodes that finished, that prediction was 7-10 mm
# from where the hand really ended on the picks and about 20 mm on the places.
# At the edge of the workspace, which is where these tasks sit, 10-20 mm is the
# whole question. What actually stops a servo that is going nowhere is the
# progress test on the phase limits (PROGRESS_*) and, if it is pushing on
# something, the push guard (PUSH_*).
REACH_SHORT_MM = 8.0           # the first look puts the goal this far past reach
REACH_SHORT_DEG = 4.0          # ...or this far off in orientation
REACH_FIRST_LOOK_MM = "10-20"  # how good that prediction has measured, for the text
REACH_SIGMA_WARN = 0.03        # reachable, but close enough to the edge to say so
REACH_SIGMA_LIMIT = 0.010      # at or below this the arm is at the boundary


def _arm_dofadr(core):
    """DoF addresses of the seven arm joints (cached; TeleopCore only keeps a set)."""
    adr = getattr(core, "_arm_dofadr_cache", None)
    if adr is None:
        adr = [int(core.model.jnt_dofadr[core.model.joint(j).id]) for j in core.arm_joints]
        core._arm_dofadr_cache = adr
    return adr


def arm_conditioning(core, data=None):
    """
    (sigma_min, shoulder->TCP distance in m) for the IK's current configuration.

    sigma_min is the smallest singular value of the 6x7 TCP Jacobian. It needs
    kinematics and comPos to be current on `data`, which mink keeps true for
    core.data after every update/integrate.
    """
    m = core.model
    d = core.data if data is None else data
    sid = m.site(core.tcp_site).id
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jp, jr, sid)
    dofs = _arm_dofadr(core)
    sv = np.linalg.svd(np.vstack([jp[:, dofs], jr[:, dofs]]), compute_uv=False)
    shoulder = d.body(f"{core.arm}_shoulder_pitch_link").xpos
    return float(sv[-1]), float(np.linalg.norm(d.site_xpos[sid] - shoulder))


def goal_tcp_world(T_w_tcp, T_tcp_cam, T_cam_obj, T_cam_obj_goal):
    """
    Where the TCP has to be for the camera to see the object at its goal.

    The object does not move, so  T_w_cam @ T_cam_obj  is the same before and
    after:  T_w_cam* = T_w_cam @ T_cam_obj @ inv(T_cam_obj_goal), and the TCP
    follows from the fixed camera mount. T_w_tcp is the IK model's own pose, so
    the answer is in the frame the IK works in, droop offset included.
    """
    return (np.asarray(T_w_tcp) @ np.asarray(T_tcp_cam) @ np.asarray(T_cam_obj)
            @ np.linalg.inv(T_cam_obj_goal) @ np.linalg.inv(T_tcp_cam))


def reach_probe(core, qpos, T_goal, iters=80):
    """
    Can the arm put the TCP at T_goal at all, starting from `qpos`?

    A plain damped-least-squares IK on a private MjData: no velocity limit, no
    collision avoidance, no posture task -- only the joint ranges. So it is the
    generous question ("is there ANY way"), and a goal it cannot reach, the
    servo's own stricter IK cannot reach either. Position is in metres and
    rotation in radians with equal weight, which makes a degree cost as much
    as 17 mm: the solver holds the orientation and what is left over shows up
    as a position shortfall -- the number an operator can act on.

    Touches nothing the control loop uses (core.model is read-only here), so
    it is safe to run from another thread while the servo carries on.
    """
    m = core.model
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    sid = m.site(core.tcp_site).id
    dofs, qadr = _arm_dofadr(core), core.arm_qadr
    lo, hi = core.arm_range[:, 0], core.arm_range[:, 1]
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    T_goal = np.asarray(T_goal, float)

    def error():
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        Rm = d.site_xmat[sid].reshape(3, 3)
        return np.concatenate([T_goal[:3, 3] - d.site_xpos[sid],
                               rotvec(T_goal[:3, :3] @ Rm.T)])

    for _ in range(iters):
        e = error()
        if np.linalg.norm(e[:3]) < 2e-4 and np.linalg.norm(e[3:]) < 1e-3:
            break
        mujoco.mj_jacSite(m, d, jp, jr, sid)
        J = np.vstack([jp[:, dofs], jr[:, dofs]])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        big = float(np.abs(dq).max())
        if big > 0.2:
            dq *= 0.2 / big
        d.qpos[qadr] = np.clip(d.qpos[qadr] + dq, lo, hi)

    e = error()
    sigma, reach = arm_conditioning(core, d)
    q = d.qpos[qadr].copy()
    return {"pos_mm": float(np.linalg.norm(e[:3]) * 1000.0),
            "rot_deg": float(np.degrees(np.linalg.norm(e[3:]))),
            "sigma_min": sigma, "reach_mm": reach * 1000.0,
            "margin_rad": float(np.minimum(q - lo, hi - q).min()),
            "arm_q": q.tolist()}


class ReachJob:
    """
    One reach_probe, run OFF the control thread.

    This file publishes rt/lowcmd from its main loop, not from a background
    thread, so anything slow in that loop is a gap in the motor commands. The
    probe is up to 80 small solves -- a few milliseconds, but a few
    milliseconds the arm should not have to do without. So it runs here and the
    loop picks the answer up whenever it is ready, having carried on servoing.
    """

    def __init__(self, core, T_goal, mode, what):
        self.mode, self.what, self.result = mode, what, None
        args = (core, core.cfg.q.copy(), np.array(T_goal, float))
        threading.Thread(target=self._run, args=args, daemon=True).start()

    def _run(self, core, qpos, T_goal):
        try:
            self.result = reach_probe(core, qpos, T_goal)
        except Exception as exc:                 # a failed CHECK must never
            self.result = {"error": repr(exc)}   # look like a failed reach


def reach_verdict(res):
    """('short' | 'marginal' | 'ok', a sentence fragment saying why). A note, never a stop."""
    if res["pos_mm"] > REACH_SHORT_MM or res["rot_deg"] > REACH_SHORT_DEG:
        return "short", (
            f"looks about {res['pos_mm']:.0f} mm and {res['rot_deg']:.1f} deg past "
            f"what the arm can reach, on this first look. That estimate is only "
            f"good to {REACH_FIRST_LOOK_MM} mm, so it is a note and the servo "
            f"carries on; if it does stall near the end, this is why")
    if res["sigma_min"] < REACH_SIGMA_WARN:
        return "marginal", (
            f"is reachable but only just: the arm ends almost straight "
            f"(sigma_min {res['sigma_min']:.3f}, wants >= {REACH_SIGMA_WARN:.2f}; "
            f"shoulder to hand {res['reach_mm']:.0f} mm). Expect it to be slow or "
            f"to stall near the end -- closer to the robot would be better")
    return "ok", (
        f"is within reach (sigma_min {res['sigma_min']:.3f}, shoulder to hand "
        f"{res['reach_mm']:.0f} mm, nearest joint limit "
        f"{np.degrees(res['margin_rad']):.0f} deg away)")


def reach_note(core):
    """Appended to a give-up message when the arm is sitting on the boundary."""
    sigma, reach = arm_conditioning(core)
    if sigma >= REACH_SIGMA_LIMIT:
        return ""
    return (f"\n      THE ARM IS AT THE EDGE OF ITS REACH HERE (sigma_min {sigma:.4f}, "
            f"shoulder to hand {reach*1000:.0f} mm): one direction of hand motion "
            f"is unavailable in this pose, which is the likeliest reason it "
            f"stopped. That is geometry, not tuning -- bring the target closer.")


class PhaseClock:
    """
    How long a phase has really been servoing, and whether it is still getting
    anywhere -- what STANDOFF_TIMEOUT_S, INSERT_TIMEOUT_S and PLACE_TIMEOUT_S
    are measured against. See PROGRESS_* for why wall-clock time was wrong.

    live_s advances only through tick(), which the caller feeds the time each
    new pose was actually served for (capped at POSE_TIMEOUT, since beyond that
    the twist is zeroed and the arm is waiting, not trying). The error is
    "improving" for as long as it keeps beating its own best by PROGRESS_MIN_M;
    that is the same ratchet the descent's jam detector uses on depth.
    """

    def __init__(self):
        self.start(0.0)

    def start(self, now_s):
        self.wall0, self.live_s = now_s, 0.0
        self.best_m, self.best_live_s = np.inf, 0.0

    def tick(self, live_dt, error_m):
        self.live_s += live_dt
        if error_m < self.best_m - PROGRESS_MIN_M:
            self.best_m, self.best_live_s = error_m, self.live_s

    def stalled_s(self):
        return self.live_s - self.best_live_s

    def expired(self, now_s, limit_s):
        return ((self.live_s > limit_s and self.stalled_s() > PROGRESS_WINDOW_S)
                or now_s - self.wall0 > PHASE_HARD_CAP_S)

    def why(self, now_s):
        """For the give-up message: which of the two conditions fired."""
        if now_s - self.wall0 > PHASE_HARD_CAP_S and not (
                self.stalled_s() > PROGRESS_WINDOW_S):
            return (f"{PHASE_HARD_CAP_S:.0f} s since it started, {self.live_s:.0f} s "
                    f"of that servoing on a live pose -- the hard cap")
        return (f"{self.live_s:.0f} s of servoing and no "
                f"{PROGRESS_MIN_M*1000:.0f} mm of progress in the last "
                f"{self.stalled_s():.0f} s of it")


def pose_record(T):
    """
    One pose in both forms, so the log is usable either way: the 4x4 matrix and
    the 7-DoF (xyz + quaternion xyzw) version.
    """
    T = np.asarray(T, float)
    return {"T": T.tolist(),
            "xyz": T[:3, 3].tolist(),
            "quat_xyzw": R.from_matrix(T[:3, :3]).as_quat().tolist()}


def se3_exp(twist):
    v, w = twist[:3], twist[3:]
    T = np.eye(4)
    T[:3, :3] = R.from_rotvec(w).as_matrix()
    T[:3, 3] = v
    return T

def handle_common_key(core, c, record, grip_open, grip_close):
    if c == "[": core.change_speed(0.5)
    elif c == "]": core.change_speed(2.0)
    elif c == "v": grip_open()
    elif c == "b": grip_close()
    elif c == "h": core.anchor()
    elif c == "r": record()
    elif c == "p":
        print("\n" + np.array2string(np.linalg.inv(core.pelvis_pose()) @ core.tcp_pose(), precision=4, suppress_small=True))
    else:
        return False
    return True

# ==============================================================================
# MAIN COMBINED LOOP
# ==============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=KEY_HELP)
    ap.add_argument("--arm", choices=("right", "left"), default="right")
    ap.add_argument("--xml", default=str(XML))
    ap.add_argument("--rate", type=float, default=200.0)
    ap.add_argument("--speed", type=float, default=0.02)
    ap.add_argument("--release-delay", type=float, default=0.55)
    ap.add_argument("--network", default="eno1", help="real robot: DDS network interface")
    ap.add_argument("--dry-run", action="store_true", help="read the robot, send nothing")
    ap.add_argument("--check-real", action="store_true", help="print mode, joints and TCP, then exit")
    ap.add_argument("--debug", action="store_true", help="Force Debug Mode (publish to rt/lowcmd)")
    ap.add_argument("--hold", action="store_true", help="Hold the robot's pose when ESC is pressed")
    ap.add_argument("--no-posture-track", action="store_true",
                    help="servo with the IK's posture task left pointing at "
                         "wherever the last episode ended (the behaviour before "
                         "2026-11-27). Only for comparing against the fix: that "
                         "stale target is what held a steady 2.6 mm offset at "
                         "the mouth -- see servo_step")
    ap.add_argument("--upper-arm-clear", type=float, default=UPPER_ARM_CLEAR_M,
                    metavar="M",
                    help="m the IK keeps the UPPER arm (elbow included) off the "
                         "torso and legs. It was not in the collision check at "
                         "all before 2026-11-27, which is how the elbow ended "
                         "up pressed into the torso. 0 switches it off")
    ap.add_argument("--push-limit", type=float, default=None, metavar="DEG",
                    help=f"deg an arm joint may sit from its command, for "
                         f"{PUSH_HOLD_S:.1f} s, before that is taken as pushing "
                         f"on something: the servo stops, the command is moved "
                         f"back onto the arm and teleop takes over. Default "
                         f"{PUSH_LIMIT_DEG:.0f} with --gravity-comp, "
                         f"{PUSH_LIMIT_NO_FF_DEG:.0f} without (the arm droops "
                         f"6-7 deg unaided). 0 switches it off")
    ap.add_argument("--gravity-comp", action="store_true",
                    help="feed the arm the gravity torque from teleop/"
                         "payload_model.py (mount 65 g + D405 60 g + plate 150 g, "
                         "none of which sim/g1_dex1_teleop.xml knows about). The "
                         "arm was measured sitting 6.1-7.0 deg from the joint "
                         "angles it was told to hold, which makes the IK's "
                         "Jacobian wrong and the commanded DIRECTION wrong with it")
    ap.add_argument("--ff-scale", type=float, default=1.0,
                    help="multiplier on that torque. START AT 0.5 on the first "
                         "run and check the arm rises rather than falls before "
                         "going to 1.0")
    ap.add_argument("--ff-ramp", type=float, default=2.0,
                    help="s to fade the torque in. Switching on ~4 Nm in one "
                         "cycle would jolt the arm")
    ap.add_argument("--ff-max", type=float, default=8.0,
                    help="Nm clamp per joint. The model peaks near 4.3 Nm, so "
                         "this is a bound on a modelling error, not a setpoint")
    ap.add_argument("--no-plate-mass", action="store_true",
                    help="never add the plate's 150 g, even while gripped")
    ap.add_argument("--live-body", action="store_true",
                    help="keep re-reading the waist/leg encoders into the IK "
                         "model every iteration (the old behaviour). Off by "
                         "default: their noise moves the modelled shoulder, and "
                         "the IK then swings the ARM to compensate, which is "
                         "drift the operator sees as the hand creeping while "
                         "teleop sits idle")

    g = ap.add_argument_group("visual servoing: standoff then insert")
    g.add_argument("--standoff", type=float, default=STANDOFF_M,
                   help="m behind the grasp along the plate's -Y, i.e. along "
                        "the approach. The jaws enclose the plate by 45.2 mm, "
                        "so anything under that leaves them still wrapped "
                        "around it at the standoff")
    g.add_argument("--standoff-up", type=float, default=STANDOFF_UP_M,
                   help="m above the grasp along the plate's +Z, at the "
                        "STANDOFF only. Staging offset, not a grasp trim")
    g.add_argument("--standoff-tol", type=float, default=STANDOFF_TOL_M,
                   help="m from the standoff goal that counts as arrived "
                        "before the insertion is allowed to start")
    g.add_argument("--lateral", type=float, default=LATERAL_M,
                   help="m sideways trim of the grasp along the plate's +X (red) axis, "
                        "the axis the jaws close on. 0 for the plate: it is already "
                        "centred on the approach to 0.7 mm")
    g.add_argument("--vertical", type=float, default=VERTICAL_M,
                   help="m vertical trim of the grasp along the plate's +Z (blue) axis. "
                        "NEGATIVE raises the hand. 0 for the plate: the grasp sits "
                        "well clear of the table")
    g.add_argument("--gate-rot", type=float, default=GATE_ROT_DEG,
                   help="deg rotation error allowed before inserting. There is no "
                        "lateral gate on this runner, so this is the only thing "
                        "holding the insertion back")
    g.add_argument("--retreat-rot", type=float, default=RETREAT_ROT_DEG,
                   help="deg rotation error that aborts an insertion")
    g.add_argument("--standoff-timeout", type=float, default=STANDOFF_TIMEOUT_S,
                   help=f"s of SERVOING (time frozen on a stale pose does not "
                        f"count) before giving up on the standoff -- and only "
                        f"if the error has also stopped improving for "
                        f"{PROGRESS_WINDOW_S:.0f} s. {PHASE_HARD_CAP_S:.0f} s "
                        f"wall-clock is the hard cap")
    g.add_argument("--converge-pos", type=float, default=CONVERGENCE_POS_M,
                   metavar="M",
                   help="grasp position error that counts as arrived, as "
                        "hypot(lateral, along). NOT err_norm: that is the "
                        "camera's displacement and carries the rotation error "
                        "multiplied by the 130 mm range to the plate")
    g.add_argument("--insert-timeout", type=float, default=INSERT_TIMEOUT_S,
                   help="s of servoing spent closing on the pre-grasp before "
                        "giving up and saying how far off it is. Same rule as "
                        "--standoff-timeout: live time only, and only once it "
                        "has stopped improving")
    g.add_argument("--near-dist", type=float, default=VS_NEAR_M, metavar="M",
                   help="inside this distance from the goal the twist is "
                        "scaled by --near-gain. Outside it the approach runs "
                        "at full speed")
    g.add_argument("--near-gain", type=float, default=VS_NEAR_GAIN,
                   help="how much authority the endgame keeps. 1.0 is the old "
                        "behaviour, which rings: the gain schedule reaches 3.0 "
                        "inside 16 mm and the loop carries ~230 ms of delay")
    g.add_argument("--grasp-gap", type=float, default=GRASP_GAP_MM, metavar="MM",
                   help="jaw gap to close to once the pre-grasp is reached. "
                        "Given in mm, not percent: the operator's gripper "
                        "script calls 100%% 5.40 rad and this repo's DEX1_OPEN "
                        "is 5.32, so a percentage means two different openings")
    g.add_argument("--no-auto-grip", action="store_true",
                   help="reach the pre-grasp and stop, leaving the jaws alone "
                        "(the old behaviour)")
    g.add_argument("--stop-at-standoff", action="store_true",
                   help="stop and hand back to teleop once the standoff pose is "
                        "reached, instead of inserting. For eyeballing where the "
                        "standoff actually puts the hand; without it the run goes "
                        "standoff -> insert -> pre-grasp as normal.")

    p = ap.add_argument_group("place ('f'): the held stem into the fixture's hole")
    p.add_argument("--hover", type=float, default=HOVER_M,
                   help="m the stem tip waits above the hole's mouth while it "
                        "lines the axes up (default 0.040)")
    p.add_argument("--insert-depth", type=float, default=INSERT_DEPTH_M,
                   help="m down the hole before letting go. Fully seated is "
                        "0.017; the default 0.008 is the 'some insertion' the "
                        "plate only has to reach to stay put")
    p.add_argument("--descend-vel", type=float, default=DESCEND_VEL,
                   help="m/s the depth goal walks down the hole's axis. This, "
                        "not the gain, is what sets the descent speed")
    p.add_argument("--descend-v-max", type=float, default=DESCEND_V_MAX,
                   help="m/s cap on the whole twist while descending")
    p.add_argument("--descend-lead", type=float, default=DESCEND_LEAD_M,
                   help="m the depth goal may run ahead of the real stem. It is "
                        "what stops a blocked stem from being pushed: the goal "
                        "cannot leave, so the command cannot build")
    p.add_argument("--place-gate-lat", type=float, default=PLACE_GATE_LAT_M,
                   help="m off-axis allowed before descending. WIDER THAN THE "
                        "0.5 mm radial clearance on purpose -- read the printed "
                        "'lat' and set it from real runs")
    p.add_argument("--place-gate-rot", type=float, default=PLACE_GATE_ROT_DEG,
                   help="deg between the stem's axes and the hole's, tilt and "
                        "spin together. The spin half is what lines the fins up "
                        "with the pocket")
    p.add_argument("--place-gate-axial", type=float, default=PLACE_GATE_AXIAL_M,
                   help="m the depth may be off --hover and still count as "
                        "arrived (a well-aimed arm still 100 mm out is not)")
    p.add_argument("--place-retreat-lat", type=float, default=PLACE_RETREAT_LAT_M,
                   help="m of drift before the stem engages that sends it back "
                        "to the hover. Must sit WELL OUTSIDE the oscillation "
                        "envelope and well above --place-gate-lat, or the two "
                        "gates chatter and the arm bounces up and down")
    p.add_argument("--place-retreat-rot", type=float, default=PLACE_RETREAT_ROT_DEG,
                   help="deg of the same")
    p.add_argument("--descend-lat-gain", type=float, default=DESCEND_LAT_GAIN,
                   help="sideways authority at the stem tip for the WHOLE "
                        "descent (1 = undamped, which is what oscillated 1-2.5 "
                        "mm on 2026-11-19). Lower = straighter but slower to "
                        "correct, which is what the mouth stop is for")
    p.add_argument("--descend-rot-gain", type=float, default=DESCEND_ROT_GAIN,
                   help="rotational authority for the whole descent. Rotation "
                        "matters more than it looks: the stem tip is ~140 mm "
                        "from the camera, so 3 deg/s there is 7 mm/s sideways "
                        "at the tip")
    p.add_argument("--mouth-depth", type=float, default=MOUTH_DEPTH_M,
                   help="m above the mouth the descent stops to settle before "
                        "committing. 0 disables the stop")
    p.add_argument("--mouth-gate-lat", type=float, default=MOUTH_GATE_LAT_M,
                   help="m of lateral error that must be held at the mouth "
                        "before going in")
    p.add_argument("--mouth-gate-tilt", type=float, default=MOUTH_GATE_TILT_DEG,
                   help="deg of tilt that must be held at the mouth. TILT only, "
                        "not spin: tilt is what makes the rim catch")
    p.add_argument("--settle", type=float, default=SETTLE_S,
                   help="s both mouth gates must hold CONTINUOUSLY. A swing "
                        "through the gate is not settled")
    p.add_argument("--settle-timeout", type=float, default=SETTLE_TIMEOUT_S,
                   help="s to wait at the mouth before going back to the hover")
    p.add_argument("--jam-retries", type=int, default=JAM_RETRIES,
                   help="times a jam lifts back to the mouth and tries again "
                        "before giving up")
    p.add_argument("--retry-nudge", type=float, default=RETRY_NUDGE_M,
                   help="m of lateral offset added on each retry, turned 120 "
                        "deg each time")
    p.add_argument("--engage-margin", type=float, default=ENGAGE_MARGIN_M,
                   help="m from the mouth at which the stem counts as engaged "
                        "and sideways correction is damped")
    p.add_argument("--engage-lat-gain", type=float, default=ENGAGE_LAT_GAIN,
                   help="sideways authority at the stem tip once engaged (1 = "
                        "unchanged). Low, because once it is in the hole the "
                        "hole does the centring and pushing sideways jams it")
    p.add_argument("--engage-rot-gain", type=float, default=ENGAGE_ROT_GAIN,
                   help="rotational authority once engaged")
    p.add_argument("--place-timeout", type=float, default=PLACE_TIMEOUT_S,
                   help="s of servoing spent lining up at the hover before "
                        "giving up. Same rule as --standoff-timeout: live time "
                        "only, and only once it has stopped improving")
    p.add_argument("--jam-timeout", type=float, default=JAM_TIMEOUT_S,
                   help="s the depth may stop advancing mid-descent before it "
                        "is called a jam and the arm stops")
    p.add_argument("--min-release-depth", type=float, default=MIN_RELEASE_DEPTH_M,
                   help="m in at which a stem that has stopped advancing is "
                        "released anyway instead of being called a jam: 'some "
                        "insertion then let go' is the requirement, and aborting "
                        "still gripping leaves you teleoping out of the hole")
    p.add_argument("--release-wait", type=float, default=RELEASE_WAIT_S,
                   help="s to let the jaws open before backing off")
    p.add_argument("--place-retreat", type=float, default=PLACE_RETREAT_M,
                   help="m to back off along the hole's axis after releasing")
    p.add_argument("--retreat-vel", type=float, default=RETREAT_VEL, help="m/s")
    p.add_argument("--stem-slip", type=float, default=STEM_SLIP_MM,
                   help="mm the stem tip may move in the camera while held. The "
                        "plate is rigid with the camera, so anything more is the "
                        "plate shifting in the jaws -- and the goal is derived "
                        "from where it is held, so it stops the run")
    p.add_argument("--stem-alpha", type=float, default=STEM_ALPHA,
                   help="EMA on the stem tip. Slow, because it should be a "
                        "constant: this is averaging tracker noise, not tracking")
    p.add_argument("--stop-at-hover", action="store_true",
                   help="line up above the hole and stop there instead of "
                        "descending. The way to find out what lateral and "
                        "rotation errors this rig really settles at before "
                        "letting it commit to a 0.5 mm clearance")
    args = ap.parse_args()
    
    from teleop.g1_real import (Dex1Gripper, ARM_MOTORS, query_robot_mode, FSM_NAMES,
                                FSM_REFUSE, DEX1_OPEN, DEX1_CLOSED, dex1_motor_to_urdf)
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    ChannelFactoryInitialize(0, args.network)
    
    # 1. ZMQ Setup for Visual Servoing
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    socket.connect("tcp://127.0.0.1:5555")
    socket.setsockopt_string(zmq.SUBSCRIBE, "")
    socket.setsockopt(zmq.CONFLATE, 1)

    # The sideways trim corrects the GRASP goal, so the jaws end up centred on
    # the cube; the standoff is then derived from the corrected grasp and
    # inherits it. Trimming only the standoff would centre the approach and then
    # drift back off-centre on the way in.
    T_cam_obj_star = offset_goal(load_goal(), args.lateral, 0)       # +X red, sideways
    T_cam_obj_star = offset_goal(T_cam_obj_star, args.vertical, 2)   # +Z blue, height
    Ad_tcp_cam = adjoint_se3(T_TCP_CAM)
    T_CAM_TCP = np.linalg.inv(T_TCP_CAM)
    T_goal_standoff = offset_goal(standoff_goal(T_cam_obj_star, args.standoff),
                                  -args.standoff_up, 2)

    _lat, _along, _rot = grasp_alignment(T_goal_standoff, T_cam_obj_star,
                                         T_TCP_CAM, T_CAM_TCP)
    print(f"\n[VS] object '{OBJECT}'  goal {GOAL_FILE.name}")
    print(f"[VS] NO LATERAL GATE: the insertion commits on rotation alone, and the "
          f"open jaws leave 8.9 mm per side on the plate's 72.3 mm grip.")
    print(f"[VS] lateral error is still measured and logged -- watch 'lat' in the "
          f"status line and set a gate from it")
    print(f"[VS] lateral trim {args.lateral*1000:+.1f} mm along the plate's +X (red) axis"
          f"  ({'red-side (image-right) jaw gains clearance' if args.lateral < 0 else 'red-side jaw loses clearance' if args.lateral > 0 else 'none'})")
    print(f"[VS] vertical trim {args.vertical*1000:+.1f} mm along the plate's +Z (blue) axis"
          f"  ({'hand raised off the table' if args.vertical < 0 else 'hand lowered' if args.vertical > 0 else 'none'})")
    _d_so = float(np.linalg.norm(
        (T_TCP_CAM @ T_goal_standoff)[:3, 3] - (T_TCP_CAM @ T_cam_obj_star)[:3, 3]))
    print(f"[VS] standoff {args.standoff*1000:.0f} mm back along the plate's -Y "
          f"(opposite green) and {args.standoff_up*1000:.0f} mm up its +Z (blue)")
    print(f"[VS]   -> {_d_so*1000:.1f} mm of straight line into the grasp; the jaws "
          f"enclose the plate by 45.2 mm,")
    print(f"[VS]      so at the standoff the tips are {args.standoff*1000-45.2:.0f} mm "
          f"clear of its near face along the approach")
    print(f"[VS] gate to insert: rotation <= {args.gate_rot:.0f} deg AND within "
          f"{args.standoff_tol*1000:.0f} mm of the standoff; retreat above "
          f"{args.retreat_rot:.0f} deg")
    if args.no_auto_grip:
        print(f"[VS] --no-auto-grip: it reaches the pre-grasp and stops; close "
              f"the jaws yourself")
    else:
        print(f"[VS] on reaching the pre-grasp it HOLDS THE ARM and closes the "
              f"jaws to {args.grasp_gap:.1f} mm")
        print(f"[VS]   (the plate is 72.2 mm across them; Dex1Gripper slews the "
              f"command at 3.0 rad/s, so this is a smooth close, and the servo "
              f"stops first\n[VS]   so the fingers crossing the camera's view "
              f"cannot move the hand)")
    print(f"[VS] {'STOPPING AT THE STANDOFF (--stop-at-standoff)' if args.stop_at_standoff else 'standoff -> insert -> pre-grasp'}"
          f";  VS always hands back to teleop and can be re-armed with 'y'")

    _clear_mm = HOLE_RADIUS_MM - STEM_RADIUS_MM
    print(f"\n[PLACE] 'f'  stem -> fixture hole. No taught goal: the target is "
          f"T_cam_stem_tip onto")
    print(f"[PLACE]      fixture/T_cam_obj, both from the same frame, so the "
          f"hand-eye cannot bias it.")
    print(f"[PLACE] hover {args.hover*1000:.0f} mm above the mouth -> descend "
          f"{args.descend_vel*1000:.0f} mm/s down the HOLE's axis (it leans "
          f"3 deg; not the world vertical)")
    print(f"[PLACE] release at {args.insert_depth*1000:.0f} mm in of the "
          f"{SEATED_DEPTH_M*1000:.0f} mm seated depth, then back off "
          f"{args.place_retreat*1000:.0f} mm along the same axis")
    print(f"[PLACE] gates to descend: lat <= {args.place_gate_lat*1000:.2f} mm, "
          f"rot <= {args.place_gate_rot:.1f} deg, within "
          f"{args.place_gate_axial*1000:.0f} mm of the hover")
    print(f"[PLACE] the stem is {STEM_RADIUS_MM:.1f} mm in radius and the "
          f"pocket {HOLE_RADIUS_MM:.1f}: {_clear_mm:.1f} mm of clearance, so the "
          f"lateral gate above is")
    print(f"[PLACE] {args.place_gate_lat*1000/_clear_mm:.1f}x WIDER THAN THE "
          f"HOLE -- the lead-in and the jaws take up the rest. Watch 'lat' and "
          f"set it from real runs.")
    if args.stop_at_hover:
        print(f"[PLACE] STOPPING AT THE HOVER (--stop-at-hover): it will line up "
              f"and hand back, never descend")

    print(f"\n[IK] posture task "
          + ("LEFT ON ITS OLD TARGET (--no-posture-track): expect a steady offset "
             "after teleop" if args.no_posture_track else
             "tracks the current pose while servoing: no pull towards an old "
             "posture, and a zero twist holds"))
    print(f"[REACH] every 'y' and 'f' estimates whether the FINAL goal is inside "
          f"the arm's reach and prints one line. It is a note, good to "
          f"{REACH_FIRST_LOOK_MM} mm, and never stops the servo")
    push_deg = (args.push_limit if args.push_limit is not None else
                PUSH_LIMIT_DEG if args.gravity_comp else PUSH_LIMIT_NO_FF_DEG)
    push_limit = np.radians(push_deg) if push_deg > 0 else np.inf
    print(f"[IK] upper arm "
          + (f"kept {args.upper_arm_clear*1000:.0f} mm off the torso and legs "
             f"(elbow included)" if args.upper_arm_clear > 0 else
             "NOT in the collision check (--upper-arm-clear 0): the elbow can "
             "be driven into the body"))
    print(f"[PUSH] "
          + (f"a joint more than {push_deg:.0f} deg from its command for "
             f"{PUSH_HOLD_S:.1f} s stops the servo, moves the command back onto "
             f"the arm and hands back to teleop" if push_deg > 0 else
             "guard OFF (--push-limit 0)")
          + f"; {np.degrees(TRACK_ABORT):.0f} deg does the same at once. "
            f"Neither exits, so the arm stays held")
    print(f"[LIMITS] standoff {args.standoff_timeout:.0f} s, insert "
          f"{args.insert_timeout:.0f} s, place line-up {args.place_timeout:.0f} s "
          f"-- counted in live-pose time, and only once the error has stopped "
          f"improving for {PROGRESS_WINDOW_S:.0f} s; {PHASE_HARD_CAP_S:.0f} s cap")
    loop_warn_hz = LOOP_WARN_FRACTION * args.rate
    if on_battery():
        print(f"\n[POWER] THE LAPTOP IS ON BATTERY. Every run on record on "
              f"battery had this loop at 95-107 cycles/s instead of ~160 and "
              f"the tracker at half rate:\n        the hand moves at about half "
              f"the commanded speed, unevenly. Plug it in before servoing.")

    print("\nStarting Unified Teleop + VS node with Debug Logging...")
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    debug_log_path = DEBUG_DIR / f"vs_telemetry_{datetime.datetime.now():%Y%m%d_%H%M%S}.jsonl"
    trial_log_path = TRIAL_DIR / f"trials_{datetime.datetime.now():%Y%m%d_%H%M%S}.jsonl"

    service, fsm = query_robot_mode()
    motion_mode = bool(service) if not args.debug else False
    if not motion_mode:
        print(f"\n[!] Using DEBUG MODE (publishing to rt/lowcmd)")
        if not args.dry_run:
            release_mode()
    else:
        print(f"\n[!] Using MOTION MODE (publishing to rt/arm_sdk)")
        if fsm in FSM_REFUSE:
            sys.exit(f"Robot is in {FSM_NAMES[fsm]}; stand it up first: L2+B -> L2+UP (held) -> R1+X")

    body = UnifiedBody(mode="motion" if motion_mode else "debug")
    gripper = Dex1Gripper(args.arm)
    time.sleep(0.3)

    q_cur, mode_machine = body.read()
    if q_cur is None:
        sys.exit("[net] ERROR no rt/lowstate. Aborting.")
        
    body.cmd.mode_machine = mode_machine
    # Provisional only: the arm is limp from here until the first command, so this
    # is re-read on the first loop iteration before anything is published.
    q_hold = q_cur.copy()
    q_startup = q_cur.copy()

    grav, ff_t0 = None, None
    if args.gravity_comp:
        from teleop.payload_model import ArmGravity, MOUNT_MASS, D405_MASS, PLATE_MASS
        grav = ArmGravity(None, base_xml=args.xml, arm=args.arm)
        grav.hold_plate(False)
        print(f"\n[ff] gravity compensation ON: mount {MOUNT_MASS*1000:.0f} g + "
              f"D405 {D405_MASS*1000:.0f} g"
              + ("" if args.no_plate_mass else f" + plate {PLATE_MASS*1000:.0f} g "
                                               f"once gripped")
              + f", scale {args.ff_scale:.2f}, ramp {args.ff_ramp:.1f} s, "
                f"clamp {args.ff_max:.1f} Nm")
        print(f"[ff] the model accounts for about HALF the measured droop "
              f"(3.2 deg predicted vs 6.1-7.0 deg measured). Either mass is "
              f"still\n     missing or the real joint stiffness is below "
              f"MOTOR_KP. arm_cmd_err_each in the log tells them apart: a "
              f"uniform ~2x on\n     every joint is stiffness (and then this "
              f"torque cancels ALL of it); a ratio that varies by joint is "
              f"missing mass.")

    core = TeleopCore(xml=args.xml, arm=args.arm, rate_hz=args.rate, lin_speed=args.speed, virtual_scene=False,
                      upper_arm_clear=args.upper_arm_clear)
    core.set_body_joints(q_cur, include_arm=True)
    core.reset_posture()
    core.anchor()

    T_pelvis, T_torso, T_tcp = core.fk_measured(q_cur)
    T = np.linalg.inv(T_pelvis) @ T_tcp
    tilt, heading, roll = gripper_angles(T[:3, :3])
    print(f"rt/lowstate synced | waist q {np.round(q_cur[12:15], 3)}")
    for side in ("left", "right"):
        print(f"  {side} arm q {np.round(q_cur[ARM_MOTORS[side]], 3)}")
    print(f"  {core.arm} TCP in pelvis frame: xyz {np.round(T[:3, 3], 3)} m | gripper tilt {tilt:+.0f}° ")
    
    if args.check_real: return

    if not sys.stdin.isatty():
        sys.exit("keyboard teleop needs an interactive terminal")
    
    from sshkeyboard import stop_listening
    keys = TerminalKeys(core.hold_delay, args.release_delay)
    n_recorded = 0

    def gripper_cmd(q_motor, q_urdf):
        if args.dry_run: core.set_gripper(q_urdf)
        else: gripper.command(q_motor)

    def grip_closed_on_plate(gap_mm=None):
        """
        Put the plate's mass into the gravity model, at the pose it actually
        ended up in. This is the operator's point: where the plate sits in the
        jaws is only known AFTER the pick, so it is read from the live tracker
        at the moment the jaws close rather than taken from the taught grasp.
        """
        if grav is None or args.no_plate_mass:
            return
        age = None if last_msg_s is None else time.perf_counter() - last_msg_s
        ok = (last_msg is not None and last_msg.get("valid")
              and age is not None and age < POSE_TIMEOUT)
        if ok:
            grav.set_plate_pose(np.array(last_msg["T_cam_obj"]))
            grav.hold_plate(True)
            print(f"\n[ff] plate mass added at the pose it was gripped in"
                  + (f", jaws {gap_mm:.0f} mm" if gap_mm else "")
                  + f" (tracker seq {last_msg.get('seq')})")
        else:
            grav.hold_plate(True)
            print(f"\n[ff] plate mass added, but NO live pose to place it at "
                  f"-- using wherever it was last put. Re-grip in view of the "
                  f"tracker for the right lever arm.")

    def grip_opened():
        if grav is not None and grav.held:
            grav.hold_plate(False)
            print(f"\n[ff] plate mass removed")

    def follow_grip(now_s):
        """
        Keep the gravity model's idea of "holding the plate" tied to what the
        JAWS actually read, not to which key was last pressed.

        Two conditions, both needed. The gap must be in the band where the
        jaws can only be resting on something plate-sized, AND it must have
        stopped moving -- jaws travelling shut pass through that width in a
        fraction of a second, jaws holding the plate sit there. Without the
        second test the model latches mid-travel, which is exactly how a
        command to 85% open ended up lifting the arm.
        """
        nonlocal grip_state_since, grip_state_seen, grip_gap_ref
        if grav is None or args.no_plate_mass or args.dry_run:
            return
        gap = jaw_gap_mm(core.grip_q)
        seen, grip_gap_ref = jaws_on_plate(gap, grip_gap_ref)
        if seen != grip_state_seen:
            grip_state_seen, grip_state_since = seen, now_s
        if now_s - grip_state_since < GRIP_DEBOUNCE_S or seen == grav.held:
            return
        if seen:
            grip_closed_on_plate(gap)
        else:
            grip_opened()

    def snapshot(event, extra=None):
        """
        Hand and cube pose at this instant, for one end of a trial.

        The cube goes in the CAMERA frame, which is where the tracker measures it
        and where the pre-grasp goal lives, so the two are directly comparable.
        The hand goes in the PELVIS frame: a hand pose in the camera frame would
        just be the fixed wrist-camera extrinsic and carry no information. The
        cube is also given in the TCP frame, which is the form to compare against
        the goal when asking "where did the gripper actually end up".
        """
        q_now, _ = body.read(timeout=0.2)
        if q_now is None:
            q_now = q_cur
        T_p, T_t, T_c = core.fk_measured(q_now)
        age = None if last_msg_s is None else time.perf_counter() - last_msg_s
        valid = bool(last_msg is not None and last_msg.get("valid")
                     and age is not None and age < POSE_TIMEOUT)
        rec = {
            "event": event,
            "trial": trial_idx,
            "time": datetime.datetime.now().isoformat(timespec="milliseconds"),
            "timestamp": time.time(),
            "arm": core.arm,
            # measured = FK on the real joint angles; cmd = what the IK asked for.
            # They differ by whatever the arm is lagging or sagging by.
            "hand_pelvis": pose_record(np.linalg.inv(T_p) @ T_c),
            "hand_pelvis_cmd": pose_record(np.linalg.inv(core.pelvis_pose())
                                           @ core.tcp_pose()),
            "hand_torso": pose_record(np.linalg.inv(T_t) @ T_c),
            "arm_q_measured": q_now[ARM_MOTORS[core.arm]].tolist(),
            "arm_q_cmd": core.arm_q().tolist(),
            "gripper_gap_mm": jaw_gap_mm(core.grip_q),
            "cube_valid": valid,
            "cube_age_s": age,
        }
        if valid:
            T_co = np.array(last_msg["T_cam_obj"])
            rec["cube_cam"] = pose_record(T_co)                  # vs the goal
            rec["cube_tcp"] = pose_record(T_TCP_CAM @ T_co)      # vs the gripper
            lat, along, rot = grasp_alignment(T_co, T_cam_obj_star,
                                              T_TCP_CAM, T_CAM_TCP)
            rec["error_vs_grasp"] = {"lateral_mm": lat * 1000.0,
                                     "along_mm": along * 1000.0, "rot_deg": rot}
            rec["tracker_seq"] = last_msg.get("seq")
            rec["tracker_quality"] = last_msg.get("quality")
        else:
            rec["cube_reason"] = ("no tracker message yet" if last_msg is None
                                  else last_msg.get("reason", "")
                                  or f"stale by {age:.2f} s")
        rec.update(extra or {})
        return rec

    def write_trial(rec):
        TRIAL_DIR.mkdir(parents=True, exist_ok=True)
        if not trial_log_path.exists():
            header = {"event": "session", "trial": 0,
                      "time": datetime.datetime.now().isoformat(timespec="seconds"),
                      "goal_cam": pose_record(T_cam_obj_star),
                      "goal_cam_untrimmed": pose_record(load_goal()),
                      "standoff_m": args.standoff, "lateral_m": args.lateral,
                      "vertical_m": args.vertical,
                      "note": "cube poses are in the CAMERA frame; hand poses in the "
                              "PELVIS frame (hand-in-camera is the fixed extrinsic)"}
            with open(trial_log_path, "a") as f:
                f.write(json.dumps(header) + "\n")
        with open(trial_log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def mark_trial_start():
        nonlocal trial_idx, trial_open
        trial_idx += 1
        rec = snapshot("trial_start")
        write_trial(rec)
        trial_open = True
        if rec["cube_valid"]:
            e = rec["error_vs_grasp"]
            print(f"\n[trial {trial_idx}] START saved | cube in cam "
                  f"{np.round(np.array(rec['cube_cam']['xyz']) * 1000, 1)} mm | "
                  f"vs grasp: lat {e['lateral_mm']:.1f} mm, along {e['along_mm']:+.1f} mm, "
                  f"rot {e['rot_deg']:.1f} deg  ->  now press 'y'")
        else:
            print(f"\n[trial {trial_idx}] START saved but NO VALID CUBE POSE "
                  f"({rec['cube_reason']}) -- the tracker must be running and seeing "
                  f"the cube, or this trial has no start reference")

    def finish_vs(msg):
        """
        Hand the arm back to teleop, armed to start VS again without restarting
        the script. Every VS exit goes through here so the handoff is identical
        whichever way the run ended.
        """
        nonlocal state_mode, V_cam_cmd, vs_phase, T_filtered, last_valid_s, trial_open
        nonlocal converged_since
        # How the pick ended, in the telemetry itself. The place has always
        # written this; without it the outcome of a pick had to be inferred
        # from where its last frame happened to stop.
        _fin = lambda v: float(v) if np.isfinite(v) else None
        _sigma, _reach = arm_conditioning(core)
        with open(debug_log_path, "a") as f_log:
            f_log.write(json.dumps({
                "timestamp": time.time(), "mode": "pick", "event": "end",
                "outcome": msg, "phase_at_exit": vs_phase,
                "grasp_lateral_mm": _fin(lat_m * 1000.0),
                "grasp_along_mm": _fin(along_m * 1000.0),
                "grasp_rot_deg": _fin(rot_gate),
                "jaw_gap_mm": jaw_gap_mm(core.grip_q),
                "arm_q_cmd": core.arm_q().tolist(),
                "sigma_min": _sigma, "reach_mm": _reach * 1000.0,
                "reach_check": reach_last,
            }) + "\n")
        if trial_open:
            rec = snapshot("trial_end", {
                "outcome": msg,
                "phase_at_exit": vs_phase,
                # GRASP counts: a successful pick now exits from there, not
                # from INSERT. Judged on the same grasp-frame numbers the
                # convergence test uses, or it would disagree with it.
                "converged": bool(vs_phase in ("INSERT", "GRASP")
                                  and np.hypot(lat_m, along_m) < args.converge_pos
                                  and rot_gate < CONVERGENCE_ROT_DEG),
                "grasp_pos_mm": float(np.hypot(lat_m, along_m) * 1000.0),
                "grasp_rot_deg": float(rot_gate),
                "cube_cam_filtered": (None if T_filtered is None
                                      else pose_record(T_filtered)),
                "snaps": n_snaps,
            })
            write_trial(rec)
            trial_open = False
            if rec["cube_valid"]:
                e = rec["error_vs_grasp"]
                print(f"[trial {trial_idx}] END saved | vs grasp: lat "
                      f"{e['lateral_mm']:.1f} mm, along {e['along_mm']:+.1f} mm, "
                      f"rot {e['rot_deg']:.1f} deg  ->  {trial_log_path.name}")
            else:
                print(f"[trial {trial_idx}] END saved (no valid cube pose at exit)")
        state_mode = "TELEOP"
        V_cam_cmd = np.zeros(6)
        vs_phase, T_filtered, last_valid_s = "STANDOFF", None, None
        converged_since = None
        core.anchor()          # teleop target <- where the arm actually is now
        core.reset_posture()   # and stop the IK pulling back to the old posture
        print(f"\n{msg}")
        print("      TELEOP is live again: w/s a/d q/e move, z/x i/k j/l rotate,"
              " v/b gripper.")
        print("      'y' re-arms the pick   'f' arms the place   't' stops"
              "   esc quits.")

    def finish_place(msg):
        """
        The place's equivalent of finish_vs: every exit, good or bad, goes
        through here so the handoff back to teleop is identical whichever way it
        ended -- and so the arm never sits in a half-finished descent with a
        stale goal.
        """
        nonlocal state_mode, V_cam_cmd, place_phase, place_since
        nonlocal T_stem_f, T_stem_latch, T_hole_f, last_hole_s, depth_cmd
        nonlocal place_geo, depth_best, stem_slip_mm, z_hole_retreat, T_tcp_retreat0
        nonlocal mouth_done, settle_since, jam_tries, nudge, retreat_since
        if place_geo is not None:
            with open(debug_log_path, "a") as f_log:
                f_log.write(json.dumps({
                    "timestamp": time.time(), "mode": "place", "event": "end",
                    "outcome": msg, "phase_at_exit": place_phase,
                    "depth_mm": place_geo["depth_m"] * 1000.0,
                    "lateral_mm": place_geo["lateral_m"] * 1000.0,
                    "tilt_deg": place_geo["tilt_deg"],
                    "spin_deg": place_geo["spin_deg"],
                    "rot_deg": place_geo["rot_deg"],
                    "stem_slip_mm": stem_slip_mm,
                    "insert_depth_m": args.insert_depth,
                }) + "\n")
        state_mode = "TELEOP"
        V_cam_cmd = np.zeros(6)
        place_phase, place_since = "HOVER", 0.0
        T_stem_f = T_stem_latch = T_hole_f = None
        last_hole_s, depth_cmd, place_geo = None, 0.0, None
        depth_best, stem_slip_mm = -np.inf, 0.0
        z_hole_retreat, T_tcp_retreat0 = None, None
        mouth_done, settle_since = False, 0.0
        jam_tries, nudge = 0, np.zeros(2)
        retreat_since = None
        core.anchor()          # teleop target <- where the arm actually is now
        core.reset_posture()
        print(f"\n{msg}")
        print("      TELEOP is live again.  'y' pick   'f' place   't' stop"
              "   esc quits.")

    def record():
        nonlocal n_recorded
        q_now, _ = body.read()
        T_p, T_t, T_c = core.fk_measured(q_now)
        g_now = gripper.read()
        rec = core.record(path, dict(
            mode=mode,
            T_pelvis_tcp_measured=(np.linalg.inv(T_p) @ T_c).tolist(),
            T_torso_tcp_measured=(np.linalg.inv(T_t) @ T_c).tolist(),
            measured_body_q=q_now.tolist(),
            gripper_motor_q=None if g_now is None else g_now[0]))
        n_recorded += 1

    print("\n" + KEY_HELP)
    mode = "dry-run" if args.dry_run else "real"
    path = TEACH_DIR / f"{mode}_{core.arm}_{datetime.datetime.now():%Y%m%d_%H%M%S}.jsonl"

    state_mode = "TELEOP"
    T_filtered = None
    V_cam_cmd = np.zeros(6)
    last_valid_s = None            # perf_counter of the last valid pose, None = never
    n_snaps = 0                    # axis relabellings seen from the tracker
    vs_reason = ""                 # the tracker's own explanation when invalid
    err_m, rot_deg = float("nan"), float("nan")
    t_err = np.zeros(3)
    first_cmd = True               # re-sync to the live robot before publishing
    ff_t0 = None                   # when the feed-forward torque started ramping
    grip_state_since, grip_state_seen = 0.0, False
    grip_gap_ref = 0.0             # jaw gap when it was last seen moving
    tau_applied = np.zeros(7)      # slew-limited, so the model can step but the
                                   # motors never see a step
    vs_phase, phase_since = "STANDOFF", 0.0
    lat_m, along_m, rot_gate = float("nan"), float("nan"), float("nan")
    converged_since = None         # when the convergence test first held
    last_msg, last_msg_s = None, None   # newest tracker message, whatever the state
    trial_idx, trial_open = 0, False    # 'm' opens a trial, the VS exit closes it

    # --- place state ----------------------------------------------------------
    # T_stem_f and T_hole_f are filtered and TRUSTED DIFFERENTLY, and the reason
    # is physical, not a tuning choice. The plate is in the jaws, so the stem tip
    # is rigid with the camera: it should be a constant, a slow EMA is the right
    # filter for it, and a stale one is still the truth. The hole is static in
    # the world, so it sweeps across the camera on every arm motion: it needs the
    # normal EMA and a stale one is a lie, which is why only the hole's age can
    # zero the twist.
    place_phase, place_since = "HOVER", 0.0
    T_stem_f, T_stem_latch, T_hole_f = None, None, None
    last_hole_s, depth_cmd, place_geo = None, 0.0, None
    depth_best, depth_stall_s = -np.inf, 0.0
    stem_slip_mm, place_reason = 0.0, ""
    release_at, z_hole_retreat, T_tcp_retreat0 = 0.0, None, None
    mouth_done, settle_since = False, 0.0   # the stop just above the lip
    jam_tries, nudge = 0, np.zeros(2)       # and what a jam does about it
    retreat_since = None                    # dwell before abandoning a descent

    # --- reach estimate: one per episode, shared by the pick and the place ---
    reach_job = None               # the probe in flight, if any
    reach_done = False             # this episode has already asked
    reach_last = None              # its answer, kept for the telemetry

    # --- limits, the push guard, the grip test, the loop's own rate ----------
    vs_clock, hover_clock = PhaseClock(), PhaseClock()   # see PROGRESS_*
    place_live_dt = 0.0            # live time the newest hole pose stood for
    push_since = None              # when a joint first went past --push-limit
    push_armed_at = np.inf         # set on the first command; see first_cmd
    grasp_ref_mm, grasp_since = 0.0, None   # jaws_on_plate() state while closing
    loop_n, loop_mark = 0, time.perf_counter()
    loop_hz, loop_on_batt = float("nan"), False

    def loop_note():
        """Appended to every status line while the loop is running slow."""
        if not loop_hz < loop_warn_hz:           # also false while still NaN
            return ""
        return (f" | LOOP {loop_hz:.0f} Hz, wants ~{0.8*args.rate:.0f}: hand at "
                f"~{100*loop_hz/args.rate:.0f}% speed"
                + (" -- ON BATTERY, plug in" if loop_on_batt else ""))

    def resync_arm(q_meas):
        """
        Move the COMMAND onto the arm: the IK's joint angles become the
        measured ones and the teleop target is re-anchored there. Exactly what
        start-up does before its first command, for the same reason -- so that
        what is sent next is a hold of where the arm is, not a pull towards
        where the IK thought it was. Only the seven arm joints: the waist and
        legs keep the pose they have been holding since start-up.
        """
        qpos = core.cfg.q.copy()
        qpos[core.arm_qadr] = np.asarray(q_meas)[ARM_MOTORS[core.arm]]
        core.cfg.update(qpos)
        core.anchor()
        core.reset_posture()

    try:
        keys.start()
        with open_viewer(core) as viewer:
            next_status = 0.0
            while viewer.is_running() and not keys.finished:
                t0 = time.perf_counter()
                # The loop's real rate, once a second -- see LOOP_WARN_FRACTION.
                loop_n += 1
                if t0 - loop_mark >= 1.0:
                    loop_hz = loop_n / (t0 - loop_mark)
                    loop_n, loop_mark = 0, t0
                    if loop_hz < loop_warn_hz:
                        loop_on_batt = bool(on_battery())

                q_cur, _ = body.read(timeout=1.0)
                if q_cur is None:
                    print("\nrt/lowstate lost for 1 s; stopping")
                    break

                if first_cmd:
                    # release_mode() leaves the arm limp, and building the IK model
                    # and launching the viewer take seconds, during which it sags
                    # under gravity. q_cur/q_hold captured before all that are stale
                    # by then, and the first command would snap the arm back to
                    # where it used to be. Re-sync to where it ACTUALLY is now, so
                    # the first command is a true hold however long start-up took.
                    drift = np.abs(q_cur - q_startup)
                    core.set_body_joints(q_cur, include_arm=True)
                    core.reset_posture()
                    core.anchor()
                    q_hold = q_cur.copy()
                    first_cmd = False
                    # The push guard waits out the torque ramp: until gravity
                    # compensation is fully in, the arm legitimately sags most
                    # of its unaided 6-7 deg from this first command.
                    push_armed_at = time.perf_counter() + 1.0 + (
                        args.ff_ramp if grav is not None else 0.0)
                    arm_drift = float(drift[ARM_MOTORS[core.arm]].max())
                    print(f"[sync] re-read the robot before the first command; it "
                          f"drifted {arm_drift:.3f} rad ({np.degrees(arm_drift):.1f} deg) "
                          f"on the {core.arm} arm, {float(drift.max()):.3f} rad worst joint, "
                          f"while starting up")
                    if arm_drift > 0.05:
                        print(f"[sync] that sag would have been commanded away as a jolt; "
                              f"holding the current pose instead")
                elif args.live_body:
                    # Re-reading the waist every iteration feeds its encoder
                    # noise straight into the arm. p_t/R_t are targets in the
                    # model's WORLD frame, so when the waist reading twitches
                    # the whole shoulder moves under them and the IK swings the
                    # arm to put the TCP back -- real arm motion caused by a
                    # number, not by the robot moving. teleop/r2_pbvs_gantry.py
                    # already guards against exactly this ("set the body joints
                    # ONCE... prevents torso encoder noise from causing the IK
                    # solver to vibrate the arm") and this runner did not.
                    #
                    # It fits what the operator sees -- the hand creeping while
                    # teleop sits idle with no key pressed -- and what the
                    # 2026-11-19 15:57 telemetry shows: at the mouth, commanded
                    # and actual motion correlate at 0.03, with 0.113 mm rms
                    # per frame of camera motion that no command accounts for.
                    # That is ~3 mm/s of uncommanded drift at 28 fps, which is
                    # the same order as the whole lateral error being chased.
                    #
                    # Frozen by default. --live-body restores the old behaviour
                    # if the robot's base genuinely moves during a run.
                    core.set_body_joints(q_cur, include_arm=False)
                
                # Drain the tracker once per iteration whatever state we are in.
                # It used to be read only inside the VS branch, which left teleop
                # with no cube pose to record, and CONFLATE means we always get the
                # newest message rather than a backlog.
                msg = None
                while True:
                    try:
                        msg = socket.recv_json(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                if msg is not None:
                    last_msg, last_msg_s = msg, time.perf_counter()

                follow_grip(time.perf_counter())

                taps, held, commands = keys.poll()
                
                for c in commands:
                    if handle_common_key(
                            core, c, record,
                            lambda: (gripper_cmd(DEX1_OPEN, GRIP_OPEN), grip_opened()),
                            lambda: (gripper_cmd(DEX1_CLOSED, GRIP_CLOSED),
                                     grip_closed_on_plate())):
                        pass
                    elif c == "y":
                        if state_mode == "PLACE":
                            # Switching servos mid-place would leave the arm
                            # driving at the pre-grasp goal with the plate still
                            # in the hole. Stop it deliberately first.
                            print("\n[VS] the place is still running -- 't' first.")
                        elif state_mode != "VS":
                            print("\n\n>>> ACTIVATING VISUAL SERVOING (Diagnostic Mode) <<<")
                            state_mode = "VS"
                            T_filtered, last_valid_s, n_snaps = None, None, 0
                            V_cam_cmd = np.zeros(6)
                            # Always re-enter through the standoff, never straight
                            # into an insertion left over from a previous run.
                            vs_phase, phase_since = "STANDOFF", time.perf_counter()
                            vs_clock.start(phase_since)
                            reach_job, reach_done, reach_last = None, False, None
                    elif c == "f":
                        if state_mode == "VS":
                            print("\n[PLACE] the pick is still running -- 't' "
                                  "first, grip, then 'f'.")
                        elif state_mode != "PLACE":
                            # A tracker with no "fixture" key is the plate-only
                            # runner. It is the likeliest way to start a place
                            # that can never arm, and it looks exactly like a
                            # fixture the camera cannot find, so say which it is.
                            if last_msg is not None and "fixture" not in last_msg:
                                print("\n[PLACE] the tracker on 5555 publishes no "
                                      "'fixture': that is the plate-only runner, "
                                      "which cannot see the hole.\n"
                                      "        Run third_party/FoundationPose/"
                                      "fp_realsense_tibial_plate_fixture.py instead.")
                            else:
                                print("\n\n>>> ACTIVATING PLACE "
                                      "(stem -> fixture hole) <<<")
                                state_mode = "PLACE"
                                place_phase = "HOVER"
                                place_since = time.perf_counter()
                                T_stem_f = T_stem_latch = T_hole_f = None
                                last_hole_s, depth_cmd, place_geo = None, 0.0, None
                                depth_best, stem_slip_mm = -np.inf, 0.0
                                mouth_done = args.mouth_depth <= 0.0
                                settle_since = 0.0
                                jam_tries, nudge = 0, np.zeros(2)
                                retreat_since = None
                                V_cam_cmd = np.zeros(6)
                                hover_clock.start(place_since)
                                reach_job, reach_done, reach_last = None, False, None
                                gap = jaw_gap_mm(core.grip_q)
                                if gap > PLACE_OPEN_WARN_MM:
                                    print(f"[PLACE] the jaws read {gap:.0f} mm "
                                          f"open -- is the plate actually held? "
                                          f"Everything below assumes it is rigid "
                                          f"in the gripper.")
                    elif c == "m":
                        mark_trial_start()
                    elif c == "t":
                        # Was `!= "VS"`, which only let you stop VS when you were
                        # already out of it -- ESC was the only way to leave a servo.
                        if state_mode == "VS":
                            finish_vs(">>> VISUAL SERVOING STOPPED BY OPERATOR <<<")
                        elif state_mode == "PLACE":
                            finish_place(">>> PLACE STOPPED BY OPERATOR <<<")

                # REACH ESTIMATE -- pick up the probe's answer when it lands and
                # print it. One line, and that is all it does: see the note
                # above REACH_SHORT_MM for why it no longer stops anything.
                if reach_job is not None and reach_job.result is not None:
                    job, reach_job = reach_job, None
                    if job.mode != state_mode:
                        pass                    # that episode has already ended
                    elif "error" in job.result:
                        print(f"\n[REACH] the estimate itself failed "
                              f"({job.result['error']}) -- carrying on without it")
                    else:
                        reach_last = job.result
                        level, why = reach_verdict(job.result)
                        flag = {"short": "note", "marginal": "MARGINAL",
                                "ok": "ok"}[level]
                        print(f"\n[REACH] {flag}: {job.what} {why}.")

                # TELEOP STATE
                if state_mode == "TELEOP":
                    core.apply(core.dt, held, taps)
                    track = float(np.abs(q_cur[ARM_MOTORS[core.arm]] - core.arm_q()).max())
                    if (now := time.perf_counter()) >= next_status:
                        warn = "  TRACKING!" if track > TRACK_WARN and not args.dry_run else ""
                        print("\r" + core.status(n_recorded, f" | real-vs-cmd {track:.2f} rad{warn}{loop_note()}"), end="", flush=True)
                        next_status = now + 0.2

                # VISUAL SERVOING STATE
                elif state_mode == "VS":
                    now_s = time.perf_counter()
                    if vs_phase == "GRASP":
                        # No vision, no twist: the arm is parked and the only
                        # thing left is to watch the jaws arrive.
                        V_cam_cmd = np.zeros(6)
                        gap = jaw_gap_mm(core.grip_q)
                        # Gripped = the jaws have STOPPED, at a width only the
                        # plate gives them. Not "reached --grasp-gap": they are
                        # sent to 73.4 mm and the plate stops them at about
                        # 75.3, which the old +/-1.5 mm test missed three
                        # times running. See GRASP_GAP_MM.
                        on_plate, grasp_ref_mm = jaws_on_plate(gap, grasp_ref_mm)
                        if not on_plate:
                            grasp_since = None
                        elif grasp_since is None:
                            grasp_since = now_s
                        if (grasp_since is not None
                                and now_s - grasp_since >= GRIP_DEBOUNCE_S):
                            finish_vs(f"[SUCCESS] Pre-grasp reached and gripped: "
                                      f"jaws stopped at {gap:.1f} mm on a 72.2 mm "
                                      f"plate.")
                        elif now_s - phase_since > GRASP_TIMEOUT_S:
                            finish_vs(f"[VS] closed for {GRASP_TIMEOUT_S:.0f} s and "
                                      f"the jaws read {gap:.1f} mm, which is not "
                                      f"stopped on the plate "
                                      f"({PLATE_GRIP_GAP_MM[0]:.0f}-"
                                      f"{PLATE_GRIP_GAP_MM[1]:.0f} mm and still). "
                                      + ("They have not moved: either the gripper "
                                         "did not close or its state is not "
                                         "arriving. " if gap > PLACE_OPEN_WARN_MM
                                         else "Either they are on something they "
                                         "should not be, or the plate is not where "
                                         "the goal says. ")
                                      + "Arm is holding.")
                        elif now_s >= next_status:
                            next_status = now_s + 0.2
                            print(f"\r[VS GRASP   ] jaws {gap:6.1f} mm -> "
                                  f"{args.grasp_gap:.1f} mm   ", end="", flush=True)
                    elif msg is not None:
                        vs_reason = msg.get("reason", "")
                        if msg.get("valid"):
                            T_raw = np.array(msg["T_cam_obj"])
                            # How long the PREVIOUS pose was actually served
                            # for: the gap to this one, but no more than
                            # POSE_TIMEOUT, past which the twist was zeroed and
                            # the arm was waiting rather than servoing. This is
                            # the time the phase limits count.
                            live_dt = (0.0 if last_valid_s is None else
                                       min(now_s - last_valid_s, POSE_TIMEOUT))

                            # The tracker relabels the cube's axes to whichever face
                            # is nearest. That steps the pose by up to 90 deg, and
                            # filtering across it blends two symmetry branches into a
                            # rotation that is neither. Restart the filter instead.
                            if msg.get("snapped"):
                                T_filtered = None
                                n_snaps += 1
                                # A 90 deg goal step while the jaws already straddle
                                # the cube would have the arm reorient in place,
                                # inside the envelope. Back out and re-aim instead.
                                if vs_phase == "INSERT":
                                    vs_phase, phase_since = "STANDOFF", now_s
                                    vs_clock.start(now_s)
                                    print("\n[VS] axes re-snapped mid-insertion "
                                          "-> backing off to re-align")

                            if T_filtered is None:
                                T_filtered = T_raw.copy()
                            else:
                                T_filtered[:3, 3] = EMA_ALPHA * T_raw[:3, 3] + (1.0 - EMA_ALPHA) * T_filtered[:3, 3]
                                q_raw = R.from_matrix(T_raw[:3, :3]).as_quat()
                                q_prev = R.from_matrix(T_filtered[:3, :3]).as_quat()
                                if np.dot(q_raw, q_prev) < 0: q_raw = -q_raw
                                q_smooth = (1.0 - EMA_ALPHA) * q_prev + EMA_ALPHA * q_raw
                                q_smooth /= np.linalg.norm(q_smooth)
                                T_filtered[:3, :3] = R.from_quat(q_smooth).as_matrix()

                            # REACH: can the arm get to the GRASP at all? Asked
                            # on the first pose of the episode, when the hand
                            # has not started moving and the filter holds one
                            # raw sample -- so pose and arm are simultaneous.
                            # The answer is printed and logged, nothing more.
                            if not reach_done:
                                reach_done = True
                                reach_job = ReachJob(
                                    core, goal_tcp_world(core.tcp_pose(), T_TCP_CAM,
                                                         T_filtered, T_cam_obj_star),
                                    "VS", "the grasp")

                            # Alignment is always judged against the GRASP pose --
                            # the standoff differs from it only by a translation
                            # along the approach, and the clearance envelope was
                            # measured in grasp-relative terms.
                            # lat_m is still computed: it is printed, logged and
                            # saved with every trial, it just does not gate.
                            lat_m, along_m, rot_gate = grasp_alignment(
                                T_filtered, T_cam_obj_star, T_TCP_CAM, T_CAM_TCP)

                            # Rotation only. The plate's standoff carries a
                            # permanent 2.5 mm lateral bias from its +Y sitting
                            # 2.4 deg off the approach, so a lateral gate has to
                            # be set from measured runs, not guessed; until then
                            # it is out of the loop entirely.
                            aligned = rot_gate <= args.gate_rot
                            # ARRIVAL, not just aim. Measured against the standoff
                            # goal itself so the vertical part of the offset counts
                            # too; `along_m` alone would be blind to it.
                            _lat_so, _along_so, _ = grasp_alignment(
                                T_filtered, T_goal_standoff, T_TCP_CAM, T_CAM_TCP)
                            d_standoff = float(np.hypot(_lat_so, _along_so))
                            at_standoff = aligned and d_standoff <= args.standoff_tol

                            # The phase's clock: live time, and the error it is
                            # judged on -- distance to whichever goal this phase
                            # is driving at, plus what is left of the rotation.
                            vs_clock.tick(live_dt, (
                                d_standoff if vs_phase == "STANDOFF"
                                else float(np.hypot(lat_m, along_m)))
                                + PROGRESS_ROT_M_PER_RAD * np.radians(rot_gate))

                            if vs_phase == "STANDOFF":
                                if args.stop_at_standoff and at_standoff:
                                    finish_vs(f"[VS] STOPPED AT STANDOFF: "
                                              f"{along_m*1000:.1f} mm short of the grasp, "
                                              f"{lat_m*1000:.1f} mm lateral, "
                                              f"{rot_gate:.1f} deg.")
                                elif not args.stop_at_standoff and at_standoff:
                                    # Gated on ARRIVING, not merely on being
                                    # aimed. It used to fire on rotation alone,
                                    # which meant the standoff was never reached:
                                    # across four pick runs on 2026-11-20 the
                                    # STANDOFF phase lasted 1.6-2.2 s and INSERT
                                    # then flew the remaining 120-220 mm, hitting
                                    # the 40 mm/s cap every time. The standoff
                                    # existed on paper only.
                                    vs_phase, phase_since = "INSERT", now_s
                                    vs_clock.start(now_s)
                                    # The standoff is a goal too, so the hold
                                    # timer may already be running against it.
                                    # Clear it, or INSERT converges the instant
                                    # it starts, 56 mm from the plate.
                                    converged_since = None
                                    print(f"\n[VS] at the standoff "
                                          f"({d_standoff*1000:.1f} mm from it, "
                                          f"{rot_gate:.1f} deg; lateral "
                                          f"{lat_m*1000:.1f} mm, not gated)"
                                          f" -> straight line in")
                                elif vs_clock.expired(now_s, args.standoff_timeout):
                                    finish_vs(f"[VS] could not reach the standoff: "
                                              f"{vs_clock.why(now_s)} "
                                              f"({d_standoff*1000:.0f} mm from it; "
                                              f"along {along_m*1000:.0f} mm, lateral "
                                              f"{lat_m*1000:.1f} mm, {rot_gate:.1f} deg)."
                                              + reach_note(core))
                            elif rot_gate > args.retreat_rot:
                                vs_phase, phase_since = "STANDOFF", now_s
                                vs_clock.start(now_s)
                                print(f"\n[VS] rotation lost while inserting "
                                      f"({rot_gate:.1f} deg; lateral "
                                      f"{lat_m*1000:.1f} mm, not gated)"
                                      f" -> backing off")

                        # The phase decision above may have ended the run through
                        # finish_vs(), which clears T_filtered. There is then no
                        # pose and no goal to servo to on this iteration, and
                        # falling through would hand None to compute_pbvs_twist().
                        if state_mode == "VS" and msg.get("valid"):
                            goal = (T_goal_standoff if vs_phase == "STANDOFF"
                                    else T_cam_obj_star)
                            V_cam_cmd, err_m, rot_deg, t_err = compute_pbvs_twist(
                                T_filtered, goal)
                            # Damp the endgame. Far out this is 1.0 and the
                            # approach runs at full speed; close in it takes
                            # the loop gain back under what the delay allows.
                            if err_m <= args.near_dist:
                                V_cam_cmd = V_cam_cmd * args.near_gain
                            last_valid_s = now_s

                            _sigma, _reach = arm_conditioning(core)
                            _ik_mm, _ik_deg = core.tracking_error()
                            telemetry_entry = {
                                "timestamp": time.time(), "mode": "pick",
                                "t_capture": msg.get("t_capture"),
                                "seq": msg.get("seq"),
                                "snapped": bool(msg.get("snapped")),
                                "quality": msg.get("quality"),
                                "phase": vs_phase,
                                "T_cam_obj_filtered": T_filtered.tolist(),
                                "T_cam_obj_star": T_cam_obj_star.tolist(),
                                "T_goal_active": goal.tolist(),
                                "t_err_cam_mm": (t_err * 1000.0).tolist(),
                                "V_cam_cmd": V_cam_cmd.tolist(),
                                "err_norm_mm": float(err_m * 1000.0),
                                "rot_err_deg": rot_deg,
                                "grasp_lateral_mm": lat_m * 1000.0,
                                "grasp_along_mm": along_m * 1000.0,
                                "grasp_rot_deg": rot_gate,
                                # The pick had none of this, so when the hand
                                # twitched on a gripper command there was
                                # nothing in the log to look at.
                                "jaw_gap_mm": jaw_gap_mm(core.grip_q),
                                "ff_plate_held": (None if grav is None
                                                  else bool(grav.held)),
                                "ff_tau_applied": (None if grav is None
                                                   else tau_applied.tolist()),
                                "arm_cmd_err_each": (
                                    q_cur[ARM_MOTORS[core.arm]] - core.arm_q()).tolist(),
                                # Everything below was missing from the pick
                                # until 2026-11-27, and its absence is why a
                                # pick that froze 23 mm short of the grasp
                                # could not be told apart from one fighting
                                # friction: with no joint angles in the log
                                # there was no way to ask where the arm was.
                                # Same names as the place writes, so one
                                # reader does for both.
                                "ik_failures": int(core.ik_failures),
                                "ik_track_mm": _ik_mm * 1000.0,
                                "ik_track_deg": _ik_deg,
                                "arm_cmd_err_rad": float(np.abs(
                                    q_cur[ARM_MOTORS[core.arm]]
                                    - core.arm_q()).max()),
                                "arm_margin_rad": core.arm_limit_margin(),
                                "waist_q": q_cur[12:15].tolist(),
                                "arm_q_measured":
                                    q_cur[ARM_MOTORS[core.arm]].tolist(),
                                "arm_q_cmd": core.arm_q().tolist(),
                                "ff_tau": (None if grav is None else
                                           np.clip(grav.tau(q_cur) * args.ff_scale,
                                                   -args.ff_max,
                                                   args.ff_max).tolist()),
                                # How close to the edge of its reach the arm
                                # is working: see REACH_SIGMA_* above.
                                "sigma_min": _sigma,
                                "reach_mm": _reach * 1000.0,
                                "reach_check": reach_last,
                                "posture_tracked": not args.no_posture_track,
                                # What the phase limit is being judged on, and
                                # the loop's real rate (None until measured).
                                "phase_live_s": vs_clock.live_s,
                                "phase_stalled_s": vs_clock.stalled_s(),
                                "loop_hz": (loop_hz if np.isfinite(loop_hz)
                                            else None),
                            }
                            with open(debug_log_path, "a") as f_log:
                                f_log.write(json.dumps(telemetry_entry) + "\n")

                            # Only the insertion can converge: at the standoff the
                            # error is measured against a goal 52 mm short of the grasp.
                            # Held, not caught in passing, and judged on the
                            # grasp rather than on the camera's displacement.
                            pos_err = float(np.hypot(lat_m, along_m))
                            if (pos_err < args.converge_pos
                                    and rot_gate < CONVERGENCE_ROT_DEG):
                                if converged_since is None:
                                    converged_since = now_s
                            else:
                                converged_since = None
                            if (vs_phase == "INSERT" and converged_since is None
                                    and vs_clock.expired(now_s, args.insert_timeout)):
                                finish_vs(
                                    f"[VS] INSERT gave up after "
                                    f"{vs_clock.why(now_s)}: grasp is "
                                    f"{pos_err*1000:.1f} mm and {rot_gate:.1f} deg "
                                    f"off, needs {args.converge_pos*1000:.0f} mm and "
                                    f"{CONVERGENCE_ROT_DEG:.0f} deg. The arm is "
                                    f"holding where it is." + reach_note(core))
                            elif (vs_phase == "INSERT" and converged_since is not None
                                    and now_s - converged_since >= CONVERGE_HOLD_S):
                                if args.no_auto_grip:
                                    finish_vs(f"[SUCCESS] Reached pre-grasp: "
                                              f"grasp {pos_err*1000:.1f} mm, "
                                              f"{rot_gate:.1f} deg off "
                                              f"(9.05 mm per side available).")
                                else:
                                    # Hold the arm and close. Servoing stops
                                    # here deliberately: the fingers are about
                                    # to move through the camera's view of the
                                    # plate, and a pose estimate shifting under
                                    # a live loop would move the hand at the
                                    # worst possible moment.
                                    vs_phase, phase_since = "GRASP", now_s
                                    V_cam_cmd = np.zeros(6)
                                    grasp_ref_mm = jaw_gap_mm(core.grip_q)
                                    grasp_since = None
                                    gripper_cmd(gap_to_dex1_motor(args.grasp_gap),
                                                dex1_motor_to_urdf(
                                                    gap_to_dex1_motor(args.grasp_gap)))
                                    print(f"\n[VS] pre-grasp reached: grasp "
                                          f"{pos_err*1000:.1f} mm, {rot_gate:.1f} deg "
                                          f"off -- closing to {args.grasp_gap:.1f} mm "
                                          f"and holding the arm")

                    # Zero-order hold on the last twist, then a hard stop once the
                    # pose goes stale -- whether the tracker fell silent or told us
                    # valid:false. The old code multiplied by 0.9 on every loop
                    # iteration; at 200 Hz against a 30 Hz tracker that is ~0.55 per
                    # frame, so the command sawtoothed and the effective gain was
                    # about 3/4 of the one that was actually tuned.
                    stale_s = np.inf if last_valid_s is None else now_s - last_valid_s
                    if stale_s > POSE_TIMEOUT:
                        V_cam_cmd = np.zeros(6)

                    if (state_mode == "VS" and vs_phase != "GRASP"
                            and now_s >= next_status):
                        next_status = now_s + 0.2
                        if last_valid_s is None:
                            print(f"\r[VS] waiting for a valid pose | {vs_reason[:52]:52s}",
                                  end="", flush=True)
                        else:
                            held_note = ("" if stale_s <= POSE_TIMEOUT else
                                         f" | STALE {stale_s*1000:4.0f} ms -> HOLDING")
                            print(f"\r[VS {vs_phase:8s}] goal err {err_m*1000:5.1f} mm"
                                  f" {rot_deg:5.1f} deg | vs grasp: lat"
                                  f" {lat_m*1000:5.1f} mm  along {along_m*1000:+6.1f} mm"
                                  f"  rot {rot_gate:5.1f} deg"
                                  f" | |v| {np.linalg.norm(V_cam_cmd[:3])*1000:4.0f} mm/s"
                                  f" | snaps {n_snaps}{held_note}{loop_note()}   ",
                                  end="", flush=True)

                    # Map to TCP and solve IK
                    servo_step(core, Ad_tcp_cam, V_cam_cmd,
                               track_posture=not args.no_posture_track)
                    track = float(np.abs(q_cur[ARM_MOTORS[core.arm]] - core.arm_q()).max())

                # PLACE STATE -- the held stem into the fixture's hole
                elif state_mode == "PLACE":
                    now_s = time.perf_counter()
                    place_live_dt = 0.0     # set below if a new hole pose came in
                    if msg is not None:
                        if msg.get("valid") and msg.get("T_cam_stem_tip") is not None:
                            T_s = np.array(msg["T_cam_stem_tip"])
                            T_stem_f = (T_s.copy() if T_stem_f is None else
                                        se3_ema(T_stem_f, T_s, args.stem_alpha))
                            if T_stem_latch is None:
                                T_stem_latch = T_stem_f.copy()
                            stem_slip_mm = 1000.0 * float(np.linalg.norm(
                                T_stem_f[:3, 3] - T_stem_latch[:3, 3]))
                        fx = msg.get("fixture") or {}
                        if fx.get("valid") and fx.get("T_cam_obj") is not None:
                            T_h = np.array(fx["T_cam_obj"])
                            T_hole_f = (T_h.copy() if T_hole_f is None else
                                        se3_ema(T_hole_f, T_h, EMA_ALPHA))
                            # Same accounting as the pick: the previous hole
                            # pose was served for this long, capped at the
                            # point where the twist was zeroed.
                            place_live_dt = (0.0 if last_hole_s is None else
                                             min(now_s - last_hole_s, POSE_TIMEOUT))
                            last_hole_s = now_s

                    # Only the HOLE's age can stop the servo. A stale stem tip is
                    # still the truth -- the plate is rigid with the camera, so
                    # nothing the arm does changes it -- while a stale hole is
                    # wrong by however far the arm has travelled since.
                    hole_stale = np.inf if last_hole_s is None else now_s - last_hole_s
                    ready = (T_stem_f is not None and T_hole_f is not None
                             and hole_stale <= POSE_TIMEOUT)

                    if place_phase in PLACE_ACTIVE:
                        if not ready:
                            V_cam_cmd = np.zeros(6)
                            if T_stem_f is None:
                                place_reason = "no plate pose: " + (
                                    last_msg or {}).get("reason", "?")
                            elif T_hole_f is None:
                                place_reason = "no fixture pose: " + (
                                    (last_msg or {}).get("fixture") or {}
                                ).get("reason", "?")
                            else:
                                place_reason = f"hole stale by {hole_stale*1000:.0f} ms"
                        else:
                            # REACH: judged at the DEEPEST point of the place,
                            # the stem --insert-depth down the hole. That is
                            # the furthest the hand has to go; a hover that is
                            # reachable above an insertion that is not is the
                            # 70 s of retreats place attempt 2 was. Printed
                            # and logged, nothing more.
                            if not reach_done:
                                reach_done = True
                                reach_job = ReachJob(
                                    core, goal_tcp_world(
                                        core.tcp_pose(), T_TCP_CAM, T_hole_f,
                                        hole_goal_for_depth(T_stem_f,
                                                            args.insert_depth)),
                                    "PLACE", "the insertion")

                            geo = stem_vs_hole(T_stem_f, T_hole_f)
                            place_geo = geo
                            engaged = geo["depth_m"] > -args.engage_margin

                            if stem_slip_mm > args.stem_slip:
                                finish_place(
                                    f"[PLACE] ABORTED: the stem tip moved "
                                    f"{stem_slip_mm:.1f} mm in the camera since place "
                                    f"started (limit {args.stem_slip:.0f} mm). It is "
                                    f"rigid with the camera while the plate is held, "
                                    f"so that is the plate shifting in the jaws -- and "
                                    f"the goal is built from where it is held. Re-grip, "
                                    f"then 'f' again.")
                            elif place_phase == "HOVER":
                                # `aligned` says nothing about how far out we are,
                                # so arriving also needs the depth: a well-aimed
                                # arm 200 mm up is not at the hover.
                                aligned = (geo["lateral_m"] <= args.place_gate_lat
                                           and geo["rot_deg"] <= args.place_gate_rot)
                                at_height = (abs(geo["depth_m"] + args.hover)
                                             <= args.place_gate_axial)
                                # The hover's clock: live time, and how far the
                                # stem tip is from the hover point plus what is
                                # left of the rotation.
                                hover_clock.tick(place_live_dt, float(np.hypot(
                                    geo["lateral_m"], geo["depth_m"] + args.hover))
                                    + PROGRESS_ROT_M_PER_RAD
                                    * np.radians(geo["rot_deg"]))
                                if aligned and at_height and args.stop_at_hover:
                                    finish_place(
                                        f"[PLACE] STOPPED AT THE HOVER: depth "
                                        f"{geo['depth_m']*1000:+.1f} mm, lat "
                                        f"{geo['lateral_m']*1000:.2f} mm, tilt "
                                        f"{geo['tilt_deg']:.2f} deg, spin "
                                        f"{geo['spin_deg']:+.2f} deg. The radial "
                                        f"clearance is "
                                        f"{HOLE_RADIUS_MM - STEM_RADIUS_MM:.1f} mm.")
                                elif aligned and at_height:
                                    place_phase, place_since = "DESCEND", now_s
                                    depth_cmd = geo["depth_m"]
                                    depth_best, depth_stall_s = geo["depth_m"], now_s
                                    mouth_done = args.mouth_depth <= 0.0
                                    print(f"\n[PLACE] lined up "
                                          f"{-geo['depth_m']*1000:.0f} mm above the "
                                          f"mouth (lat {geo['lateral_m']*1000:.2f} mm, "
                                          f"tilt {geo['tilt_deg']:.2f} deg, spin "
                                          f"{geo['spin_deg']:+.2f} deg) -> descending "
                                          f"{args.descend_vel*1000:.0f} mm/s, stopping "
                                          f"{args.mouth_depth*1000:.0f} mm above the "
                                          f"mouth to settle")
                                elif hover_clock.expired(now_s, args.place_timeout):
                                    finish_place(
                                        f"[PLACE] could not line up: "
                                        f"{hover_clock.why(now_s)} (depth "
                                        f"{geo['depth_m']*1000:+.1f} mm, lat "
                                        f"{geo['lateral_m']*1000:.2f} mm, rot "
                                        f"{geo['rot_deg']:.2f} deg)."
                                        + reach_note(core))
                            elif place_phase == "MOUTH":
                                retreat_since = None
                                # Hold station just above the lip until the
                                # oscillation has decayed. The four runs that
                                # went in arrived here by luck at 0.17-0.76 mm;
                                # the one that jammed arrived at 2.57 mm. This
                                # is that difference, made deliberate.
                                settled = (geo["lateral_m"] <= args.mouth_gate_lat
                                           and geo["tilt_deg"] <= args.mouth_gate_tilt)
                                if not settled:
                                    settle_since = now_s
                                if settled and now_s - settle_since >= args.settle:
                                    place_phase, place_since = "DESCEND", now_s
                                    mouth_done = True
                                    depth_best, depth_stall_s = geo["depth_m"], now_s
                                    print(f"\n[PLACE] settled at the mouth: lat "
                                          f"{geo['lateral_m']*1000:.2f} mm, tilt "
                                          f"{geo['tilt_deg']:.2f} deg held for "
                                          f"{args.settle:.1f} s -> going in")
                                elif now_s - place_since > args.settle_timeout:
                                    # Climbing 40 mm back to the hover only helps
                                    # if the hover can do better, and it cannot:
                                    # its gate (--place-gate-lat) is LOOSER than
                                    # the mouth's. The 15:57 run spent 8 s here at
                                    # 1.06 mm, gave up, flew back up, came down
                                    # again and settled no better. So only climb
                                    # when the alignment is genuinely bad; if it
                                    # is merely short of the tight gate, say so
                                    # and go in.
                                    if geo["lateral_m"] <= args.place_gate_lat:
                                        place_phase, place_since = "DESCEND", now_s
                                        mouth_done = True
                                        depth_best, depth_stall_s = geo["depth_m"], now_s
                                        print(f"\n[PLACE] did not reach "
                                              f"{args.mouth_gate_lat*1000:.1f} mm in "
                                              f"{args.settle_timeout:.0f} s, but "
                                              f"{geo['lateral_m']*1000:.2f} mm is inside "
                                              f"--place-gate-lat "
                                              f"({args.place_gate_lat*1000:.1f} mm) and "
                                              f"the hover cannot do better -> going in")
                                    else:
                                        place_phase, place_since = "HOVER", now_s
                                        hover_clock.start(now_s)
                                        mouth_done = False
                                        print(f"\n[PLACE] would not settle at the mouth "
                                              f"in {args.settle_timeout:.0f} s (lat "
                                              f"{geo['lateral_m']*1000:.2f} mm, tilt "
                                              f"{geo['tilt_deg']:.2f} deg) -> back up to "
                                              f"the hover to re-aim")
                            else:                                   # DESCEND
                                if (geo["lateral_m"] <= args.place_retreat_lat
                                        and geo["rot_deg"] <= args.place_retreat_rot):
                                    retreat_since = None
                                if geo["depth_m"] > depth_best + JAM_PROGRESS_M:
                                    depth_best, depth_stall_s = geo["depth_m"], now_s
                                reached = (geo["depth_m"]
                                           >= args.insert_depth - INSERT_REACHED_M)
                                stalled = now_s - depth_stall_s > args.jam_timeout
                                deep_enough = (geo["depth_m"]
                                               >= args.min_release_depth)
                                if (not mouth_done
                                        and geo["depth_m"] >= -args.mouth_depth):
                                    place_phase, place_since = "MOUTH", now_s
                                    settle_since = now_s
                                    print(f"\n[PLACE] at the lip "
                                          f"({geo['depth_m']*1000:+.1f} mm) -- holding "
                                          f"for lat <= {args.mouth_gate_lat*1000:.1f} mm "
                                          f"and tilt <= {args.mouth_gate_tilt:.1f} deg, "
                                          f"steady for {args.settle:.1f} s")
                                elif stalled and not deep_enough and jam_tries < args.jam_retries:
                                    # Jammed on the lip but worth another go:
                                    # lift back above the mouth, nudge sideways
                                    # in case the estimate rather than the arm
                                    # is what is off, and re-settle.
                                    jam_tries += 1
                                    ang = np.radians(120.0 * jam_tries)
                                    nudge = args.retry_nudge * np.array(
                                        [np.cos(ang), np.sin(ang)])
                                    place_phase, place_since = "MOUTH", now_s
                                    settle_since, mouth_done = now_s, False
                                    depth_best, depth_stall_s = -np.inf, now_s
                                    print(f"\n[PLACE] stuck on the lip at "
                                          f"{geo['depth_m']*1000:.1f} mm (lat "
                                          f"{geo['lateral_m']*1000:.2f} mm) -- lifting "
                                          f"to the mouth, nudging "
                                          f"({nudge[0]*1000:+.2f}, {nudge[1]*1000:+.2f})"
                                          f" mm, retry {jam_tries}/{args.jam_retries}")
                                elif reached or (stalled and deep_enough):
                                    place_phase, place_since = "RELEASE", now_s
                                    release_at = now_s + args.release_wait
                                    # Latched now, while the hole is still being
                                    # tracked and the plate is still held: after
                                    # the jaws open the hand covers the hole, and
                                    # the retreat must not depend on seeing it.
                                    z_hole_retreat = T_hole_f[:3, 2].copy()
                                    V_cam_cmd = np.zeros(6)
                                    gripper_cmd(DEX1_OPEN, GRIP_OPEN)
                                    grip_opened()
                                    why = ("" if reached else
                                           f" -- it stopped going in "
                                           f"{args.jam_timeout:.0f} s ago, but that "
                                           f"is past --min-release-depth, so this "
                                           f"counts as placed")
                                    print(f"\n[PLACE] {geo['depth_m']*1000:.1f} mm in "
                                          f"of the {SEATED_DEPTH_M*1000:.0f} mm seated "
                                          f"depth (lat {geo['lateral_m']*1000:.2f} mm, "
                                          f"tilt {geo['tilt_deg']:.2f} deg) -- opening "
                                          f"the jaws{why}")
                                elif not engaged and (
                                        geo["lateral_m"] > args.place_retreat_lat
                                        or geo["rot_deg"] > args.place_retreat_rot):
                                    if retreat_since is None:
                                        retreat_since = now_s
                                    elif now_s - retreat_since >= RETREAT_DWELL_S:
                                        place_phase, place_since = "HOVER", now_s
                                        hover_clock.start(now_s)
                                        retreat_since = None
                                        print(f"\n[PLACE] alignment lost before the "
                                              f"stem engaged, and stayed lost for "
                                              f"{RETREAT_DWELL_S:.1f} s (lat "
                                              f"{geo['lateral_m']*1000:.2f} mm, rot "
                                              f"{geo['rot_deg']:.2f} deg) -> back to "
                                              f"the hover")
                                elif stalled:
                                    finish_place(
                                        f"[PLACE] JAMMED on the lip after "
                                        f"{jam_tries} retries: the stem stopped "
                                        f"at {geo['depth_m']*1000:.1f} mm for "
                                        f"{args.jam_timeout:.0f} s, short of the "
                                        f"{args.min_release_depth*1000:.0f} mm that "
                                        f"would count as placed (lat "
                                        f"{geo['lateral_m']*1000:.2f} mm, tilt "
                                        f"{geo['tilt_deg']:.2f} deg). The arm is "
                                        f"holding and STILL GRIPPING the plate; "
                                        f"teleop it back up and out.")

                            if state_mode == "PLACE" and place_phase in PLACE_ACTIVE:
                                if place_phase == "HOVER":
                                    depth_cmd = -args.hover
                                elif place_phase == "MOUTH":
                                    depth_cmd = -args.mouth_depth
                                else:
                                    # The ramp -- and this, not the gain, is what
                                    # sets the descent speed. Clamping it to within
                                    # --descend-lead of where the stem actually is
                                    # is the safety: a stem that stops going in
                                    # stops the goal too, so the command can never
                                    # wind up into a push.
                                    depth_cmd = min(
                                        depth_cmd + args.descend_vel * core.dt,
                                        geo["depth_m"] + args.descend_lead,
                                        args.insert_depth)
                                goal_hole = hole_goal_for_depth(T_stem_f, depth_cmd,
                                                                nudge)
                                V_cam_cmd, err_m, rot_deg, t_err = compute_pbvs_twist(
                                    T_hole_f, goal_hole)
                                # Full authority ONLY at the hover, where there is
                                # room to swing and the whole job is to converge.
                                # From the moment the descent starts the loop is
                                # damped: the 2026-11-19 runs showed it is
                                # under-damped at full gain, and an oscillation
                                # that is harmless 40 mm up is what missed the
                                # hole at the lip. Damping costs convergence
                                # speed, which is why the mouth stop exists --
                                # the descent holds alignment, it does not chase
                                # it.
                                if place_phase != "HOVER":
                                    V_cam_cmd = shape_descent(
                                        V_cam_cmd, T_stem_f, T_hole_f[:3, 2],
                                        args.engage_lat_gain if engaged
                                        else args.descend_lat_gain,
                                        args.engage_rot_gain if engaged
                                        else args.descend_rot_gain)
                                    V_cam_cmd = clamp_twist(V_cam_cmd,
                                                            args.descend_v_max, W_MAX)
                                _sigma, _reach = arm_conditioning(core)
                                with open(debug_log_path, "a") as f_log:
                                    f_log.write(json.dumps({
                                        "timestamp": time.time(), "mode": "place",
                                        "t_capture": (msg or {}).get("t_capture"),
                                        "seq": (msg or {}).get("seq"),
                                        "phase": place_phase,
                                        "engaged": bool(engaged),
                                        "mouth_done": bool(mouth_done),
                                        "jam_tries": jam_tries,
                                        "nudge_mm": (nudge * 1000).tolist(),
                                        "T_cam_stem_tip": T_stem_f.tolist(),
                                        "T_cam_hole": T_hole_f.tolist(),
                                        "T_hole_stem": geo["T_hole_stem"].tolist(),
                                        "T_goal_hole": goal_hole.tolist(),
                                        "depth_mm": geo["depth_m"] * 1000.0,
                                        "depth_cmd_mm": depth_cmd * 1000.0,
                                        "lateral_mm": geo["lateral_m"] * 1000.0,
                                        "tilt_deg": geo["tilt_deg"],
                                        "spin_deg": geo["spin_deg"],
                                        "rot_deg": geo["rot_deg"],
                                        "stem_slip_mm": stem_slip_mm,
                                        "V_cam_cmd": V_cam_cmd.tolist(),
                                        # Execution diagnostics. At the mouth
                                        # the 15:57 run showed a correlation of
                                        # 0.03 between commanded and measured
                                        # motion -- the arm was not following
                                        # the command at all. These four say
                                        # which link is broken: the IK giving
                                        # up, the IK unable to reach its
                                        # target, the real arm lagging the
                                        # command, or a joint against a stop.
                                        "ik_failures": int(core.ik_failures),
                                        "ik_track_mm": core.tracking_error()[0] * 1000,
                                        "ik_track_deg": core.tracking_error()[1],
                                        "arm_cmd_err_rad": float(np.abs(
                                            q_cur[ARM_MOTORS[core.arm]]
                                            - core.arm_q()).max()),
                                        # SIGNED, per joint. The max alone
                                        # cannot tell gravity droop (a
                                        # persistent offset, one sign, growing
                                        # as the arm extends) from noise.
                                        "arm_cmd_err_each": (
                                            q_cur[ARM_MOTORS[core.arm]]
                                            - core.arm_q()).tolist(),
                                        "arm_margin_rad": core.arm_limit_margin(),
                                        "waist_q": q_cur[12:15].tolist(),
                                        "ff_tau": (None if grav is None else
                                                   np.clip(grav.tau(q_cur)
                                                           * args.ff_scale,
                                                           -args.ff_max,
                                                           args.ff_max).tolist()),
                                        "ff_plate_held": (None if grav is None
                                                          else bool(grav.held)),
                                        "ff_tau_applied": tau_applied.tolist(),
                                        "ff_scale": args.ff_scale,
                                        "arm_q_measured":
                                            q_cur[ARM_MOTORS[core.arm]].tolist(),
                                        "arm_q_cmd": core.arm_q().tolist(),
                                        "sigma_min": _sigma,
                                        "reach_mm": _reach * 1000.0,
                                        "reach_check": reach_last,
                                        "posture_tracked":
                                            not args.no_posture_track,
                                        "hover_live_s": hover_clock.live_s,
                                        "hover_stalled_s":
                                            hover_clock.stalled_s(),
                                        "loop_hz": (loop_hz if np.isfinite(loop_hz)
                                                    else None),
                                        "jaw_gap_mm": jaw_gap_mm(core.grip_q),
                                        "err_norm_mm": float(err_m * 1000.0),
                                    }) + "\n")

                    elif place_phase == "RELEASE":
                        V_cam_cmd = np.zeros(6)
                        if now_s >= release_at:
                            place_phase, place_since = "RETREAT", now_s
                            T_tcp_retreat0 = core.tcp_pose()
                            print(f"\n[PLACE] jaws open -> backing off "
                                  f"{args.place_retreat*1000:.0f} mm along the "
                                  f"hole's axis")

                    else:                                           # RETREAT
                        gone = float(np.linalg.norm(core.tcp_pose()[:3, 3]
                                                    - T_tcp_retreat0[:3, 3]))
                        V_cam_cmd = np.zeros(6)
                        if gone >= args.place_retreat:
                            finish_place(
                                f"[PLACE] DONE: released "
                                f"{place_geo['depth_m']*1000:.1f} mm into the hole "
                                f"(lat {place_geo['lateral_m']*1000:.2f} mm, tilt "
                                f"{place_geo['tilt_deg']:.2f} deg), hand backed off "
                                f"{gone*1000:.0f} mm.")
                        elif now_s - place_since > RETREAT_TIMEOUT_S:
                            finish_place(
                                f"[PLACE] released, but the retreat only made "
                                f"{gone*1000:.0f} of {args.place_retreat*1000:.0f} mm "
                                f"in {RETREAT_TIMEOUT_S:.0f} s -- stopped. Check the "
                                f"arm is not against a limit and teleop it clear.")
                        else:
                            # Open loop, and it has to be: the plate is out of the
                            # jaws, so T_cam_stem_tip is no longer rigid with the
                            # camera, and the hand is over the hole. The latched
                            # direction stays correct because this move commands no
                            # rotation -- the camera's orientation does not change,
                            # so a vector written in its frame keeps pointing the
                            # same way in the world.
                            V_cam_cmd[:3] = args.retreat_vel * z_hole_retreat

                    if state_mode == "PLACE" and now_s >= next_status:
                        next_status = now_s + 0.2
                        if place_geo is None:
                            print(f"\r[PLACE {place_phase:7s}] waiting | "
                                  f"{place_reason[:58]:58s}", end="", flush=True)
                        else:
                            pg = place_geo
                            note = ("" if hole_stale <= POSE_TIMEOUT
                                    or place_phase in ("RELEASE", "RETREAT") else
                                    f" | HOLE STALE {hole_stale*1000:4.0f} ms -> HOLDING")
                            print(f"\r[PLACE {place_phase:7s}] depth "
                                  f"{pg['depth_m']*1000:+6.1f} (cmd "
                                  f"{depth_cmd*1000:+6.1f}) mm | lat "
                                  f"{pg['lateral_m']*1000:5.2f} mm | tilt "
                                  f"{pg['tilt_deg']:4.1f} spin {pg['spin_deg']:+6.1f} deg"
                                  f" | |v| {np.linalg.norm(V_cam_cmd[:3])*1000:4.0f} mm/s"
                                  f" | slip {stem_slip_mm:4.1f} mm{note}{loop_note()}   ",
                                  end="", flush=True)

                    servo_step(core, Ad_tcp_cam, V_cam_cmd,
                               track_posture=not args.no_posture_track)
                    track = float(np.abs(q_cur[ARM_MOTORS[core.arm]] - core.arm_q()).max())

                # HARDWARE COMMANDS
                if not args.dry_run:
                    idx = 22 if core.arm == "right" else 15

                    # PUSH GUARD -- before the command is built, so that what
                    # goes out THIS cycle is already the released one. See
                    # PUSH_LIMIT_DEG. It runs in teleop as well: an arm driven
                    # into something by hand winds up exactly the same way.
                    err7 = q_cur[ARM_MOTORS[core.arm]] - core.arm_q()
                    worst = int(np.argmax(np.abs(err7)))
                    off = float(abs(err7[worst]))
                    now_g = time.perf_counter()
                    if off <= push_limit or now_g < push_armed_at:
                        push_since = None
                    elif push_since is None:
                        push_since = now_g
                    if off > TRACK_ABORT or (push_since is not None
                                             and now_g - push_since >= PUSH_HOLD_S):
                        joint = (core.arm_joints[worst].replace(f"{core.arm}_", "")
                                 .replace("_joint", "").replace("_", " "))
                        push_nm = abs(MOTOR_KP[idx + worst] * err7[worst])
                        was = state_mode
                        # Against something, or simply out of travel? See
                        # END_STOP_NEAR_DEG.
                        q_meas_j = float(q_cur[ARM_MOTORS[core.arm]][worst])
                        q_cmd_j = float(core.arm_q()[worst])
                        stopped, limit_j = at_end_stop(
                            q_meas_j, q_cmd_j, *core.arm_range[worst])
                        with open(debug_log_path, "a") as f_log:
                            f_log.write(json.dumps({
                                "timestamp": time.time(),
                                "mode": {"VS": "pick", "PLACE": "place"}.get(
                                    was, "teleop"),
                                "event": "push_stop", "joint": joint,
                                "end_stop": stopped,
                                "q_meas_deg": float(np.degrees(q_meas_j)),
                                "q_cmd_deg": float(np.degrees(q_cmd_j)),
                                "limit_deg": float(np.degrees(limit_j)),
                                "err_deg": float(np.degrees(err7[worst])),
                                "push_nm": float(push_nm),
                                "held_s": (None if push_since is None
                                           else now_g - push_since),
                                "arm_cmd_err_each": err7.tolist(),
                                "arm_q_measured":
                                    q_cur[ARM_MOTORS[core.arm]].tolist(),
                                "arm_q_cmd": core.arm_q().tolist(),
                                "body_mm": core.min_body_distance()[0] * 1000.0,
                            }) + "\n")
                        if off > TRACK_ABORT:
                            # Not a slow wind-up: this much, at once, is a
                            # hard knock or a motor that is not holding.
                            stop_msg = (
                                f"[PUSH] STOPPED: the {joint} joint is suddenly "
                                f"{abs(np.degrees(err7[worst])):.1f} deg from its "
                                f"command (the limit is "
                                f"{np.degrees(TRACK_ABORT):.0f}).\n"
                                f"      Either the arm was knocked or stopped "
                                f"hard, or that motor is not holding. The command "
                                f"has been moved onto\n"
                                f"      the arm so nothing snaps back, and it is "
                                f"being held where it is. Check the arm before "
                                f"going on.")
                        elif stopped:
                            stop_msg = (
                                f"[PUSH] STOPPED: the {joint} joint is at the END "
                                f"OF ITS TRAVEL. It reads "
                                f"{np.degrees(q_meas_j):+.1f} deg and has been "
                                f"{abs(np.degrees(err7[worst])):.1f} deg short of "
                                f"its command ({np.degrees(q_cmd_j):+.1f}) for "
                                f"{now_g - push_since:.1f} s;\n"
                                f"      the model's limit is "
                                f"{np.degrees(limit_j):+.1f}, and the real joint "
                                f"stops before it. Nothing is being touched: the "
                                f"servo was asking for\n"
                                f"      turn the joint does not have (about "
                                f"{push_nm:.0f} Nm into the stop). The command has "
                                f"been moved back onto the arm and it is holding.\n"
                                f"      This pose needs more {joint} than the arm "
                                f"has in this posture: re-pose the arm, or turn or "
                                f"move the part, then press the key again.")
                        else:
                            stop_msg = (
                                f"[PUSH] STOPPED: the {joint} joint has been "
                                f"{abs(np.degrees(err7[worst])):.1f} deg from its "
                                f"command for {now_g - push_since:.1f} s -- about "
                                f"{push_nm:.0f} Nm against whatever it is "
                                f"touching.\n"
                                f"      The arm is pressing on something, most "
                                f"likely its own body. The command has been moved "
                                f"back onto the arm, so it is\n"
                                f"      holding where it is and no longer pushing. "
                                f"Teleop it clear before 'y' or 'f'.")
                        if was == "VS":
                            finish_vs(stop_msg)
                        elif was == "PLACE":
                            finish_place(stop_msg)
                        else:
                            print("\n" + stop_msg)
                        resync_arm(q_cur)
                        push_since = None

                    q_hold[idx:idx+7] = core.arm_q()
                    tau29 = None
                    if grav is not None:
                        # At the MEASURED joint angles, not the commanded ones:
                        # the arm being 7 deg away from its command is the whole
                        # reason this exists, so evaluating gravity at the
                        # command would compute the torque for a pose the arm is
                        # not in.
                        if ff_t0 is None:
                            ff_t0 = time.perf_counter()
                        ramp = min(1.0, (time.perf_counter() - ff_t0)
                                   / max(args.ff_ramp, 1e-6))
                        tau_want = np.clip(grav.tau(q_cur) * args.ff_scale * ramp,
                                           -args.ff_max, args.ff_max)
                        # SLEW, never step. The gravity model can change
                        # discontinuously -- the plate's 150 g appears the
                        # instant the jaws are judged to be holding it, worth
                        # ~0.5 Nm at the shoulder -- and feeding that to the
                        # motors in one cycle lifts the arm. Here it takes
                        # FF_SLEW_NM_PER_S to arrive instead.
                        tau_applied = slew(tau_applied, tau_want,
                                           FF_SLEW_NM_PER_S, core.dt)
                        tau7 = tau_applied
                        tau29 = np.zeros(29)
                        tau29[ARM_MOTORS[core.arm]] = tau7
                    body.send(q_hold, tau29=tau29)
                        
                    # Dex1Gripper.read() -> (motor q, tau_est, age). g[2] is the age
                    # of the state, not a validity flag, so this runs whenever the
                    # state is FRESH -- i.e. on the first cycle the gripper server
                    # publishes. `real` was never imported, so it raised NameError.
                    g = gripper.read()
                    if g is not None and g[2] < GRIPPER_STALE_S:
                        core.set_gripper(dex1_motor_to_urdf(g[0]))
                    # (The old "track > TRACK_ABORT: break" lived here. Leaving
                    # the loop stops the motor commands, and in debug mode that
                    # drops the arm; the push guard above now handles the same
                    # condition by holding instead.)

                viewer.sync()
                time.sleep(max(0.0, core.dt - (time.perf_counter() - t0)))
                
    finally:
        stop_listening()
        gripper.stop()
        
        if args.hold and not args.dry_run:
            print("\n\n[HOLD MODE] ESC pressed. The arm is actively holding its current position.")
            print("Press CTRL+C to terminate the script and release the arm.")
            try:
                while True:
                    body.send(q_hold)
                    time.sleep(core.dt)
            except KeyboardInterrupt:
                print("\nReleasing arm...")
        
        body.release()
        body.close()
        print(f"\nDiagnostics logged to: {debug_log_path}")

if __name__ == "__main__":
    main()