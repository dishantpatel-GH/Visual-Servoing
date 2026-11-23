# G1 visual servoing

Position-based visual servoing on a Unitree G1 with a Dex1-1 gripper. A D405
camera on the right wrist sees the target (a 50 mm green cube). FoundationPose
tracks the cube's pose and publishes it over ZMQ. The servo then drives the
arm to a pre-grasp pose you teach once.

## Setup

1. **Python environment** with `mujoco`, `mink`, `pyzmq`, `opencv-python`,
   `numpy`, `scipy`, and, for the real robot, `unitree_sdk2py`.
   Run every command from the repo root.
2. **FoundationPose** (needed for the real robot only). Clone
   [NVlabs/FoundationPose](https://github.com/NVlabs/FoundationPose) into
   `third_party/FoundationPose/`, keeping the `fp_realsense_*.py` files already
   there, and download its weights into `third_party/FoundationPose/weights/`.
   Then start the container:
   ```bash
   bash perception/run_fpose_container.sh
   ```
   If the repo isn't at `/home/dishant/Documents/Mujoco_VS`, change `ROOT` at
   the top of that script first.
3. **Scene files.** The scenes in `sim/` hold absolute mesh paths. If the repo
   is somewhere else, rebuild the robot scene:
   ```bash
   python teleop/make_g1_dex1_urdf.py && python teleop/build_teleop_scene.py
   ```

## Run on the robot

Plug in the wrist D405, put the robot on the gantry, and keep the e-stop in
reach.

1. **Start the cube tracker.** It publishes the pose on `tcp://*:5555`:
   ```bash
   docker exec -it foundationpose_vs python fp_realsense_direct.py
   ```
2. **Teach the goal (once per object).** Put the gripper at the pre-grasp pose
   next to the cube, then run this and press `r`:
   ```bash
   python teach_pregrasp.py cube
   ```
   The goal is saved to `data/teach/pregrasp_goal_cube.json`. Each object gets
   its own file, named after it, so teaching one never overwrites another —
   `python teleop/goals.py` lists the objects and which ones are taught.
3. **Run the servo** — one runner per object, each pinned to that object's goal:
   ```bash
   python teleop/combined_vs_teleop.py --debug --hold      # cube
   python teleop/tibial_base_plate_VS.py --debug --hold    # tibial base plate
   ```
   Keep keyboard focus on the terminal. Teleop is live at start:
   - `w/s a/d q/e` move the gripper; `z/x i/k j/l` rotate it.
   - `v/b` open and close the gripper.
   - `y` starts visual servoing, `t` stops it, and `esc` quits.

   To check the robot connection first, run the same command with
   `--check-real` (prints the robot's mode and pose, then exits) or
   `--dry-run` (reads the robot, sends nothing). The DDS network interface
   defaults to `eno1`; change it with `--network`.

## Run in simulation

This uses simulated perception, with noise, latency and dropouts:

```bash
python scripts/run_servo.py              # one run
python scripts/run_servo.py --perfect    # no noise, as a sanity check
python scripts/run_servo.py --trials 20  # randomised starts, with stats
```

The scene, `sim/g1_vs_scene.xml`, uses Unitree's G1 meshes. To rebuild it,
clone [unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros)
into `assets/_unitree_ros/`, then run:

```bash
python scripts/build_scene.py && python scripts/solve_ready_pose.py
```
