#!/usr/bin/env python3
"""Open scene.xml in the MuJoCo viewer, with a second window showing the right hand camera.

    ~/miniforge3/envs/tv/bin/python g1_tibial_scene/view_scene.py
    ~/miniforge3/envs/tv/bin/python g1_tibial_scene/view_scene.py --snapshot out/   # no GUI
    ~/miniforge3/envs/tv/bin/python g1_tibial_scene/view_scene.py --no-cam-window

The viewer itself is g1_wristcam_scene/view_scene.py pointed at this scene and
its one camera (right_hand_cam). Its keys apply here too. The scene opens at
'home'. To see the camera with the plate held over the fixture, load the 'lifted'
keyframe in the Simulation panel. Group 3 shows the collision hulls, and group 4
the frames (tibial_plate_frame, fixture_frame, right_tcp, right_hand_cam_optical).
render_hand_cam.py saves the same views as images.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from g1_wristcam_scene import view_scene as viewer  # noqa: E402

viewer.SCENE = HERE / "scene.xml"
viewer.CAMS = ("right_hand_cam",)

if __name__ == "__main__":
    viewer.main()
