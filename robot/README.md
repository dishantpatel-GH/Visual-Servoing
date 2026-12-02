# G1 head camera stream

The robot's head D435i, published off the Orin NX as one ZMQ message per frame
carrying aligned colour + depth + intrinsics.

Nothing but `head_cam_server.py` ever opens the camera. Every consumer — the
pose publisher, a viewer, a recorder — subscribes to the stream instead. That
single-owner rule is what makes "camera already occupied" impossible rather
than merely unlikely.

## Measured on this robot

| | |
|---|---|
| resolution | 848x480 colour + depth, aligned, USB 3.2 |
| rate | 30.0 fps, held over 3562 frames |
| bandwidth | 61.7 Mbit/s on the 1 Gbit/s eth0 |
| Jetson cost | 5–6 ms/frame (align + JPEG + lz4), one core |
| camera drops | 0 |
| frames lost in transit | 0 |

## Resolution, and the USB link

**848x480@30 for both colour and depth.** Measured end to end — Jetson encode,
network, and this repo's client, 60 consecutive frames with zero lost:

| colour+depth | fps | bandwidth | encode | HFOV |
|---|---|---|---|---|
| 640x480 | 30 | 35 Mbit/s | 4 ms | 55.8° |
| **848x480** | **30** | **62 Mbit/s** | **5.6 ms** | **70.5°** |
| 1280x720 | 30 | 141 Mbit/s | 12.6 ms | 70.5° |

640x480 is 4:3, and the sensor **crops the width** to produce it — that costs a
quarter of the horizontal field of view, which is the real penalty, not the
pixel count. 848x480 and 1280x720 are both 16:9 full-width and see exactly the
same scene. 720p only adds pixel density, which a 5 mm obstacle voxel grid
cannot use (848x480 already resolves 1.7 mm/px at 1.2 m) and costs 2.3× the
network, so it is available via `--size 1280x720` but is not the default.

> **The USB 2.1 link was a bad enumeration, not the cable.** This camera was
> previously found at `usb_type_descriptor = 2.1`, where colour does not
> advertise 848x480 at all and depth 848x480 caps at 10 fps. That was wrongly
> written up as a permanent property of the robot's internal cabling. A
> `hardware_reset()` renegotiated the link to **USB 3.2** and the full profile
> set came back. If the stats line ever shows `usb=2.1` again, run
> `rs_reset.py` — do not accept the reduced modes.

Every message carries its own `K`, so consumers should read the intrinsics from
the frame rather than hard-coding a resolution; they change with resolution.

## Depth tuning: what was tried and rejected

`--laser-power` and `--preset` exist on the server. Both were swept against a
real scene (the tibial fixture on the table at ~0.6 m) and **both are left at
their defaults**:

| setting | fixture pixels | fixture height | table RMS |
|---|---|---|---|
| default (150 mW, preset 0) | 98% | +21 mm | 2.88 mm |
| laser 360 mW | 98% | +22 mm | 2.76 mm |
| preset 3 High Accuracy | 54% | +15 mm | 2.23 mm |

Laser power does nothing — the emitter was never the limit. High Accuracy
genuinely improves the table plane, but it does so by discarding half the
pixels on the obstacle and reporting the block 6 mm shorter, and losing
obstacle height is the dangerous direction. Use `rs_options.py` to see the
full option list (read-only, but the device must not be held by the server).

## Setup (already done on this robot)

```bash
sudo apt install -y python3.8-venv                      # once
ssh unitree@192.168.123.164 'bash -s' < setup_camenv.sh # builds ~/camenv
scp head_cam_server.py unitree@192.168.123.164:~/
```

`setup_camenv.sh` makes a `--system-site-packages` venv so the apt-built cv2,
numpy, lz4 and PIL are reused, and installs only the two missing pieces
(`pyrealsense2==2.55.1.6486`, `pyzmq`). Undo with `rm -rf ~/camenv`.

The pin matters: PyPI's aarch64 wheels for pyrealsense2 stop at cp38 with
2.55.1.6486, and the robot is on Python 3.8. Anything newer would try a source
build.

## Running

On the robot:

```bash
ssh -n unitree@192.168.123.164 \
  'setsid --fork ~/camenv/bin/python ~/head_cam_server.py --takeover \
   > ~/head_cam.log 2>&1 < /dev/null'
```

On the laptop:

```bash
~/miniforge3/envs/tv/bin/python perception/head_cam_client.py          # viewer
~/miniforge3/envs/tv/bin/python perception/head_cam_client.py --bench  # numbers
```

Or import it:

```python
from perception.head_cam_client import HeadCamReceiver

cam = HeadCamReceiver("tcp://192.168.123.164:5556")
f = cam.recv()
colour, depth_m, K = f["colour"], f["depth"] * f["depth_scale"], f["K"]
```

`recv()` conflates by default, so it always returns the newest frame rather
than working through a backlog — right for servoing. Pass `conflate=False` to
take every frame when recording.

## Always-on

```bash
python3 ~/head_cam_server.py --print-service > ~/.config/systemd/user/head-cam.service
loginctl enable-linger $USER
systemctl --user daemon-reload
systemctl --user enable --now head-cam
journalctl --user -u head-cam -f
```

## The failure modes, and what was actually tested

| Failure | Handling | Tested |
|---|---|---|
| second instance launched | flock'd pidfile; refuses and names the holder, never touches the camera | yes — exits 1 with `pid 8482` |
| want to replace a running one | `--takeover` SIGTERMs the incumbent, waits, then takes it | yes — incumbent logged a clean stop |
| hard kill, no cleanup | kernel drops the flock; restart reopens the camera | yes — `kill -9`, streaming 0.27 s after restart |
| USB port / device node changes | never addressed by `/dev/video*`; looked up by serial through a fresh context each attempt | yes — node moved `video0 -> video6`, stream held, one 3 s dip |
| camera wedged | `hardware_reset()` after two failed opens, i.e. a replug in software; `rs_reset.py` is the manual button | reset path yes, the wedged-open trigger no |
| slow or absent subscriber | PUB with `SNDHWM=4` drops rather than blocking the camera | implicitly |
| colour sensor dropping below 30 fps in dim light | `auto_exposure_priority = 0` | yes — set at startup |

Honest gap: the explicit reconnect path (tear down the pipeline, re-find by
serial, restart) has **not** run yet. The USB reset test was absorbed by
librealsense's own device watcher, so `reconnects` stayed 0. The code is there
and the device-lookup half of it is exercised on every start, but the teardown
half is untested.

## Files

- `robot_info.sh` — read-only probe of the Jetson
- `setup_camenv.sh` — builds `~/camenv`
- `rs_probe.py` — enumerate what the current USB link actually allows
- `rs_reset.py` — software replug
- `head_cam_server.py` — the streamer
- `../perception/head_cam_client.py` — receiver and viewer
