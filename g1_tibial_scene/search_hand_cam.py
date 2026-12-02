#!/usr/bin/env python3
"""Search for the best placement of the hand-facing camera (right_hand_cam).

    ~/miniforge3/envs/tv/bin/python g1_tibial_scene/search_hand_cam.py [--out DIR]

The camera is placed in the mount's terms (build_scene.hand_cam_T):
  L      camera centre ahead of the mount centre (build_scene.MOUNT_X, the middle
         of the base just after the Dex1 neck's notches), along the gripper axis  <= 240 mm
  H      camera centre above the gripper axis                                <= 92 mm
  pitch  optical axis below the gripper axis, looking back towards the jaws
  portrait / landscape

Rules, all judged in the 'lifted' keyframe (plate held 30 mm above its seat):
  pitch  For each (L, H), the camera is tilted down as far as it can go while the
         whole plate is still in frame. The far edge of the plate (towards the
         hand) then sits MARGIN_PX inside the top of the image, so the image
         shows the plate and the table, and as little of the hand as possible.
  must   - the stem's round tip (plate below z = -25 mm) and the pocket (inside
           the fixture's cut-out, below its top face) cover at least MIN_STEM_PX /
           MIN_POCKET_PX pixels
         - while descending with the plate in hand, the whole plate is in frame
         - the housing stays >= CLEAR_M from the hand, the plate, the fixture and
           the table, both when lifted and when gripping the seated plate
         - the top of the image points below the horizontal, so a mount arm
           running back to the base at the camera's height stays out of view
  score  the share of the image that is table, floor and fixture (more is
         better); then a shorter, lower arm (less wobble)

Writes DIR/grid.csv (every placement tried), and for each pick DIR/{name}.png:
the gripper from outside, the camera's view lifted (plate in hand 30 mm above its
seat), and its view on the way down (plate in hand 60 mm above its seat). It also writes
DIR/summary.png, all picks side by side.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_scene as bs  # noqa: E402
from render_hand_cam import draw_view, intrinsics  # noqa: E402

CAM = "right_hand_cam"
L_MAX, H_MAX = 0.240, 0.092
# Nothing ahead of x = 165 mm from the Dex1 face sees both stem and pocket (tray and
# frame get in the way), so the grid starts a little before that.
L_MIN = 0.150 - bs.MOUNT_X
MARGIN_PX = 12
MIN_STEM_PX, MIN_POCKET_PX = 500, 300     # lower stem (z < STEM_LOW_Z), pocket interior
STEM_LOW_Z = -0.025                        # below the fins: the round tip, 14 mm of it
CLEAR_M = 0.005
DESCEND_M = 0.060

# Candidates rendered after the grid, all landscape. Chosen on 2026-11-12, when L was
# measured from a clamp at x = 5 mm, right at the wrist. These are the same physical
# camera spots, with L re-measured from the mount centre on the neck (build_scene.
# MOUNT_X, 27.6 mm), so each L is 22.6 mm less than it was then. The user liked B and D.
# Portrait never beat landscape: the narrow side across the fixture sees less table.
# Table share depends almost only on how far out the camera is. At a given L, a
# lower camera loses about 1 point of table but sees about twice the stem and
# pocket, because it looks under the lifted stem into the pocket.
_SHIFT = bs.MOUNT_X * 1000 - 5.0         # mm the reference moved since 2026-11-12
# (name, L mm, H mm, pitch deg or None to solve it by the far-edge rule)
PICKS = [(name, L_then - _SHIFT, H, None) for name, L_then, H in (
    ("A_old_mount_spot", 212.9, 81.4),  # the STEP mount as drawn at the wrist, re-aimed
    ("C_far_low", 240, 44),             # ~1 point less table than B, ~2x the stem and pocket
    ("E_short", 185, 56),               # 55 mm closer than B
)]                                      # (L as measured on 2026-11-12, from x = 5 mm)
# B and D, the user's two favourites, in whole mm and degrees for building the mount
# (2026-11-13).
# B: was L 217.4 / H 92 / 58 deg. The user wanted H under 80 and accepted the
#    0.3-point loss of table/floor to get 217 / 80 / 55: 90.1 % vs 90.4 %, a little
#    more of the stem and pocket. 55 deg is the most the far-edge rule allows at
#    217 / 80, so the plate's far edge is 12 px inside the top of the frame, and
#    only ~2 px inside if the real mount comes out 1 deg steeper. 54 deg gives more
#    room (still checked by search_hand_cam).
#    With L free up to 240, the best under H 80 was 240 / 73 / 50 deg (92.6 %).
# D: 187.4 -> 187 / 44. The rule allows up to 46.75 deg; rounded DOWN to 46, the
#    far edge stays 21 px inside, and 10 px inside if the mount is 1 deg steeper.
PICKS += [
    ("B_most_table", 217, 80, 55.0),    # most table/floor of the 2026-11-12 limits, H kept under 80
    ("D_mid", 187, 44, 46.0),           # 30 mm closer than B
    # F: asked for by the user (2026-11-13). The rule allows 53.75 deg; 53 keeps the
    #    far edge 20 px in (9 px if the mount is 1 deg steeper); 54 would cut it.
    ("F_205_70", 205, 70, 53.0),        # 12 mm closer and 10 mm lower than B
]
PICKS.sort()


class Rig:
    """The scene with the hand camera movable, and the states it is judged in."""

    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(bs.OUT_XML))
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.cam_body = m.body(f"{CAM}_optical").id
        self.cid = m.camera(CAM).id
        self.W, self.H = m.cam_resolution[self.cid]
        self.K = intrinsics(m, self.cid)
        self.housing = m.geom("right_hand_d405_housing").id
        self.plate_b, self.fix_b = m.body("tibial_plate").id, m.body("fixture").id

        def tree(g):
            return m.body_rootid[m.geom_bodyid[g]] == m.body("pelvis").id
        self.cat = np.full(m.ngeom, 0)          # 0 robot, 1 plate, 2 fixture, 3 table, 4 floor
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            self.cat[g] = (1 if b == self.plate_b else 2 if b == self.fix_b
                           else 3 if b == m.body("table").id else 4 if g == m.geom("floor").id
                           else 0 if tree(g) else 3)
        self.obstacles = [g for g in range(m.ngeom) if g != self.housing and
                          (m.geom_contype[g] or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE)]

        # States, all with the jaws closed on the plate as in 'lifted':
        #   lifted   the keyframe, plate held 30 mm above its seat
        #   grasp    same grip, plate seated (the lowest the hand goes)
        #   descend  same grip, plate held DESCEND_M above its seat, on the way down to it
        self.q = {"lifted": m.key("lifted").qpos.copy()}
        home = m.key("home").qpos.copy()
        adr = m.jnt_qposadr[m.joint("tibial_plate_free").id]
        seat_T = bs.pose(mujoco_quat_to_mat(home[adr + 3:adr + 7]), home[adr:adr + 3])
        for name, dz in (("grasp", 0.0), ("descend", DESCEND_M)):
            T_plate = seat_T.copy()
            T_plate[2, 3] += dz
            T_tcp = T_plate @ np.linalg.inv(bs.T_tcp_plate())
            q, e_mm, e_deg = bs.solve_ik(m, self.q["lifted"], "right_tcp", T_tcp, bs.RIGHT_ARM)
            assert e_mm < 0.1, f"{name}: IK {e_mm:.2f} mm"
            if dz == 0.0:
                q[adr:adr + 7] = home[adr:adr + 7]          # seated, where it settled
            else:
                q[adr:adr + 3] = T_plate[:3, 3]             # in the jaws
                mujoco.mju_mat2Quat(q[adr + 3:adr + 7], T_plate[:3, :3].ravel())
            self.q[name] = q

        # Plate rim outline (rim top, z > -1 mm) in the plate frame, for the pitch rule.
        mesh = trimesh.load(bs.MESHES / f"{bs.PLATE}.stl", force="mesh")
        self.rim = mesh.vertices[mesh.vertices[:, 2] > -0.001]
        self.renderer = mujoco.Renderer(m, self.H, self.W)

    def set_state(self, name):
        self.d.qpos[:] = self.q[name]
        mujoco.mj_forward(self.m, self.d)

    def place(self, T_d_opt):
        mujoco.mju_mat2Quat(self.m.body_quat[self.cam_body], T_d_opt[:3, :3].ravel())
        self.m.body_pos[self.cam_body] = T_d_opt[:3, 3]
        mujoco.mj_forward(self.m, self.d)

    def world_T_dex1(self):
        b = self.m.body("right_dex1_base_link").id
        return bs.pose(self.d.xmat[b].reshape(3, 3), self.d.xpos[b])

    def project(self, T_w_opt, pts_w):
        fx, fy, cx, cy = self.K
        pc = (pts_w - T_w_opt[:3, 3]) @ T_w_opt[:3, :3]
        return np.c_[fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy, pc[:, 2]]

    def solve_pitch(self, L, H, portrait):
        """The largest pitch (most downward) that keeps the whole rim MARGIN_PX inside the frame."""
        self.set_state("lifted")
        Tp = bs.pose(self.d.xmat[self.plate_b].reshape(3, 3), self.d.xpos[self.plate_b])
        rim_w = self.rim @ Tp[:3, :3].T + Tp[:3, 3]
        T_wd = self.world_T_dex1()
        best = None
        for p in np.arange(0.0, 90.01, 0.25):
            uvz = self.project(T_wd @ bs.hand_cam_T(L, H, p, portrait), rim_w)
            if (uvz[:, 2] <= 0).any():
                continue
            u, v = uvz[:, 0], uvz[:, 1]
            inside = (u >= MARGIN_PX).all() and (u <= self.W - 1 - MARGIN_PX).all() and \
                     (v >= MARGIN_PX).all() and (v <= self.H - 1 - MARGIN_PX).all()
            if inside:
                best = p
        return best

    def render(self, kind):
        r = self.renderer
        if kind == "depth":
            r.enable_depth_rendering()
        elif kind == "seg":
            r.enable_segmentation_rendering()
        r.update_scene(self.d, camera=CAM)
        img = r.render().copy()
        r.disable_depth_rendering()
        r.disable_segmentation_rendering()
        return img

    def clearance(self):
        fromto = np.zeros(6)
        return min(mujoco.mj_geomDistance(self.m, self.d, self.housing, g, 0.05, fromto)
                   for g in self.obstacles)

    def evaluate(self, L, H, portrait, pitch=None):
        """Score one placement. pitch=None tilts it by the far-edge rule; a given
        pitch (e.g. rounded for a real mount) must not exceed what the rule allows."""
        row = dict(L_mm=L * 1000, H_mm=H * 1000, portrait=int(portrait))
        p_max = self.solve_pitch(L, H, portrait)
        if p_max is None:
            return row | dict(ok=0, why="plate does not fit in frame")
        p = p_max if pitch is None else pitch
        if p > p_max:
            return row | dict(ok=0, why=f"pitch {p} deg cuts the plate's far edge (max {p_max})")
        T = bs.hand_cam_T(L, H, p, portrait)
        self.place(T)
        row["pitch_deg"], row["pitch_max_deg"] = p, p_max
        # The angle of the upward-most ray below the horizontal, in the gripper frame.
        fx, fy, cx, cy = self.K
        corners = [(0, 0), (self.W, 0), (0, self.H), (self.W, self.H)]
        rays = [T[:3, :3] @ np.array([(u - cx) / fx, (v - cy) / fy, 1]) for u, v in corners]
        row["top_ray_deg"] = min(np.degrees(np.arctan2(-r[2], np.hypot(r[0], r[1]))) for r in rays)

        clear = {}
        for state in ("grasp", "lifted"):
            self.set_state(state)
            clear[state] = self.clearance()
        row["clear_mm"] = min(clear.values()) * 1000

        self.set_state("lifted")
        seg, depth = self.render("seg"), self.render("depth")
        gid = seg[..., 0]
        valid = (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & (gid >= 0)
        cat = np.where(valid, self.cat[np.clip(gid, 0, None)], 5)        # 5 = background
        n = cat.size
        for k, name in enumerate(("hand", "plate", "fixture", "table", "floor", "sky")):
            row[f"{name}_pct"] = 100 * np.count_nonzero(cat == k) / n
        row["table_floor_pct"] = row["table_pct"] + row["floor_pct"] + row["fixture_pct"]

        # Back-project plate and fixture pixels into their own frames.
        vv, uu = np.nonzero(cat <= 2)
        z = depth[vv, uu]
        T_wo = bs.pose(self.d.xmat[self.cam_body].reshape(3, 3), self.d.xpos[self.cam_body])
        pc = np.c_[(uu - cx) / fx * z, (vv - cy) / fy * z, z]
        pw = pc @ T_wo[:3, :3].T + T_wo[:3, 3]
        c = cat[vv, uu]

        def local(body, k):
            return (pw[c == k] - self.d.xpos[body]) @ self.d.xmat[body].reshape(3, 3), pw[c == k]

        pl, pl_w = local(self.plate_b, 1)
        stem = pl[:, 2] < -0.007                              # below the tray: stem and fins
        fx_l, _ = local(self.fix_b, 2)
        pocket = ((fx_l[:, 2] < -0.0225) & (np.abs(fx_l[:, 0]) < 0.017) &
                  (fx_l[:, 1] > -0.004) & (fx_l[:, 1] < 0.015))   # inside the pocket, not the block's sides
        row["stem_px"], row["pocket_px"] = int(stem.sum()), int(pocket.sum())
        row["stem_low_px"] = int((pl[:, 2] < STEM_LOW_Z).sum())  # the round tip that goes in first
        row["stem_dist_mm"] = (float(np.linalg.norm(pl_w[stem].mean(0) - T_wo[:3, 3])) * 1000
                               if stem.any() else 0.0)

        # Descending with the plate in hand: the whole plate must be in frame there too.
        self.set_state("descend")
        Tp = bs.pose(self.d.xmat[self.plate_b].reshape(3, 3), self.d.xpos[self.plate_b])
        T_wo = bs.pose(self.d.xmat[self.cam_body].reshape(3, 3), self.d.xpos[self.cam_body])
        uvz = self.project(T_wo, self.rim @ Tp[:3, :3].T + Tp[:3, 3])
        row["descend_plate_in_frame"] = int((uvz[:, 2] > 0).all() and (uvz[:, 0] >= 0).all() and
                                            (uvz[:, 0] < self.W).all() and (uvz[:, 1] >= 0).all() and
                                            (uvz[:, 1] < self.H).all())

        fails = []
        if row["stem_low_px"] < MIN_STEM_PX:
            fails.append("stem")
        if not row["descend_plate_in_frame"]:
            fails.append("descend")
        if row["pocket_px"] < MIN_POCKET_PX:
            fails.append("pocket")
        if row["clear_mm"] < CLEAR_M * 1000:
            fails.append("collides")
        if row["top_ray_deg"] < 2.0:
            fails.append("looks above horizontal")
        return row | dict(ok=int(not fails), why=" ".join(fails))


def mujoco_quat_to_mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def label(img, text, y=26, scale=0.65):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def show(rig, row, title):
    """[outside view | lifted view | descend view] for one placement, each 848x480."""
    L, H, portrait = row["L_mm"] / 1000, row["H_mm"] / 1000, bool(row["portrait"])
    rig.place(bs.hand_cam_T(L, H, row["pitch_deg"], portrait))
    tiles = []
    for state in ("lifted", "descend"):
        rig.set_state(state)
        img = rig.render("rgb")[..., ::-1].copy()
        if portrait:                                    # hand to the top, like the landscape views
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            canvas = np.full((rig.H, rig.W, 3), 40, np.uint8)
            img = cv2.resize(img, (int(img.shape[1] * rig.H / img.shape[0]), rig.H))
            x0 = (rig.W - img.shape[1]) // 2
            canvas[:, x0:x0 + img.shape[1]] = img
            img = canvas
        lift = {"lifted": bs.LIFT_M, "descend": DESCEND_M}[state]
        tiles.append(label(img, f"{state}: {CAM}, plate in hand {lift * 1000:.0f} mm above seat"))
    rig.set_state("lifted")
    outside = mujoco.MjvCamera()
    outside.azimuth, outside.elevation, outside.distance = 90, -10, 0.60
    tcp = rig.d.site("right_tcp").xpos
    outside.lookat[:] = (tcp + rig.d.xpos[rig.cam_body]) / 2 - [0, 0, 0.03]
    rig.renderer.update_scene(rig.d, camera=outside)
    draw_view(rig.renderer.scene, rig.m, rig.d)
    side = label(rig.renderer.render()[..., ::-1].copy(), "lifted: from the robot's right")
    row_img = np.hstack([side] + tiles)
    banner = np.full((44, row_img.shape[1], 3), 255, np.uint8)
    cv2.putText(banner, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    return np.vstack([banner, row_img])


def describe(row):
    return (f"L {row['L_mm']:g} mm, H {row['H_mm']:g} mm, pitch {row['pitch_deg']:g} deg, "
            f"{'portrait' if row['portrait'] else 'landscape'} | table/floor {row['table_floor_pct']:.0f}%, "
            f"hand {row['hand_pct']:.0f}%, stem {row['stem_px']} px, pocket {row['pocket_px']} px")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "renders" / "cam_search")
    ap.add_argument("--step-l-mm", type=float, default=5.0)
    ap.add_argument("--step-h-mm", type=float, default=4.0)
    ap.add_argument("--picks-only", action="store_true",
                    help="skip the grid search and only render the PICKS")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rig = Rig()
    grid_csv = args.out / "grid.csv"
    if args.picks_only:
        rows = [{k: (v if k == "why" or v == "" else float(v)) for k, v in r.items()}
                for r in csv.DictReader(open(grid_csv))] if grid_csv.exists() else []
    else:
        rows = []
        for portrait in (False, True):
            for L in np.arange(L_MIN, L_MAX + 1e-9, args.step_l_mm / 1000):
                for H in np.arange(0.020, H_MAX + 1e-9, args.step_h_mm / 1000):
                    rows.append(rig.evaluate(L, H, portrait))
        keys = sorted({k for r in rows for k in r})
        with open(grid_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    ok = [r for r in rows if r["ok"]]
    print(f"{len(rows)} placements tried, {len(ok)} meet every rule")
    fails = {}
    for r in rows:
        for why in r["why"].split(" ") if not r["ok"] else []:
            fails[why] = fails.get(why, 0) + 1
    print("  rejected for:", fails)

    if ok:
        best = max(ok, key=lambda r: (round(r["table_floor_pct"], 1), -r["L_mm"], -r["H_mm"]))
        print(f"most table/floor: {describe(best)}")
    picks = {}
    for name, L, H, pitch in PICKS:
        picks[name] = rig.evaluate(L / 1000, H / 1000, False, pitch)

    sheets = []
    for name, r in picks.items():
        print(f"{name:18s} {describe(r) if 'pitch_deg' in r else r['why']}"
              f"{'' if r['ok'] else '   FAILS: ' + r['why']}")
        if "pitch_deg" not in r:
            continue
        img = show(rig, r, f"{name}: {describe(r)}")
        cv2.imwrite(str(args.out / f"{name}.png"), img)
        sheets.append(cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(args.out / "summary.png"), np.vstack(sheets))
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
