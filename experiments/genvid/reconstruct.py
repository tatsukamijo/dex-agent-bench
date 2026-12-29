"""Reconstruction stage of the generated-video proof of concept: from a generated clip of a human hand doing the task in
the simulator's scene, recover the hand and the can in the simulator WORLD frame.

    python experiments/genvid/reconstruct.py gpu  <clip> [<clip> ...]   # HaWoR + MoGe-2 (GPU; vitra `default` env) -> recon/<clip>/{raw,moge}.npz
    python experiments/genvid/reconstruct.py geom <clip> [<clip> ...]   # numpy/cv2 only, reads the cache -> recon/<clip>/recon.npz, summary.json, *.jpg
    python experiments/genvid/reconstruct.py all  <clip> [<clip> ...]   # both;  `all --missing` = every clip under wan_v1/ without a recon.npz
    sbatch experiments/genvid/reconstruct.sbatch <clip> [<clip> ...]    # = all

<clip> is a name like L01_s0 (runs/genvid/<task>/wan_v1/L01_s0.npz; its scene is frames/L01/scene.json).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import List

import numpy as np
import typer

SIM = Path(os.environ.get("DEXBENCH_SIM", "/scratch/tk3817/sim/dex-agent-bench"))
VITRA_REPO = Path(os.environ.get("VITRA_REPO", "/scratch/tk3817/vitra/repo"))
app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


def clip_paths(clip: str, task: str, tag: str):
    root = SIM / "runs" / "genvid" / task
    layout = re.match(r"(L\d+)_", clip).group(1)
    return root / tag / f"{clip}.npz", root / "frames" / layout / "scene.json", root / "recon" / clip


def load_clip(clip: str, task: str, tag: str, source: str = "npz"):
    """frames (T,H,W,3) uint8 RGB, fps, scene dict, K (3x3 at the clip's resolution), output dir."""
    npz, scene_f, out = clip_paths(clip, task, tag)
    scene = json.loads(scene_f.read_text())
    meta = json.loads(npz.with_suffix(".json").read_text())
    if source == "mp4":
        import cv2
        cap, fr = cv2.VideoCapture(str(npz.with_suffix(".mp4"))), []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            fr.append(f[:, :, ::-1])
        frames, fps = np.stack(fr), float(meta["fps"])
    else:
        frames, fps = np.load(npz)["frames"], float(meta["fps"]) / 2.0      # the npz holds every second frame
    H, W = frames.shape[1:3]
    i = scene["intrinsics"]
    sx, sy = W / i["width"], H / i["height"]
    K = np.array([[i["fx"] * sx, 0, i["cx"] * sx], [0, i["fy"] * sy, i["cy"] * sy], [0, 0, 1.0]])
    return frames, fps, scene, K, out


# ======================================================================================================================
# GPU stage
# ======================================================================================================================
class Models:
    """HaWoR + its YOLO hand detector + MANO + MoGe-2, loaded once and reused for several clips."""

    def __init__(self, device="cuda"):
        import torch
        os.chdir(VITRA_REPO)                       # HaWoR's model_config.yaml has cwd-relative MANO paths
        for p in (VITRA_REPO, VITRA_REPO / "thirdparty" / "HaWoR"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        from data.tools.utils_hawor import load_hawor
        from libs.models.mano_wrapper import MANO
        from thirdparty.MoGe.moge.model.v2 import MoGeModel
        self.torch, self.device = torch, device
        self.hawor, _ = load_hawor("./weights/hawor/checkpoints/hawor.ckpt")
        self.hawor = self.hawor.to(device).eval()
        self.detector_path = "./weights/hawor/external/detector.pt"
        self.mano = MANO(model_path="./weights/mano").to(device)
        self.moge = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl").to(device).eval()

    # ---- detection: one hand per frame (the clip shows one right arm); real detections only ---------------------------
    def detect(self, frames_bgr, thresh=0.2):
        from ultralytics import YOLO
        torch = self.torch
        det = YOLO(self.detector_path)
        T = len(frames_bgr)
        box, conf, cls, ndet = np.zeros((T, 4), np.float32), np.zeros(T, np.float32), np.full(T, -1, np.int8), np.zeros(T, np.int8)
        for t, img in enumerate(frames_bgr):
            with torch.no_grad():
                r = det.predict(img, conf=thresh, verbose=False)[0]
            b, c, h = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()
            ndet[t] = len(b)
            if len(b):
                i = int(np.argmax(c))                                # most confident hand, whatever its predicted side
                box[t], conf[t], cls[t] = b[i], c[i], int(h[i] > 0)   # cls 1 = right, 0 = left (HaWoR detector convention)
        del det
        return box, conf, cls, ndet

    def hand(self, frames_bgr, focal, center):
        """Right-hand HaWoR on the frames between the first and last detection (boxes interpolated in between)."""
        torch = self.torch
        T = len(frames_bgr)
        box, conf, cls, ndet = self.detect(frames_bgr)
        out = {"det_box": box, "det_conf": conf, "det_is_right": cls, "det_count": ndet,
               "has_result": np.zeros(T, bool), "betas": np.zeros((T, 10), np.float32),
               "global_orient": np.tile(np.eye(3, dtype=np.float32), (T, 1, 1)),
               "hand_pose": np.tile(np.eye(3, dtype=np.float32), (T, 15, 1, 1)), "hawor_trans": np.zeros((T, 3), np.float32),
               "joints_cam": np.zeros((T, 21, 3), np.float32), "verts_cam": np.zeros((T, 778, 3), np.float32),
               "joints_wrist": np.zeros((T, 21, 3), np.float32), "box_used": np.zeros((T, 5), np.float32)}
        idx = np.where(conf > 0)[0]
        if len(idx) < 2:
            return out
        a, b = int(idx[0]), int(idx[-1])
        boxes = np.zeros((b - a + 1, 5), np.float32)
        for k in range(4):
            boxes[:, k] = np.interp(np.arange(a, b + 1), idx, box[idx, k])
        boxes[:, 4] = np.interp(np.arange(a, b + 1), idx, conf[idx])
        res = self.hawor.inference([frames_bgr[i] for i in range(a, b + 1)], boxes, img_focal=float(focal),
                                   img_center=[float(center[0]), float(center[1])], do_flip=False)
        rot = res["pred_rotmat"].float().to(self.device)             # (n,16,3,3)
        trans = res["pred_trans"].float().reshape(-1, 3).to(self.device)
        shape = res["pred_shape"].float().to(self.device)
        with torch.no_grad():
            m = self.mano(global_orient=rot[:, :1], hand_pose=rot[:, 1:], betas=shape)
            J = m.joints + trans[:, None]                            # camera frame (HaWoR: MANO output + translation)
            V = m.vertices + trans[:, None]
            m0 = self.mano(global_orient=torch.eye(3, device=self.device).expand(len(rot), 1, 3, 3), hand_pose=rot[:, 1:], betas=shape)        # no global rotation: the wrist frame
            Jw = m0.joints - m0.joints[:, :1]
        s = slice(a, b + 1)
        out["has_result"][s] = True
        out["betas"][s], out["global_orient"][s], out["hand_pose"][s] = shape.cpu().numpy(), rot[:, 0].cpu().numpy(), rot[:, 1:].cpu().numpy()
        out["hawor_trans"][s], out["joints_cam"][s], out["verts_cam"][s] = trans.cpu().numpy(), J.cpu().numpy(), V.cpu().numpy()
        out["joints_wrist"][s], out["box_used"][s] = Jw.cpu().numpy(), boxes
        out["faces"] = np.asarray(self.mano.faces, np.int32)
        return out

    def depth(self, frames_rgb, fov_x_deg):
        torch = self.torch
        D, M = [], []
        for img in frames_rgb:
            x = torch.tensor(img / 255.0, dtype=torch.float32, device=self.device).permute(2, 0, 1)
            with torch.no_grad():
                o = self.moge.infer(x, fov_x=float(fov_x_deg), apply_mask=False)
            D.append(o["depth"].cpu().numpy().astype(np.float32)); M.append(o["mask"].cpu().numpy().astype(bool))
        return np.stack(D), np.stack(M)


def run_gpu(models: Models, frames_rgb: np.ndarray, K: np.ndarray, out: Path):
    """frames_rgb (T,H,W,3) uint8; K = our 3x3 intrinsics at this resolution."""
    out.mkdir(parents=True, exist_ok=True)
    H, W = frames_rgb.shape[1:3]
    focal = 0.5 * (K[0, 0] + K[1, 1])               # HaWoR takes one focal length (ours differ by 0.5 %)
    bgr = [np.ascontiguousarray(f[:, :, ::-1]) for f in frames_rgb]
    h = models.hand(bgr, focal, (K[0, 2], K[1, 2]))
    np.savez_compressed(out / "raw.npz", K=K, hawor_focal=focal, **h)
    fov_x = np.degrees(2 * np.arctan(0.5 * W / K[0, 0]))
    D, M = models.depth(frames_rgb, fov_x)
    np.savez_compressed(out / "moge.npz", depth=D.astype(np.float16), mask=M, fov_x=fov_x)
    print(f"[gpu] {out.name}: detections {int((h['det_conf'] > 0).sum())}/{len(bgr)} (right {int((h['det_is_right'] == 1).sum())}), "
          f"hawor frames {int(h['has_result'].sum())}, moge depth median {np.median(D):.2f} m", flush=True)


# ======================================================================================================================
# geometry stage (numpy / cv2 / matplotlib only)
# ======================================================================================================================
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
         (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
THUMB_TIP, FINGER_TIPS, TIPS = 4, (8, 12, 16, 20), (4, 8, 12, 16, 20)     # OpenPose order (libs.models.mano_wrapper.MANO)

# the can (tasks_dexverse/dv-pour-can/task.py: 68 mm across, 102 mm tall; its axis is local -y; the pour point is
# 4.5 mm beyond the top end, 47.5 mm from the origin, so the top end is 43 mm and the base 59 mm from the origin)
CAN_RADIUS, CAN_HEIGHT = 0.034, 0.102
CAN_AXIS_LOCAL = np.array([0.0, -1.0, 0.0])
CAN_TOP_OFF, CAN_POUR_OFF = 0.043, 0.0475
CAN_BASE_OFF = CAN_HEIGHT - CAN_TOP_OFF
CAN_CENTRE_OFF = 0.5 * (CAN_TOP_OFF - CAN_BASE_OFF)          # centroid along the axis from the origin (-8 mm)
CONFIGURED_START_ABOVE_TABLE = 0.05                          # task.py CAN_HALF_HEIGHT_EST
POUR_LIFT_HEIGHT, POUR_ANGLE_DEG, POUR_GOAL_XY = 0.2, 100.0, 0.10
TILTED_DEG = 45.0                                            # "while tilted" for the closest-approach flag


def quat_matrix(q):
    x, y, z, w = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def project(K, pc):
    pc = np.asarray(pc, float)
    z = np.where(np.abs(pc[..., 2]) < 1e-6, 1e-6, pc[..., 2])
    return np.stack([K[0, 0] * pc[..., 0] / z + K[0, 2], K[1, 1] * pc[..., 1] / z + K[1, 2]], -1)


def kabsch(A, B):
    """R, t with B ~ A @ R.T + t."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def cylinder_points(origin, axis, n=40):
    """Rim points of the can's top and base circles (2n,3) for a can origin and unit axis (pointing to the top)."""
    axis = axis / np.linalg.norm(axis)
    e1 = np.cross(axis, [1.0, 0, 0] if abs(axis[0]) < 0.9 else [0, 1.0, 0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = CAN_RADIUS * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2)
    return np.concatenate([origin + CAN_TOP_OFF * axis + ring, origin - CAN_BASE_OFF * axis + ring])


def hull_mask(uv, shape):
    import cv2
    m = np.zeros(shape, np.uint8)
    uv = np.asarray(uv, np.float32)
    if np.isfinite(uv).all():
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
    return m.astype(bool)


def ray_segment(g, a, b):
    """Scale s and segment parameter u minimising |s*g - (a + u*(b-a))|; returns s, u, closest point, miss distance."""
    d = b - a
    M = np.array([[g @ g, -(g @ d)], [-(g @ d), d @ d]])
    s, u = np.linalg.solve(M, np.array([g @ a, -(d @ a)]))
    u = float(np.clip(u, 0.0, 1.0))
    p = a + u * d
    s = float(g @ p / (g @ g))
    return s, u, p, float(np.linalg.norm(s * g - p))


def tab_region(tab):
    """The table's image region with its holes (objects standing on it) filled: convex hull of the table pixels."""
    import cv2
    ys, xs = np.nonzero(tab)
    m = np.zeros(tab.shape, np.uint8)
    if len(xs) > 10:
        cv2.fillConvexPoly(m, cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)), 1)
    return m.astype(bool)


def geom_clip(clip: str, task: str, tag: str, source: str, verbose: bool = True) -> dict:
    import cv2
    frames, fps, scene, K, out = load_clip(clip, task, tag, source)
    raw = dict(np.load(out / "raw.npz"))
    mg = np.load(out / "moge.npz")
    depth = mg["depth"].astype(np.float32)
    T, H, W = frames.shape[:3]
    assert len(raw["has_result"]) == T, "cache was made from a different frame source; rerun the gpu stage"
    Rcw, cpos = np.array(scene["pose"]["R"], float), np.array(scene["pose"]["pos"], float)
    table_z = float(scene["table_top"])
    to_world = lambda pc: np.asarray(pc, float) @ Rcw.T + cpos
    to_cam = lambda pw: (np.asarray(pw, float) - cpos) @ Rcw
    time = np.arange(T) / fps

    # ---- scene objects ------------------------------------------------------------------------------------------------
    can_p0 = np.array(scene["objects"]["object"]["pos"], float)
    can_R0 = quat_matrix(scene["objects"]["object"]["quat_xyzw"])
    axis0 = can_R0 @ CAN_AXIS_LOCAL
    bowl_xy = np.array(scene["objects"]["bowl"]["pos"][:2], float)
    seg_w = np.stack([can_p0 - CAN_BASE_OFF * axis0, can_p0 + CAN_TOP_OFF * axis0])       # base centre, top centre
    can_uv0 = project(K, to_cam(cylinder_points(can_p0, axis0)))
    S0 = hull_mask(can_uv0, (H, W))
    can_px = float(np.sqrt(S0.sum()))                                                     # the can's size in the image (px)
    model_check = {"base_above_table_mm": round(float(seg_w[0, 2] - table_z) * 1000, 1)}  # ~0 if the model matches the scene

    # ---- image evidence: what changed against frame 0 (static camera) -----------------------------------------------------
    lab = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2LAB) for f in frames]).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0; lab[..., 1:] -= 128.0
    lab = np.stack([cv2.GaussianBlur(x, (0, 0), 1.0) for x in lab])
    d_ab = np.linalg.norm(lab[..., 1:] - lab[0][None, ..., 1:], axis=-1)
    d_L = lab[..., 0] - lab[0][None, ..., 0]
    changed = (d_ab > 7.0) | (np.abs(d_L) > 12.0)
    shadow = (d_L < -4.0) & (d_ab < 7.0)                              # darker, same chroma (cast shadow on the table)
    # ray-plane depth of the table through every pixel, and the table's pixels in frame 0 (by colour around the can)
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    rays = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu, float)], -1)   # z = 1
    rw = rays @ Rcw.T
    with np.errstate(divide="ignore", invalid="ignore"):
        z_plane = (table_z - cpos[2]) / rw[..., 2]
    z_plane[(rw[..., 2] > -1e-3) | (z_plane <= 0)] = np.nan
    base_uv = project(K, to_cam(seg_w[0]))
    rr = np.hypot(uu - base_uv[0], vv - base_uv[1])
    bowl_uv = project(K, to_cam(np.array(scene["objects"]["bowl"]["pos"], float) + [0, 0, 0.04]))
    ring = (rr > 1.6 * can_px) & (rr < 3.5 * can_px) & (np.hypot(uu - bowl_uv[0], vv - bowl_uv[1]) > 3.0 * can_px)
    table_lab = np.median(lab[0][ring], axis=0)
    tab0 = (np.linalg.norm(lab[0][..., 1:] - table_lab[1:], axis=-1) < 6.0) & (np.abs(lab[0][..., 0] - table_lab[0]) < 15.0) & np.isfinite(z_plane)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(tab0.astype(np.uint8), 8)
    if n > 1:
        tab0 = lbl == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))
    tab0 = cv2.erode(tab0.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    # MoGe depth -> metres of this scene: one scale per frame from the table pixels that did not change
    moge_scale, moge_resid = np.full(T, np.nan), np.full(T, np.nan)
    for t in range(T):
        m = tab0 & ~changed[t] & (depth[t] > 0) & np.isfinite(depth[t])
        if m.sum() > 2000:
            r = z_plane[m] / depth[t][m]
            moge_scale[t] = np.median(r)
            moge_resid[t] = np.median(np.abs(moge_scale[t] * depth[t][m] - z_plane[m]))
    zm = depth * moge_scale[:, None, None]                           # aligned metric depth (z along the optical axis)

    # ---- hand in camera / world frame (raw) -------------------------------------------------------------------------------
    Jc, Vc = raw["joints_cam"].astype(float), raw["verts_cam"].astype(float)
    has = raw["has_result"].astype(bool)
    det = raw["det_conf"] >= 0.3
    uvJ = project(K, Jc)
    inside = ((uvJ[..., 0] > -20) & (uvJ[..., 0] < W + 20) & (uvJ[..., 1] > -20) & (uvJ[..., 1] < H + 20)).mean(1) > 0.7
    hand_valid = has & det & (Jc[:, 0, 2] > 0.1) & inside
    gc_c = 0.5 * (Jc[:, THUMB_TIP] + Jc[:, list(FINGER_TIPS)].mean(1))        # grasp centre, camera frame
    gc_uv = project(K, gc_c)
    aperture = np.linalg.norm(Jc[:, THUMB_TIP] - Jc[:, list(FINGER_TIPS)].mean(1), axis=-1)

    # hand pixels: hull of the projected MANO vertices; skin colour from them
    hand_m = np.zeros((T, H, W), bool)
    for t in np.where(hand_valid)[0]:
        hand_m[t] = hull_mask(project(K, Vc[t]), (H, W))
    skin_px = np.concatenate([lab[t][cv2.erode(hand_m[t].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & changed[t]]
                              for t in np.where(hand_valid)[0]] or [np.zeros((0, 3), np.float32)])
    if len(skin_px) > 500:
        skin_mu = np.median(skin_px, axis=0)
        skin_sd = 1.4826 * np.median(np.abs(skin_px - skin_mu), axis=0) + 1.5
    else:
        skin_mu, skin_sd = np.array([60.0, 18.0, 20.0]), np.array([15.0, 5.0, 5.0])
    zs = (lab - skin_mu) / skin_sd
    skin = (np.abs(zs[..., 1]) < 2.5) & (np.abs(zs[..., 2]) < 2.5) & (np.abs(zs[..., 0]) < 3.5)

    # ---- the can in the image --------------------------------------------------------------------------------------------
    # object pixels = changed, not skin, not shadow (the moved can), plus the can's own start pixels while unchanged
    obj = (changed & ~skin & ~shadow) | (S0[None] & ~changed)
    k3 = np.ones((3, 3), np.uint8)
    S0d = cv2.dilate(S0.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    # "the can left its start pixels": share of the start silhouette that now looks like bare table (shadowed or not)
    table_like = (np.linalg.norm(lab[..., 1:] - table_lab[1:], axis=-1) < 7.0) & (lab[..., 0] > table_lab[0] - 45.0)
    S0e = cv2.erode(S0.astype(np.uint8), k3).astype(bool)
    bare = np.array([table_like[t][S0e].mean() for t in range(T)])
    bare0 = bare[0]
    can_uv, can_area, can_minor, can_major, can_ang = np.full((T, 2), np.nan), np.zeros(T), np.full(T, np.nan), np.full(T, np.nan), np.full(T, np.nan)
    can_masks = np.zeros((T, H, W), bool)
    prev = project(K, to_cam(can_p0 + CAN_CENTRE_OFF * axis0))
    for t in range(T):
        m = cv2.morphologyEx(obj[t].astype(np.uint8), cv2.MORPH_OPEN, k3)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        centre = gc_uv[t] if (hand_valid[t] and bare[t] > min(bare[:t + 1].min() + 0.5, 0.75)) else prev        # search near the hand once the can is gone from its start
        reach = 2.2 * can_px * (1.0 if not hand_valid[t] else max(1.0, 1.0 / max(gc_c[t, 2] / float(to_cam(can_p0)[2]), 0.3)))
        near = np.hypot(uu - centre[0], vv - centre[1]) < reach
        if hand_valid[t]:                                            # nothing on the forearm side of the palm (sleeves, watch straps)
            wv = gc_uv[t] - uvJ[t, 0]
            near &= ((uu - uvJ[t, 0, 0]) * wv[0] + (vv - uvJ[t, 0, 1]) * wv[1]) > 0.35 * (wv @ wv)
        n, lbl, st, cen = cv2.connectedComponentsWithStats((m.astype(bool) & near).astype(np.uint8), 8)
        if n <= 1:
            continue
        areas = st[1:, cv2.CC_STAT_AREA].astype(float)
        dist = np.hypot(cen[1:, 0] - centre[0], cen[1:, 1] - centre[1])
        keep = np.where((areas > 0.15 * areas.max()) & (dist < reach))[0]
        if not len(keep) or areas.max() < 0.08 * S0.sum():
            continue
        mm = np.isin(lbl, keep + 1)
        ys, xs = np.nonzero(mm)
        can_masks[t], can_area[t] = mm, mm.sum()
        can_uv[t] = [xs.mean(), ys.mean()]
        (cx, cy), (w_, h_), ang = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        can_minor[t], can_major[t] = min(w_, h_) + 1, max(w_, h_) + 1
        can_ang[t] = ang if w_ >= h_ else ang + 90.0                                    # direction of the long side, degrees in the image
        prev = can_uv[t]
    start_uv = project(K, to_cam(can_p0 + CAN_CENTRE_OFF * axis0))
    can_disp = np.linalg.norm(can_uv - start_uv, axis=-1)

    # ---- grasp frame ------------------------------------------------------------------------------------------------------
    # the can has moved once its start silhouette shows bare table (and stays so); the grasp frame is the frame before
    # that, in a short window, where the projected grasp centre is closest to the can's projected axis segment
    runmin = np.minimum.accumulate(bare)
    moved = bare > runmin + 0.35
    t_move = None
    for t in range(1, T):
        if moved[t] and moved[t:t + 3].all():
            t_move = t
            break
    if t_move is not None:                                           # walk back to the onset of that rise
        while t_move > 1 and bare[t_move - 1] > runmin[t_move] + 0.06:
            t_move -= 1
    seg_c = to_cam(seg_w)
    seg_uv = project(K, seg_c)

    def d2_seg(p):
        d = seg_uv[1] - seg_uv[0]
        u = np.clip(((p - seg_uv[0]) @ d) / (d @ d), 0, 1)
        return float(np.linalg.norm(p - (seg_uv[0] + u * d)))
    d_img = np.array([d2_seg(gc_uv[t]) if hand_valid[t] else np.nan for t in range(T)])
    grasp, grasp_note = None, ""
    if t_move is None:
        grasp_note = "the can never left its start pixels: no grasp frame"
    else:
        win = [t for t in range(max(0, t_move - 4), t_move) if hand_valid[t]]
        if win:
            grasp = int(min(win, key=lambda t: d_img[t]))
        else:
            grasp_note = "no valid hand frame in the 4 frames before the can moved"
    # ---- contact-anchored depth correction: one scale for the clip, applied to the hand's distance from the camera ----------
    # s is the factor on the grasp centre's distance from the camera that puts it on the can's axis at the grasp frame.
    # Two corrected hands are kept: `scaled` (every joint times s about the camera centre: reprojection unchanged, hand
    # size times s) and the primary `corrected` (the hand keeps its MANO size and is moved along the grasp-centre ray:
    # joints + (s-1) * grasp centre). For the primary, s is reduced if needed so that no joint is below the table at
    # the grasp frame.
    corr = {"mode": "none", "scale": 1.0}
    s = s_anchor = 1.0
    cam_h = lambda pc: float((np.asarray(pc) @ Rcw.T + cpos)[2])
    if grasp is not None:
        s_anchor, u, p_axis, miss = ray_segment(gc_c[grasp], seg_c[0], seg_c[1])
        ok = 0.5 < s_anchor < 2.0 and d_img[grasp] < 1.5 * can_px
        s = s_anchor if ok else 1.0
        lim = []
        for t in [t for t in range(grasp + 1) if hand_valid[t]]:
            low = min(cam_h(p) for p in Jc[t]) - table_z - 0.003          # raw clearance of the lowest joint
            drop = cpos[2] - cam_h(gc_c[t])                               # metres down per unit of (s - 1)
            lim.append(1.0 + low / drop)
        s_table = lim[-1] if lim else np.inf       # enforced at the grasp frame only; earlier frames are reported (table_check), since
        #                                            single-frame depth noise of the hand model there should not set the clip's scale
        if ok and s > 1.0 and s_table < s:
            s = max(1.0, float(s_table))
        g_after = s * gc_c[grasp]
        dseg = seg_c[1] - seg_c[0]
        u2 = float(np.clip((g_after - seg_c[0]) @ dseg / (dseg @ dseg), 0, 1))
        corr = {"mode": ("one scale on the hand's distance from the camera; hand keeps MANO size" if ok else "REJECTED (kept raw)"),
                "scale": round(float(s), 4), "scale_from_can_anchor_alone": round(float(s_anchor), 4),
                "scale_limit_from_table": (round(float(s_table), 4) if np.isfinite(s_table) else None),
                "grasp_centre_shift_along_ray_m": round(float((s - 1) * np.linalg.norm(gc_c[grasp])), 4),
                "grasp_centre_to_can_axis_m": round(float(np.linalg.norm(g_after - (seg_c[0] + u2 * dseg))), 4),
                "grasp_centre_height_above_can_base_m": round(cam_h(g_after) - table_z, 4),
                "grasp_centre_to_can_axis_px": round(float(d_img[grasp]), 1),
                "hand_size_factor_if_scaled_instead": round(float(s), 4)}
    anchor_sens = None
    if grasp is not None:                                              # how much the anchor scale depends on the chosen frame
        anchor_sens = {int(t): round(ray_segment(gc_c[t], seg_c[0], seg_c[1])[0], 4) for t in range(max(0, grasp - 2), min(T, grasp + 3)) if hand_valid[t]}
        corr["scale_from_can_anchor_at_frames_around_grasp"] = anchor_sens
    Jc_scaled = s * Jc
    Jc_corr = Jc + (s - 1.0) * gc_c[:, None, :]
    Vc_corr = Vc + (s - 1.0) * gc_c[:, None, :]
    gcc = s * gc_c                                                         # corrected grasp centre (same in both variants)
    Jw_raw, Jw, Jw_scaled = to_world(Jc), to_world(Jc_corr), to_world(Jc_scaled)
    for A_ in (Jw_raw, Jw, Jw_scaled):
        A_[~has] = np.nan
    Rg = raw["global_orient"].astype(float)
    wrist_R_world = np.einsum("ij,tjk->tik", Rcw, Rg)
    Vw_z = (Vc_corr @ Rcw.T + cpos)[..., 2]
    Vw_z_raw = (Vc @ Rcw.T + cpos)[..., 2]

    # trajectory outliers (corrected wrist far from its running median)
    wz = Jw[:, 0].copy()
    for t in np.where(hand_valid)[0]:
        nb = [k for k in range(max(0, t - 2), min(T, t + 3)) if k != t and hand_valid[k]]
        if len(nb) >= 2 and min(nb) < t < max(nb) and np.linalg.norm(wz[t] - np.median(wz[nb], axis=0)) > 0.15:
            hand_valid[t] = False

    # ---- checks on the depth that the reprojection cannot show --------------------------------------------------------------
    pre = [t for t in range(T) if hand_valid[t] and (grasp is None or t <= grasp)]
    low_mm = lambda Z: (round(float(min(np.nanmin(Z[t]) for t in pre) - table_z) * 1000, 1) if pre else None)
    table_check = {"lowest_joint_height_mm_up_to_grasp": {"raw": low_mm(Jw_raw[..., 2]), "corrected": low_mm(Jw[..., 2]), "scaled_variant": low_mm(Jw_scaled[..., 2])},
                   "lowest_mesh_vertex_height_mm_up_to_grasp": {"raw": low_mm(Vw_z_raw), "corrected": low_mm(Vw_z)},
                   "frames_with_a_joint_below_table_corrected": [int(t) for t in pre if np.nanmin(Jw[t][:, 2]) < table_z - 0.002],
                   "frames_checked": len(pre),
                   "frames_with_a_joint_below_table_corrected_all": [int(t) for t in np.where(hand_valid)[0] if np.nanmin(Jw[t][:, 2]) < table_z - 0.002],
                   "lowest_joint_height_mm_after_grasp_corrected": (round(float(min(np.nanmin(Jw[t][:, 2]) for t in np.where(hand_valid)[0] if grasp is not None and t > grasp) - table_z) * 1000, 1)
                                                                    if grasp is not None and hand_valid[grasp + 1:].any() else None)}
    hand_low = np.full(T, np.nan)
    hand_low[has] = np.nanmin(Jw[has][..., 2], axis=1) - table_z                # lowest corrected joint above the table, per frame
    hand_z_raw, hand_z_moge = np.full(T, np.nan), np.full(T, np.nan)
    for t in np.where(hand_valid)[0]:
        m = cv2.erode(hand_m[t].astype(np.uint8), k3).astype(bool) & skin[t] & changed[t]
        if m.sum() > 30 and np.isfinite(moge_scale[t]):
            hand_z_moge[t] = np.median(zm[t][m])
            hand_z_raw[t] = np.median(Vc[t][:, 2])
    hand_z_corr = s * hand_z_raw
    moge_implied_scale = hand_z_moge / hand_z_raw

    # ---- the can in the world ------------------------------------------------------------------------------------------------
    # H (cross-check): rigid with the corrected hand after the grasp frame (rigid fit of the 21 joints, frame g -> frame t)
    H_pos = np.tile(can_p0, (T, 1)); H_R = np.tile(can_R0, (T, 1, 1)); rigid_resid = np.full(T, np.nan)
    if grasp is not None:
        for t in range(grasp + 1, T):
            if not hand_valid[t]:
                H_pos[t], H_R[t] = np.nan, np.nan
                continue
            R, tr = kabsch(Jw[grasp], Jw[t])
            H_R[t], H_pos[t] = R @ can_R0, R @ can_p0 + tr
            rigid_resid[t] = np.sqrt(((Jw[grasp] @ R.T + tr - Jw[t]) ** 2).sum(-1).mean())
    H_axis = np.einsum("tij,j->ti", H_R, CAN_AXIS_LOCAL)
    H_tilt = np.degrees(np.arccos(np.clip(H_axis[:, 2], -1, 1)))
    H_centre = H_pos + CAN_CENTRE_OFF * H_axis
    # I (primary after the grasp): the can's pixels. Centre = on the ray through the blob's centroid, at the corrected
    # grasp centre's distance (the can is in the hand). Axis from the blob's shape: long blob -> the axis lies along
    # its long side, taken perpendicular to the viewing ray; round blob -> the can is seen end-on, axis along the ray.
    # Which end is the top is carried over from the previous frame (upright at the start), so it is a convention.
    fmean = 0.5 * (K[0, 0] + K[1, 1])
    can_centre = np.tile(can_p0 + CAN_CENTRE_OFF * axis0, (T, 1)); can_axis = np.tile(axis0, (T, 1))
    can_valid = np.ones(T, bool); axis_from = np.array(["start"] * T, dtype=object)
    blob_ratio = can_major / can_minor
    blob_good = np.zeros(T, bool)                                              # most of the can visible and clearly elongated
    blob_px, blob_in = np.full(T, np.nan), np.zeros(T, bool)
    gcw = to_world(gcc)
    if grasp is None and t_move is not None:
        can_valid[t_move:] = False
    if grasp is not None:
        for t in range(grasp + 1, T):
            if not hand_valid[t]:
                can_centre[t], can_axis[t], can_valid[t], axis_from[t] = np.nan, np.nan, False, "none"
                continue
            can_axis[t], axis_from[t] = H_axis[t], "hand-rigid"
            # centre: the corrected grasp centre itself (the can is in the grip); the offset it had at the grasp frame
            # (the anchor's miss) is faded out over the next 4 frames so that the track does not jump
            can_centre[t] = gcw[t] + max(0.0, 1.0 - (t - grasp) / 4.0) * (can_centre[grasp] - gcw[grasp])
            if can_area[t] > 0:
                pc = to_cam(can_centre[t])
                expect = fmean * 2 * CAN_RADIUS / pc[2]                        # the can's width in px at that depth (true size)
                blob_px[t] = float(np.linalg.norm(project(K, pc) - can_uv[t]))
                blob_in[t] = bool(cv2.dilate(can_masks[t].astype(np.uint8), np.ones((9, 9), np.uint8))[int(np.clip(round(project(K, pc)[1]), 0, H - 1)), int(np.clip(round(project(K, pc)[0]), 0, W - 1))])
                blob_good[t] = t >= (t_move or 0) and can_area[t] >= 1.2 * expect * expect and blob_ratio[t] >= 1.4
    tilt = np.degrees(np.arccos(np.clip(can_axis[:, 2], -1, 1)))
    tilt_folded = np.minimum(tilt, 180.0 - tilt)
    # the only image check on the axis: direction of the blob's long side against the projected axis, on good blobs
    ax_uv = project(K, to_cam(can_centre + 0.05 * can_axis)) - project(K, to_cam(can_centre - 0.05 * can_axis))
    ang_diff = np.abs((np.degrees(np.arctan2(ax_uv[:, 1], ax_uv[:, 0])) - can_ang + 90.0) % 180.0 - 90.0)
    ang_diff[~blob_good] = np.nan
    can_pos = can_centre - CAN_CENTRE_OFF * can_axis                           # the task's can origin
    pour_pt = can_pos + CAN_POUR_OFF * can_axis
    A_uv = project(K, to_cam(can_centre))
    # further cross-checks on the position: MoGe depth at the can's pixels (table-aligned, plus one radius), and the
    # depth implied by the blob's apparent width if the can had its true 68 mm
    B_moge, B_size = np.full((T, 3), np.nan), np.full((T, 3), np.nan)
    for t in range(T):
        if can_area[t] <= 0:
            continue
        ray = np.array([(can_uv[t, 0] - K[0, 2]) / K[0, 0], (can_uv[t, 1] - K[1, 2]) / K[1, 1], 1.0])
        if np.isfinite(moge_scale[t]):
            B_moge[t] = to_world(ray * (np.median(zm[t][can_masks[t]]) + CAN_RADIUS))
        B_size[t] = to_world(ray * (fmean * (2 * CAN_RADIUS) / can_minor[t]))
    post = np.array([grasp is not None and t > grasp and can_valid[t] for t in range(T)])
    d_hand = np.linalg.norm(can_centre - H_centre, axis=-1)
    d_moge = np.linalg.norm(can_centre - B_moge, axis=-1)
    zA = to_cam(can_centre)[:, 2]
    px_err = np.linalg.norm(project(K, to_cam(H_centre)) - can_uv, axis=-1)    # hand-rigid can centre against the can's pixels
    med = lambda x, m: (round(float(np.nanmedian(x[m])), 4) if m.any() and np.isfinite(x[m]).any() else None)
    mx = lambda x, m: (round(float(np.nanmax(x[m])), 4) if m.any() and np.isfinite(x[m]).any() else None)
    agreement = {"frames_compared": int(post.sum()),
                 "centre_vs_can_blob_centroid_px_median": med(blob_px, post), "centre_vs_can_blob_centroid_px_max": mx(blob_px, post),
                 "centre_vs_can_blob_centroid_in_can_widths_median": med(blob_px / (fmean * 2 * CAN_RADIUS / np.maximum(zA, 0.1)), post),
                 "frames_with_centre_on_the_can_blob": int((blob_in & post).sum()), "frames_with_a_can_blob": int((post & (can_area > 0)).sum()),
                 "position_vs_whole_hand_rigid_m_median": med(d_hand, post), "position_vs_whole_hand_rigid_m_max": mx(d_hand, post),
                 "moge_depth_at_blob_over_used_median": med(to_cam(B_moge)[:, 2] / zA, post & blob_in),
                 "apparent_can_size_factor_median": med(zA / to_cam(B_size)[:, 2], post & blob_in),
                 "apparent_can_size_note": "blob width over the width a true-size can would have at the used depth; frames with the centre on the blob only",
                 "axis_direction_in_image_vs_blob_deg_median": med(ang_diff, blob_good), "axis_direction_in_image_vs_blob_deg_max": mx(ang_diff, blob_good),
                 "axis_frames_with_a_usable_blob": int(blob_good.sum()),
                 "axis_frames_agreeing_within_30_deg": int((ang_diff[blob_good] < 30).sum())}

    # ---- outcome flags (task.py definitions) -----------------------------------------------------------------------------------
    lift = can_pos[:, 2] - can_p0[2]
    lift_c = can_centre[:, 2] - (can_p0 + CAN_CENTRE_OFF * axis0)[2]           # of the can's centroid (does not depend on the axis)
    lift_z = table_z + CONFIGURED_START_ABOVE_TABLE + POUR_LIFT_HEIGHT
    rel_moge = moge_implied_scale / s                                          # MoGe hand depth over the corrected one, per frame
    cc_moge = to_world(to_cam(can_centre) * rel_moge[:, None])
    lift_moge = cc_moge[:, 2] - (can_p0 + CAN_CENTRE_OFF * axis0)[2]
    lift_moge[: (grasp if grasp is not None else T) + 1] = 0.0
    d_bowl_c_moge = np.linalg.norm(cc_moge[:, :2] - bowl_xy, axis=-1)
    d_bowl = np.linalg.norm(pour_pt[:, :2] - bowl_xy, axis=-1)
    d_bowl_c = np.linalg.norm(can_centre[:, :2] - bowl_xy, axis=-1)
    v = can_valid & np.isfinite(lift)
    mn = lambda x, m: (round(float(np.nanmin(x[m])), 4) if m.any() and np.isfinite(x[m]).any() else None)
    vp = v & post
    origin_h = can_centre[:, 2] - CAN_CENTRE_OFF - table_z                     # origin height if the can were upright (axis-free)
    flags = {"lifted": bool(v.any() and np.nanmax(lift_c[v]) > 0.03), "max_lift_m": mx(lift_c, v), "final_lift_m": (round(float(lift_c[v][-1]), 4) if v.any() else None),
             "max_lift_m_if_depth_follows_moge_per_frame": mx(lift_moge, vp),
             "max_can_centre_height_above_table_m": mx(can_centre[:, 2] - table_z, v), "task_lift_threshold_above_table_m_for_origin": round(lift_z - table_z, 4),
             "lift_threshold_cleared": bool(v.any() and np.nanmax(origin_h[v]) >= lift_z - table_z),
             "lift_threshold_cleared_if_depth_follows_moge": bool(vp.any() and np.isfinite(lift_moge[vp]).any() and np.nanmax(lift_moge[vp]) + (can_p0[2] - table_z) >= lift_z - table_z),
             "tilt_reliable": False,
             "tilt_note": "the axis is the hand-rigid one (can rotates with the hand after the grasp frame); generated cans turn in the hand, and the colour blob is too partial to measure the axis; see can_agreement.axis_*",
             "max_tilt_deg_hand_rigid": mx(tilt, v), "final_tilt_deg_hand_rigid": (round(float(tilt[v][-1]), 1) if v.any() else None),
             "task_tilt_threshold_deg": POUR_ANGLE_DEG,
             "min_top_to_bowl_xy_m_while_tilted": None, "min_top_to_bowl_note": "not reported: needs a reliable axis; per-frame hand-rigid values are in recon.npz can_top_to_bowl_xy",
             "min_centre_to_bowl_xy_m_after_grasp": mn(d_bowl_c, vp), "min_centre_to_bowl_frame": (int(np.nanargmin(np.where(vp, d_bowl_c, np.nan))) if vp.any() else None),
             "min_centre_to_bowl_xy_m_if_depth_follows_moge": mn(d_bowl_c_moge, vp),
             "final_centre_to_bowl_xy_m": (round(float(d_bowl_c[v][-1]), 4) if v.any() else None),
             "start_centre_to_bowl_xy_m": round(float(d_bowl_c[0]), 4),
             "task_success_like_hand_rigid_axis": bool((v & (can_pos[:, 2] >= lift_z) & (tilt >= POUR_ANGLE_DEG) & (d_bowl <= POUR_GOAL_XY)).any()),
             "hand_invalid_frames": np.where(~hand_valid)[0].tolist(), "can_invalid_frames": np.where(~can_valid)[0].tolist(),
             "hand_valid_share": round(float(hand_valid.mean()), 3),
             "hand_valid_share_from_first_detection": round(float(hand_valid[int(np.argmax(has)):].mean()), 3) if has.any() else 0.0,
             "can_valid_share_after_grasp": (round(float(can_valid[grasp + 1:].mean()), 3) if grasp is not None and grasp + 1 < T else None)}

    tip_rep = None
    def tips_vs_can(Jg):
        names = ("thumb", "index", "middle", "ring", "pinky")
        rel = Jg[list(TIPS)] - seg_w[0]
        h = rel @ axis0
        radial = np.linalg.norm(rel - h[:, None] * axis0, axis=-1)
        return {"radial_distance_from_side_wall_mm": dict(zip(names, np.round((radial - CAN_RADIUS) * 1000, 0).tolist())),
                "height_above_table_mm": dict(zip(names, np.round(h * 1000, 0).tolist())),
                "lowest_joint_height_mm": round(float(Jg[:, 2].min() - table_z) * 1000, 1)}
    if grasp is not None:
        g = grasp
        tip_rep = {"can": "68 mm across, 102 mm tall; + outside the side wall, - inside",
                   "corrected_mano_size_final_scale": tips_vs_can(Jw[g]),
                   "mano_size_at_can_anchor_scale": tips_vs_can(to_world(Jc[g] + (s_anchor - 1) * gc_c[g])),
                   "scaled_hand_at_can_anchor_scale": tips_vs_can(to_world(s_anchor * Jc[g])),
                   "aperture_thumb_to_fingers_mm_mano_size": round(float(aperture[g]) * 1000, 0)}

    summary = {"clip": clip, "frames": T, "fps": fps, "grasp_frame": grasp, "grasp_time_s": (round(grasp / fps, 3) if grasp is not None else None),
               "can_moved_frame": t_move, "grasp_note": grasp_note, "depth_correction": corr, "table_check": table_check,
               "moge_check": {"table_alignment_scale_median": med(moge_scale, np.isfinite(moge_scale)),
                              "table_alignment_residual_m_median": med(moge_resid, np.isfinite(moge_resid)),
                              "hand_depth_moge_over_raw_median": med(moge_implied_scale, hand_valid),
                              "hand_depth_moge_over_raw_at_grasp": (round(float(moge_implied_scale[grasp]), 4) if grasp is not None and np.isfinite(moge_implied_scale[grasp]) else None),
                              "hand_depth_moge_over_corrected_median": med(moge_implied_scale / s, hand_valid),
                              "hand_depth_moge_over_corrected_min": mn(moge_implied_scale / s, hand_valid & np.isfinite(moge_implied_scale)),
                              "hand_depth_moge_over_corrected_max": mx(moge_implied_scale / s, hand_valid)},
               "can_method": "after the grasp frame: position = carried by the corrected grasp centre (between thumb tip and the other fingertips); "
                             "axis = rigid with the corrected hand (NOT reliable); cross-checks: the can's colour blob in the image (centroid, direction), "
                             "MoGe depth at the blob, the blob's apparent width, and the whole-hand rigid position",
               "can_agreement": agreement, "can_rigid_fit_residual_m_median": med(rigid_resid, np.isfinite(rigid_resid)),
               "fingertips_at_grasp": tip_rep, "flags": flags, "can_model_check": model_check,
               "detector": {"frames_detected": int(det.sum()), "labelled_right": int((raw["det_is_right"][det] == 1).sum()),
                            "labelled_left": int((raw["det_is_right"][det] == 0).sum()), "frames_with_two_or_more": int((raw["det_count"] > 1).sum())}}

    np.savez_compressed(
        out / "recon.npz", clip=clip, fps=fps, time=time, K=K, cam_R=Rcw, cam_pos=cpos, table_z=table_z,
        # 1. hand (HaWoR, right hand, MANO): parameters, 21 joints (OpenPose order: wrist, thumb 1-4, index 5-8, ...), wrist pose, validity
        hand_valid=hand_valid, kept=hand_valid, hand_lowest_joint_above_table=hand_low, hand_below_table=hand_low < -0.002, mano_betas=raw["betas"], mano_global_orient_cam=raw["global_orient"], mano_hand_pose=raw["hand_pose"],
        hawor_trans=raw["hawor_trans"], joints_wrist=raw["joints_wrist"], joints_cam_raw=Jc, joints_cam=Jc_corr, joints_cam_scaled=Jc_scaled,
        wrist_R_cam=Rg, wrist_pos_cam_raw=Jc[:, 0], wrist_pos_cam=Jc_corr[:, 0],
        det_conf=raw["det_conf"], det_box=raw["det_box"], det_is_right=raw["det_is_right"],
        # 2. hand in the world frame: raw, corrected (primary: MANO size), scaled variant (size times depth_scale)
        joints_world_raw=Jw_raw, joints_world=Jw, joints_world_scaled=Jw_scaled, wrist_R_world=wrist_R_world,
        wrist_pos_world_raw=Jw_raw[:, 0], wrist_pos_world=Jw[:, 0],
        fingertips_world=Jw[:, list(TIPS)], fingertips_world_raw=Jw_raw[:, list(TIPS)], grasp_centre_world=to_world(gcc), grasp_centre_world_raw=to_world(gc_c),
        depth_scale=s, depth_scale_can_anchor=s_anchor, grasp_frame=-1 if grasp is None else grasp, can_moved_frame=-1 if t_move is None else t_move,
        hand_depth_raw=hand_z_raw, hand_depth_corrected=hand_z_corr, hand_depth_moge=hand_z_moge, moge_table_scale=moge_scale,
        # 3. can: primary (image after the grasp), and the cross-checks
        can_valid=can_valid, can_pos_world=can_pos, can_centre_world=can_centre, can_axis_world=can_axis, can_tilt_deg=tilt, can_tilt_reliable=False, can_blob_good=blob_good, can_axis_image_angle_diff_deg=ang_diff, can_lift_if_depth_follows_moge=lift_moge,
        can_axis_source=axis_from.astype(str), can_pour_point_world=pour_pt,
        can_pos_world_hand_rigid=H_pos, can_R_world_hand_rigid=H_R, can_tilt_deg_hand_rigid=H_tilt,
        can_pos_world_image_moge=B_moge, can_pos_world_image_size=B_size, can_image_uv=can_uv, can_image_area_px=can_area, can_centre_vs_blob_px=blob_px, can_centre_on_blob=blob_in,
        can_image_long_px=can_major, can_image_short_px=can_minor, can_image_angle_deg=can_ang, can_rigid_fit_residual=rigid_resid,
        # 4. outcome
        can_lift=lift_c, can_top_to_bowl_xy=d_bowl, can_centre_to_bowl_xy=d_bowl_c, bowl_xy=bowl_xy, can_start_pos=can_p0, summary_json=json.dumps(summary))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    # ---- diagnostics ----------------------------------------------------------------------------------------------------------------
    def tile(t, full=False, sc=2):
        im = np.ascontiguousarray(frames[t][:, :, ::-1])
        if full:
            x0, y0, cw, ch = 0, 0, W, H
        else:
            cw, ch = 300, 225
            c = gc_uv[t] if has[t] else start_uv
            x0, y0 = int(np.clip(c[0] - cw / 2, 0, W - cw)), int(np.clip(c[1] - ch / 2, 0, H - ch))
        im = cv2.resize(im[y0:y0 + ch, x0:x0 + cw], None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        P = lambda uv: tuple(int(np.clip(round(v), -9999, 9999)) for v in ((np.asarray(uv) - [x0, y0]) * sc))
        if can_area[t] > 0:                                                             # can pixels (magenta outline)
            cs, _ = cv2.findContours(can_masks[t][y0:y0 + ch, x0:x0 + cw].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(im, [c_ * sc for c_ in cs], -1, (255, 0, 255), 1)
        if np.isfinite(H_pos[t]).all() and grasp is not None and t > grasp:             # cross-check: can rigid with the hand (thin grey)
            pts = project(K, to_cam(cylinder_points(H_pos[t], H_axis[t])))
            n2 = len(pts) // 2
            for ring_ in (pts[:n2], pts[n2:]):
                cv2.polylines(im, [np.array([P(p) for p in ring_], np.int32)], True, (160, 160, 160), 1, cv2.LINE_AA)
        if np.isfinite(can_pos[t]).all():                                               # primary can model: top rim yellow, base rim orange
            pts = project(K, to_cam(cylinder_points(can_pos[t], can_axis[t])))
            n2 = len(pts) // 2
            for ring_, col in ((pts[:n2], (0, 255, 255)), (pts[n2:], (0, 140, 255))):
                cv2.polylines(im, [np.array([P(p) for p in ring_], np.int32)], True, col, 1, cv2.LINE_AA)
            cv2.line(im, P(project(K, to_cam(can_pos[t] - CAN_BASE_OFF * can_axis[t]))), P(project(K, to_cam(can_pos[t] + CAN_TOP_OFF * can_axis[t]))), (0, 140, 255), 1, cv2.LINE_AA)
            cv2.circle(im, P(A_uv[t]), 4, (0, 140, 255), -1, cv2.LINE_AA)
        if has[t]:
            uvr = project(K, Jc[t])                                                     # raw reprojection (= scaled variant): thin white
            for a, b in BONES:
                cv2.line(im, P(uvr[a]), P(uvr[b]), (255, 255, 255), 1, cv2.LINE_AA)
            uv = project(K, Jc_corr[t])                                                 # primary corrected hand (MANO size): green
            col = (0, 220, 0) if hand_valid[t] else (0, 0, 255)
            for a, b in BONES:
                cv2.line(im, P(uv[a]), P(uv[b]), col, 2, cv2.LINE_AA)
            for k in range(21):
                cv2.circle(im, P(uv[k]), 4 if k in TIPS else 2, (255, 255, 0) if k in TIPS else col, -1, cv2.LINE_AA)
            cv2.drawMarker(im, P(gc_uv[t]), (255, 255, 255), cv2.MARKER_CROSS, 14, 2)
        cv2.circle(im, P(project(K, to_cam([bowl_xy[0], bowl_xy[1], scene["objects"]["bowl"]["pos"][2]]))), 4, (255, 128, 0), -1)
        txt = f"f{t} {time[t]:.2f}s" + (" GRASP" if t == grasp else "") + ("" if hand_valid[t] else " hand invalid") + ("" if can_valid[t] else " can invalid")
        txt2 = (f"wrist {Jw[t, 0, 2] - table_z:+.2f} can {can_centre[t, 2] - table_z:.2f} m tiltH {tilt[t]:.0f}" + (f" blob-dir diff {ang_diff[t]:.0f}" if blob_good[t] else "") if hand_valid[t] and np.isfinite(tilt[t]) else "")
        for k, s_ in enumerate((txt, txt2)):
            cv2.putText(im, s_, (6, 20 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(im, s_, (6, 20 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        return im
    first = int(np.argmax(hand_valid)) if hand_valid.any() else 0
    if grasp is not None:
        pick = sorted(set([max(first, grasp - 2), grasp] + np.linspace(grasp + 1, T - 1, 6).round().astype(int).tolist()))
    else:
        pick = sorted(set(np.linspace(first, T - 1, 8).round().astype(int).tolist()))
    tiles = [tile(t) for t in pick]
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(out / "overlay.jpg"), np.concatenate([np.concatenate(tiles[r:r + 4], 1) for r in range(0, len(tiles), 4)], 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
    (out / "overlay_frames").mkdir(exist_ok=True)
    for t in range(T):
        cv2.imwrite(str(out / "overlay_frames" / f"f{t:02d}.jpg"), tile(t, full=True), [cv2.IMWRITE_JPEG_QUALITY, 88])
    # masks sheet (what the can tracker saw): skin = green, shadow = blue, can blob = magenta, start silhouette = white outline
    mt = []
    for t in pick:
        im = (0.5 * frames[t][:, :, ::-1]).astype(np.uint8)
        im[skin[t] & changed[t]] = (0, 200, 0); im[shadow[t]] = (200, 80, 0); im[can_masks[t]] = (255, 0, 255)
        cs, _ = cv2.findContours(S0.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, cs, -1, (255, 255, 255), 1)
        cv2.putText(im, f"f{t} bare {bare[t]:.2f} r {blob_ratio[t]:.2f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        mt.append(im[::2, ::2])
    while len(mt) % 4:
        mt.append(np.zeros_like(mt[0]))
    cv2.imwrite(str(out / "masks.jpg"), np.concatenate([np.concatenate(mt[r:r + 4], 1) for r in range(0, len(mt), 4)], 0), [cv2.IMWRITE_JPEG_QUALITY, 85])

    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    mpl.rcParams.update({"font.size": 8, "axes.labelsize": 9, "axes.titlesize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 7, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
                         "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 150, "savefig.bbox": "tight"})
    BLUE, GD, GM, GL, RED = "#4C72B0", "0.25", "0.40", "0.55", "C3"
    nanv = lambda x, m: np.where(m, x, np.nan)
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 6.0))
    a = ax[0, 0]
    a.plot(time, nanv(Jw[:, 0, 2] - table_z, hand_valid), color=BLUE, lw=2.0, marker="D", ms=2.5, label="wrist, corrected")
    a.plot(time, nanv(Jw_raw[:, 0, 2] - table_z, hand_valid), color=GD, lw=1.6, ls="--", label="wrist, raw HaWoR")
    a.plot(time, nanv(np.nanmin(np.where(np.isfinite(Jw[..., 2]), Jw[..., 2], np.inf), axis=1) - table_z, hand_valid), color=GL, lw=1.4, ls=":", marker="v", ms=2, label="lowest joint, corrected")
    a.axhline(0, color="k", lw=0.8); a.set_ylabel("Height above table (m)"); a.set_title("Hand height")
    a = ax[0, 1]
    a.plot(time, nanv(can_centre[:, 2] - table_z, can_valid), color=BLUE, lw=2.0, marker="D", ms=2.5, label="can centre (carried by the grasp centre)")
    a.plot(time, H_centre[:, 2] - table_z, color=GD, lw=1.6, ls="--", marker="s", ms=2, label="rigid with the hand")
    a.plot(time, B_moge[:, 2] - table_z, color=GM, lw=1.4, ls=":", marker="o", ms=2, label="can pixels + MoGe depth")
    a.plot(time, B_size[:, 2] - table_z, color=GL, lw=1.4, ls=":", marker="^", ms=2, label="can pixels + apparent width")
    a.plot(time, nanv(lift_moge + (can_p0 + CAN_CENTRE_OFF * axis0)[2] - table_z, post), color=GD, lw=1.0, ls="-.", label="can centre, depth following MoGe per frame")
    a.axhline(lift_z - table_z, color=RED, lw=0.8, ls="--", label="task lift threshold (origin)"); a.axhline(0, color="k", lw=0.8)
    a.set_ylabel("Height above table (m)"); a.set_title("Can height")
    a = ax[0, 2]
    a.plot(time, hand_z_corr, color=BLUE, lw=2.0, marker="D", ms=2.5, label="hand depth, corrected")
    a.plot(time, hand_z_raw, color=GD, lw=1.6, ls="--", label="hand depth, raw HaWoR")
    a.plot(time, hand_z_moge, color=GL, lw=1.4, ls=":", marker="o", ms=2, label="MoGe depth at hand pixels (table-aligned)")
    a.set_ylabel("Depth along optical axis (m)"); a.set_title(f"Depth check (scale {s:.3f})")
    a = ax[1, 0]
    a.plot(time, nanv(tilt, can_valid), color=BLUE, lw=2.0, marker="D", ms=2.5, label="can tilt, rigid with the hand (NOT reliable)")
    a.plot(time, ang_diff, color=GD, lw=0, marker="s", ms=3, label="image: axis vs blob direction, good blobs (deg)")
    a.axhline(POUR_ANGLE_DEG, color=RED, lw=0.8, ls="--", label="task tilt threshold")
    a.set_ylabel("Tilt from vertical (deg)"); a.set_ylim(0, 180); a.set_title("Can tilt")
    a = ax[1, 1]
    a.plot(time, nanv(d_bowl_c, can_valid), color=BLUE, lw=2.0, marker="D", ms=2.5, label="can centre to bowl centre, horizontal")
    a.plot(time, nanv(d_bowl_c_moge, post), color=GM, lw=1.4, ls=":", marker="^", ms=2, label="same, depth following MoGe per frame")
    a.plot(time, nanv(d_hand, post), color=GD, lw=1.6, ls="--", marker="s", ms=2, label="can centre vs whole-hand rigid")
    a.axhline(POUR_GOAL_XY, color=RED, lw=0.8, ls="--", label="task goal radius"); a.set_ylabel("Distance (m)"); a.set_ylim(0, None); a.set_title("Bowl approach, agreement")
    for a in ax.flat[:5]:
        if grasp is not None:
            a.axvline(time[grasp], color="k", lw=0.6, ls=":")
        a.set_xlabel("Time (s)"); a.set_xlim(0, time[-1]); a.grid(True, alpha=0.3); a.legend(loc="best", framealpha=0.95)
    a = ax[1, 2]
    a.plot(nanv(Jw[:, 0, 1], hand_valid), nanv(Jw[:, 0, 0], hand_valid), color=GD, lw=1.6, ls="--", label="wrist, corrected")
    a.plot(nanv(Jw_raw[:, 0, 1], hand_valid), nanv(Jw_raw[:, 0, 0], hand_valid), color=GL, lw=1.4, ls=":", label="wrist, raw")
    a.plot(nanv(can_centre[:, 1], can_valid), nanv(can_centre[:, 0], can_valid), color=BLUE, lw=2.0, marker="D", ms=2.5, label="can centre")
    a.plot(H_centre[:, 1], H_centre[:, 0], color=GM, lw=0, marker="s", ms=2.5, label="can, rigid with the hand")
    a.add_patch(plt.Circle((bowl_xy[1], bowl_xy[0]), POUR_GOAL_XY, fill=False, color=RED, lw=0.8, ls="--"))
    a.plot([bowl_xy[1]], [bowl_xy[0]], marker="x", color=RED, lw=0, label="bowl centre, goal radius")
    a.plot([can_p0[1]], [can_p0[0]], marker="o", mfc="none", color="k", lw=0, label="can start")
    a.set_xlabel("World y (m)"); a.set_ylabel("World x (m)"); a.invert_xaxis(); a.set_aspect("equal", "datalim"); a.grid(True, alpha=0.3)
    a.legend(loc="best", framealpha=0.95); a.set_title("Top view (camera looks along +x)")
    fig.suptitle(f"{clip}: grasp frame {grasp}, depth scale {s:.3f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "traj.png"); fig.savefig(out / "traj.pdf"); plt.close(fig)

    if verbose:
        print(json.dumps(summary, indent=1))
        print("frame time valid wristZraw wristZ lowJ | canZ canZ(moge) tiltH blobdiff cen-bowl blob-px ratio bare aper(mm) moge/corr")
        for t in range(T):
            print(f"{t:3d} {time[t]:5.2f} {int(hand_valid[t])} {Jw_raw[t, 0, 2] - table_z:8.3f} {Jw[t, 0, 2] - table_z:7.3f} {np.nanmin(Jw[t][:, 2]) - table_z if has[t] else np.nan:6.3f} | "
                  f"{can_centre[t, 2] - table_z:6.3f} {lift_moge[t] + 0.051:6.3f} {tilt[t]:5.0f} {ang_diff[t]:5.0f} {d_bowl_c[t]:7.3f} {blob_px[t]:7.1f} {blob_ratio[t]:5.2f} {bare[t]:5.2f} {aperture[t] * 1000:5.0f} {rel_moge[t]:5.2f}" + ("  <- grasp" if t == grasp else ""))
    return summary


def one_line(s: dict) -> str:
    c, f, a = s["depth_correction"], s["flags"], s["can_agreement"]
    return (f"{s['clip']}: grasp f{s['grasp_frame']} ({s['grasp_time_s']} s)  scale {c.get('scale')} (anchor {c.get('scale_from_can_anchor_alone')}) shift {c.get('grasp_centre_shift_along_ray_m')} m  "
            f"lift {f['max_lift_m']} m (MoGe-following {f['max_lift_m_if_depth_follows_moge_per_frame']})  tilt hand-rigid {f['max_tilt_deg_hand_rigid']} deg (unreliable)  centre-bowl min {f['min_centre_to_bowl_xy_m_after_grasp']} m  "
            f"valid hand {f['hand_valid_share']} can {f['can_valid_share_after_grasp']}  centre-vs-blob {a['centre_vs_can_blob_centroid_px_median']} px, on blob {a['frames_with_centre_on_the_can_blob']}/{a['frames_with_a_can_blob']}")


def all_clips(task: str, tag: str, missing_only: bool) -> List[str]:
    root = SIM / "runs" / "genvid" / task
    names = sorted(p.stem for p in (root / tag).glob("L*_s*.npz"))
    return [n for n in names if not (missing_only and (root / "recon" / n / "recon.npz").exists())]


@app.command()
def gpu(clips: List[str] = typer.Argument(None), task: str = "dv-pour-can", tag: str = "wan_v1", source: str = "npz",
        missing: bool = False, every: bool = False):
    """HaWoR + MoGe-2 for each clip (needs a GPU)."""
    clips = list(clips or []) or all_clips(task, tag, missing_only=not every)
    models = Models()
    for clip in clips:
        try:                                                         # e.g. a clip still being written must not stop the batch
            frames, fps, scene, K, out = load_clip(clip, task, tag, source)
            run_gpu(models, frames, K, out)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[gpu] {clip}: FAILED {type(e).__name__}: {e}", flush=True)


@app.command()
def geom(clips: List[str] = typer.Argument(None), task: str = "dv-pour-can", tag: str = "wan_v1", source: str = "npz",
         missing: bool = False, every: bool = False, quiet: bool = False):
    """World frame, grasp frame, depth correction, can, flags and diagnostics from the cached GPU outputs."""
    clips = list(clips or []) or all_clips(task, tag, missing_only=not every)
    lines = []
    for clip in clips:
        try:
            lines.append(one_line(geom_clip(clip, task, tag, source, verbose=not quiet)))
        except Exception as e:                                       # one bad clip must not stop the batch
            import traceback
            traceback.print_exc()
            lines.append(f"{clip}: FAILED {type(e).__name__}: {e}")
    print("\n".join(lines))


@app.command("all")
def both(clips: List[str] = typer.Argument(None), task: str = "dv-pour-can", tag: str = "wan_v1", source: str = "npz",
         missing: bool = False, every: bool = False, quiet: bool = True):
    """gpu then geom. Without clip names: --missing (default) = clips without a recon.npz, --every = all clips."""
    clips = list(clips or []) or all_clips(task, tag, missing_only=not every)
    if not clips:
        print("nothing to do")
        return
    gpu(clips, task, tag, source)
    geom(clips, task, tag, source, quiet=quiet)


if __name__ == "__main__":
    app()
