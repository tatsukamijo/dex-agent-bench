"""Turn DexJoCo-X human teleop episodes of the microwave task into in-context demonstrations.

Each 20 Hz episode (wrist pose + finger targets) is converted to the 56-dim action space, split into move_to calls
(Ramer-Douglas-Peucker on the normalised trajectory, capped per call), re-executed through MicrowaveEnv and saved in the
same demo.json format as dexicl.demos (observation before each call, the call, a templated note, the final done).
"""
import argparse, json, os, shutil
from pathlib import Path
import numpy as np
from PIL import Image

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("DEXICL_TASK", "microwave")
from dexicl import actions as A  # noqa: E402
from dexicl.mw_env import (MicrowaveEnv, EPISODES, CAMERAS, pose_to_eef, sample_layout,  # noqa: E402
                           MAX_POS_DELTA, MAX_ROT_DELTA)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "dexjoco" / "manifest_bimanual_microwave_cook.json"
EXTRA_PRESS_FRAMES = 6          # the recordings stop at the first START contact; continue the approach for 0.3 s
TOL = {"pos": float(os.environ.get("MW_TOL_POS", 0.06)), "rot": float(os.environ.get("MW_TOL_ROT", 0.6)),
       "finger": float(os.environ.get("MW_TOL_FINGER", 0.6))}   # max deviation of the piecewise-linear chunking
MAX_FRAMES_PER_CHUNK = int(os.environ.get("MW_MAX_FRAMES", 120))   # 6 s of the original motion
CHUNK_POS_CAP = 0.9 * MAX_POS_DELTA
CHUNK_ROT_CAP = 0.9 * MAX_ROT_DELTA
SIDES_K = {"right": 0, "left": 1}   # DexJoCo stores right before left


def scene_seed(scene):
    for r in json.loads(MANIFEST.read_text()):
        if r["hand"] == "sharpa_wave" and r["scene_id"] == scene:
            return int(r["seed"])
    raise KeyError(scene)


def episode_frames(env, scene):
    """(T, 56) absolute targets in our action space, one per 20 Hz frame, plus the press extrapolation."""
    z = np.load(EPISODES / scene / "native.npz")
    S, Ac = z["state"].astype(float), z["action"].astype(float)
    v = (S[-1, :, 0:3] - S[-6, :, 0:3]) / 5.0
    tail = np.repeat(S[-1:], EXTRA_PRESS_FRAMES, axis=0)
    tail[:, :, 0:3] += v[None] * np.arange(1, EXTRA_PRESS_FRAMES + 1)[:, None, None]
    S = np.concatenate([S, tail]); Ac = np.concatenate([Ac, np.repeat(Ac[-1:], EXTRA_PRESS_FRAMES, axis=0)])
    m, d = env.model, env.data
    F = np.zeros((S.shape[0], A.N_DIMS))
    for s, k in SIDES_K.items():
        # constant flange -> grasp-site transform from the model
        Rf = d.site_xmat[env.flange_site[s]].reshape(3, 3); pf = d.site_xpos[env.flange_site[s]]
        Rs = d.site_xmat[env.grasp_site[s]].reshape(3, 3); ps = d.site_xpos[env.grasp_site[s]]
        t_fs, R_fs = Rf.T @ (ps - pf), Rf.T @ Rs
        i0 = A.DIM_INDEX[f"{s}_x"]
        for t in range(S.shape[0]):
            q = S[t, k, 3:7]; Rw = np.zeros(9); import mujoco; mujoco.mju_quat2Mat(Rw, q); Rw = Rw.reshape(3, 3)
            F[t, i0:i0 + 6] = pose_to_eef(S[t, k, 0:3] + Rw @ t_fs, Rw @ R_fs)
            F[t, i0 + 6:i0 + 28] = Ac[t, k, 6:28]
        for j in range(3, 6):
            F[:, i0 + j] = np.unwrap(F[:, i0 + j])
    return F


def _scale():
    w = np.zeros(A.N_DIMS)
    for s in A.SIDES:
        i0 = A.DIM_INDEX[f"{s}_x"]
        w[i0:i0 + 3] = 1 / TOL["pos"]; w[i0 + 3:i0 + 6] = 1 / TOL["rot"]; w[i0 + 6:i0 + 28] = 1 / TOL["finger"]
    return w


def rdp(Y, eps):
    """Ramer-Douglas-Peucker breakpoints (indices) for a multi-dim trajectory under max-norm deviation."""
    def rec(a, b, out):
        if b - a < 2:
            return
        seg = Y[a] + (Y[b] - Y[a]) * (np.arange(a, b + 1) - a)[:, None] / (b - a)
        dev = np.abs(Y[a:b + 1] - seg).max(axis=1)
        i = int(dev.argmax())
        if dev[i] > eps:
            rec(a, a + i, out); out.add(a + i); rec(a + i, b, out)
    out = {0, len(Y) - 1}
    rec(0, len(Y) - 1, out)
    return sorted(out)


def chunk_breakpoints(F):
    bps = rdp(F * _scale(), 1.0)
    # enforce per-call limits by subdividing
    out = [bps[0]]
    for a, b in zip(bps[:-1], bps[1:]):
        n = 1
        while True:
            ok = (b - a) / n <= MAX_FRAMES_PER_CHUNK
            for s in A.SIDES:
                i0 = A.DIM_INDEX[f"{s}_x"]
                ok &= np.linalg.norm(F[b, i0:i0 + 3] - F[a, i0:i0 + 3]) / n <= CHUNK_POS_CAP
                ok &= np.abs(F[b, i0 + 3:i0 + 6] - F[a, i0 + 3:i0 + 6]).max() / n <= CHUNK_ROT_CAP
            if ok:
                break
            n += 1
        out += [a + int(round((b - a) * j / n)) for j in range(1, n + 1)]
    return out


class Narrator:
    """Templated per-hand phase notes from the env state before the call and the call's target."""
    def __init__(self, env):
        self.env = env; self.opened = False; self.max_open = 0.0; self.grasped = False; self.released = False; self.closing = False

    def closure(self, vec, side):
        i0 = A.DIM_INDEX[f"{side}_index_MCP_FE"]
        return float(np.mean([vec[A.DIM_INDEX[f"{side}_{j}_MCP_FE"]] for j in ("index", "middle", "ring", "pinky")]))

    def note(self, target):
        e = self.env; d = e.data
        door = e.door_angle(); self.max_open = max(self.max_open, -door)
        if -door > 0.5:
            self.opened = True
        inside = e.hot_dog_inside()
        table_z = e.z0["table"] + e.layout["table_dh"] + 0.92
        lifted = float(d.xpos[e.hot_dog][2] - table_z) > 0.06
        cur = e.cmd; cl_r_now, cl_r_tgt = self.closure(cur, "right"), self.closure(target, "right")
        cl_l_now, cl_l_tgt = self.closure(cur, "left"), self.closure(target, "left")
        touching = e.hand_hot_dog_contact()
        if touching and cl_r_now > 0.4:
            self.grasped = True
        if self.grasped and inside and cl_r_now < 0.3 and not touching:
            self.released = True
        il = A.DIM_INDEX["left_x"]
        if self.opened and inside and (target[il] - cur[il] > 0.04 or door > -self.max_open + 0.1):
            self.closing = True
        # right hand
        if e.pressed:
            r = "holds still; the START button has been pressed"
        elif self.released and door > -0.05:
            r = "moves with the fingers extended to the keypad on the right of the microwave front and pushes the green START button"
        elif self.released:
            r = "withdraws from the microwave opening now that the hot dog rests on the tray"
        elif self.grasped and inside and cl_r_tgt < 0.3:
            r = "lowers the hot dog onto the tray and opens the fingers to release it"
        elif self.grasped:
            r = "carries the hot dog up and around into the open microwave"
        elif cl_r_tgt > 0.4 and cl_r_now <= 0.4:
            r = "closes the fingers and thumb around the hot dog"
        else:
            r = "descends over the hot dog with the palm down and the fingers spread"
        # left hand
        if not self.opened:
            if cl_l_tgt > 0.4 and cl_l_now <= 0.4:
                l = "closes its fingers on the door handle"
            elif cl_l_now > 0.4:
                l = "grips the handle and swings the door open toward the left"
            else:
                l = "reaches for the door handle on the front of the microwave"
        elif self.closing and door < -0.05:
            l = "pushes the open door shut"
        elif self.closing:
            l = "stays clear of the closed door"
        elif cl_l_now > 0.4:
            l = "keeps pulling the door fully open, then lets go"
        else:
            l = "releases the handle and holds clear of the doorway while the right hand works"
        return f"Left hand {l}. Right hand {r}."


def record_demo(env, scene, out):
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    seed = scene_seed(scene)
    obs = env.reset(seed=seed)
    F = episode_frames(env, scene)
    bps = chunk_breakpoints(F)
    narrator = Narrator(env)
    steps = []

    def save_obs(obs, idx):
        Image.fromarray(obs["composite"]).save(out / f"obs_{idx:02d}.png")
        for cam in CAMERAS:
            Image.fromarray(obs["images"][cam]).save(out / f"obs_{idx:02d}_{cam}.png")
        return {"step": obs["step"], "text": obs["text"], "state": obs["state"], "object_pos": obs["object_pos"]}

    cur = save_obs(obs, 0)
    for i, b in enumerate(bps[1:]):
        target = F[b].copy()
        note = narrator.note(target)
        rep = env.execute(target)
        nxt = env.observe(rep["approver"])
        steps.append({"obs": cur, "action": {"targets": A.vec_to_dict(env.cmd), "note": note}, "report": rep,
                      "source_frames": [int(bps[i]), int(b)]})
        cur = save_obs(nxt, i + 1)
    env.settle(1.0)
    final = {"obs": cur, "action": {"done": {"summary": "Opened the microwave with the left hand, placed the hot dog inside with the right hand, "
                                                        "closed the door with the left hand and pressed START with the right hand.",
                                             "hindsight": "none"}}}
    meta = {"seed": seed, "side": "bimanual", "scene": scene, "object_init": env.object_init, "layout": env.layout,
            "instruction": env.instruction, "metrics": env.metrics(), "n_steps": len(steps), "source_frames": int(F.shape[0])}
    (out / "demo.json").write_text(json.dumps({"meta": meta, "steps": steps, "final": final}, indent=1))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "demos_microwave"))
    ap.add_argument("--scenes", nargs="+", default=[f"scene_{i:03d}" for i in range(5)])
    a = ap.parse_args()
    env = MicrowaveEnv()
    for sc in a.scenes:
        meta = record_demo(env, sc, Path(a.out) / sc)
        print(sc, "success" if meta["metrics"]["success"] else "FAIL", meta["n_steps"], "calls", meta["metrics"])
