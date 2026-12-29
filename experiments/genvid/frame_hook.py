# Replay hook (DEXBENCH_YAM_REPLAY_DIAG): render the task's start scene WITHOUT the robot from the head camera and save it
# with the camera calibration and the object poses, as the first frame for a video generation model.
# Output: $GENVID_OUT/{frame.png, scene.json}.  Used by experiments/genvid/frames.sbatch with DEXBENCH_YAM_RENDER_HW=720x1280.
import json, os, sys, traceback
import numpy as np
from pathlib import Path
_out = Path(os.environ["GENVID_OUT"]); _out.mkdir(parents=True, exist_ok=True)
_base = server.sim.emb._base
try:
    import omni.usd
    from pxr import UsdGeom
    import isaaclab.sim as sim_utils
    stage = omni.usd.get_context().get_stage()
    hidden = []
    for side in ("left", "right"):
        for path in sim_utils.find_matching_prim_paths(_base.scene[f"{side}_robot"].cfg.prim_path):
            UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeInvisible(); hidden.append(str(path))
    print("GENVID hidden", hidden, flush=True)
except Exception:
    print("GENVID hide failed:\n" + traceback.format_exc(), flush=True)

def tick(server):
    if getattr(tick, "done", False) or int(server.ticks) < 10:
        return
    tick.done = True
    try:
        from PIL import Image
        img = np.asarray(server.obs["images"]["top_cam"])[..., :3].astype(np.uint8)
        Image.fromarray(img).save(_out / "frame.png")
        dv = sys.modules.get("dvkit"); objs = {}
        for n, sp in (dv._SPECS.items() if dv else []):
            st = dv._state(server.sim.emb._env, sp)
            objs[n] = {"pos": np.round(st.pos, 5).tolist(), "quat_xyzw": np.round(st.quat_xyzw, 5).tolist()}
        scene = {"size": [int(img.shape[1]), int(img.shape[0])], "intrinsics": server.sim.camera_intrinsics()["top_cam"], "pose": server.sim.camera_poses()["top_cam"],
                 "table_top": float(server.sim.task.table_top), "objects": objs, "layout": os.environ.get("DEXBENCH_DV_LAYOUT"), "sim_cameras": server.sim.simulator_cameras().get("top_cam")}
        (_out / "scene.json").write_text(json.dumps(scene, indent=1))
        print("GENVID saved", str(_out), img.shape, flush=True)
    except Exception:
        print("GENVID save failed:\n" + traceback.format_exc(), flush=True)
