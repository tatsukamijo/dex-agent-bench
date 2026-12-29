"""CPU check of an imported DexVerse task (no simulator): load tasks_dexverse/<task>/task.py for every demo layout and
run its success()/score()/distance() on that demo's own RECORDED object states (demos/demo_NN.npz). A faithful port
says not-success at the first frame and success at (or just before) the last, since every source demo ended in success.

    python scripts/tasks/dv_task_check.py dv-push-t [demo numbers...]

The task module may define JOINT_ORDER = {"object name": ["joint name", ...]} naming the columns of obj_<name>_joints.
on_step callbacks registered through dvkit are not run here; scoring that needs history must also work from states.
"""
import importlib, json, os, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, "/projects/work/yang-lab/users/tk3817/robocurve/yam-isaac-lab-arena"); sys.path.insert(0, str(REPO / "tasks_dexverse"))


def main(task, demos=None):
    from yam_arena import task_file as TF
    import dvkit
    d0 = REPO / "tasks_dexverse" / task
    index = json.loads((d0 / "demos" / "index.json").read_text())["demos"]
    ok = 0
    for e in index:
        k = e["demo"]
        if demos and k not in demos:
            continue
        os.environ["DEXBENCH_DV_LAYOUT"] = str(k)
        t = TF.load(d0 / "task.py")
        z = np.load(d0 / "demos" / f"demo_{k:02d}.npz")
        order = getattr(t.module, "JOINT_ORDER", {})

        def states(i, prev=None):
            out = {}
            for o in t.objects:
                n = o.name
                if isinstance(o, (dvkit.Marker, dvkit.Ghost)):  # drawn only: it stays where the task file put it
                    out[n] = dvkit._fixed_state(o)
                    continue
                if f"obj_{n}_pos" not in z:
                    raise KeyError(f"{n}: the demo has no recorded pose for it; it has {[f for f in z.files if f.startswith('obj_')]}")
                p = z[f"obj_{n}_pos"]; q = z[f"obj_{n}_quat"]
                v = (p[i] - p[i - 1]) * 20.0 if i > 0 else np.zeros(3)
                j = dict(zip(order.get(n, []), z[f"obj_{n}_joints"][i])) if f"obj_{n}_joints" in z else {}
                out[n] = dvkit.State(pos=p[i].copy(), quat_xyzw=q[i].copy(), lin_vel=v, ang_vel=np.zeros(3), low=p[i].copy(), high=p[i].copy(), joints=j)
            return out
        T = len(z["t"]); succ = [bool(t.success(states(i))) for i in range(T)]
        first = next((i for i, s in enumerate(succ) if s), None)
        sc = [float(t.score(states(i))) if t.score else float("nan") for i in (0, T - 1)]
        good = (not succ[0]) and (succ[-1] or any(succ[-5:]))
        ok += good
        print(f"demo {k:2d}  objects {len(t.objects)}  success at frame 0: {succ[0]}  at last frame: {succ[-1]}  first success frame: {first} of {T}  "
              f"score first/last: {sc[0]:.2f}/{sc[1]:.2f}  reachable {e['reachable_share']}  {'OK' if good else 'MISMATCH'}")
    print(f"{task}: {ok} demos consistent")


if __name__ == "__main__":
    main(sys.argv[1], [int(a) for a in sys.argv[2:]] or None)
