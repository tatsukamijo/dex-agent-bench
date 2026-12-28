"""Convert the YAM + Sharpa Wave descriptions (tools/yam_sharpa_urdf.py) to USD with Isaac Lab's URDF importer.

    python tools/yam_sharpa_convert.py <dir with yam_sharpa_left.urdf and yam_sharpa_right.urdf>

Run with the Python of the Isaac Lab-Arena environment, on a GPU node. Same settings as yam-isaac-lab-arena's
scripts/convert_usd.py for the bare arm (fixed base, zero drive gains: the actuator configuration sets them, the
"physx" physics variant, articulation root moved off the `base` rigid body), except that links joined by fixed joints
are merged: the hand's flange, wrist and palm become part of the `gripper` link, and each fingertip pad part of its
last finger segment. Writes <dir>/usd_<side>/... and <dir>/assets.json with the USD paths, the bodies and the joints.
"""
import json, shutil, sys
from pathlib import Path

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg  # noqa: E402
from pxr import Usd, UsdPhysics  # noqa: E402

ROOT_SCHEMAS = ("PhysicsArticulationRootAPI", "PhysxArticulationAPI", "NewtonArticulationRootAPI")
ROOT_PROPERTY_PREFIXES = ("physxArticulation:", "newton:selfCollisionEnabled")


def fix_articulation_root(usd):
    """The importer leaves the articulation root on the `base` rigid body, which PhysX treats as a floating base; move
    the root schemas to the asset's default prim (as convert_usd.py does for the bare arm)."""
    stage = Usd.Stage.Open(str(usd))
    root_prim = stage.GetDefaultPrim()
    roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1:
        raise RuntimeError(f"expected one articulation root, found {[str(r.GetPath()) for r in roots]}")
    old = roots[0]
    if not old.HasAPI(UsdPhysics.RigidBodyAPI):
        return f"root already on {old.GetPath()}"
    stage.SetEditTarget(Usd.EditTarget(stage.GetRootLayer()))
    listed = []
    for spec in old.GetPrimStack():
        if spec.HasInfo("apiSchemas"):
            listed += [t for t in spec.GetInfo("apiSchemas").GetAddedOrExplicitItems() if t in ROOT_SCHEMAS]
    listed = list(dict.fromkeys(listed))
    moved = []
    for prop in old.GetAuthoredProperties():
        if prop.GetName().startswith(ROOT_PROPERTY_PREFIXES):
            if not prop.FlattenTo(root_prim):
                raise RuntimeError(f"could not copy {prop.GetPath()}")
            moved.append(prop.GetName())
    for name in listed:
        if not root_prim.AddAppliedSchema(name):
            raise RuntimeError(f"could not apply {name}")
    for name in listed:
        old.RemoveAppliedSchema(name)
    for name in moved:
        old.RemoveProperty(name)
    stage.GetRootLayer().Save()
    return f"root moved from {old.GetPath()} to {root_prim.GetPath()} ({listed})"


FINGERS = ("thumb", "index", "middle", "ring", "pinky")
PALM = "gripper"                                        # after merging, the hand's palm is part of this body
PALM_NEAR = ("_MCP_VL", "_PP", "_CMC_VL", "_MC")        # the finger bodies that sit at the palm


def filter_finger_pairs(usd):
    """With self-collision on, PhysX only skips pairs joined by a joint. The convex collision shapes of bodies two
    joints apart in one finger (and of the knuckle bodies and the palm) overlap at rest, which locks the finger's
    middle and tip joints. Skip collisions inside each finger and between the palm and the bodies at its knuckles;
    finger against finger, thumb against finger and fingertip against palm still collide."""
    stage = Usd.Stage.Open(str(usd))
    stage.SetEditTarget(Usd.EditTarget(stage.GetRootLayer()))
    bodies = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    n = 0
    for f in FINGERS:
        links = [b for b in bodies if b.startswith(f + "_")]
        for a in links:
            others = [bodies[b].GetPath() for b in links if b != a]
            if a.endswith(PALM_NEAR):
                others.append(bodies[PALM].GetPath())
            rel = UsdPhysics.FilteredPairsAPI.Apply(bodies[a]).CreateFilteredPairsRel()
            for o in others:
                rel.AddTarget(o); n += 1
    stage.GetRootLayer().Save()
    return f"{n} collision pairs skipped inside fingers and at the knuckles"


def describe(usd):
    stage = Usd.Stage.Open(str(usd))
    root = str(stage.GetDefaultPrim().GetPath())
    bodies, joints = {}, {}
    for p in stage.Traverse(Usd.TraverseInstanceProxies()):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            mass = UsdPhysics.MassAPI(p).GetMassAttr().Get() if p.HasAPI(UsdPhysics.MassAPI) else None
            bodies[p.GetName()] = {"path": str(p.GetPath())[len(root):], "mass": mass}
        if p.IsA(UsdPhysics.RevoluteJoint):
            j = UsdPhysics.RevoluteJoint(p)
            joints[p.GetName()] = {"lower_deg": j.GetLowerLimitAttr().Get(), "upper_deg": j.GetUpperLimitAttr().Get(), "axis": str(j.GetAxisAttr().Get())}
    colliders = sum(1 for p in stage.Traverse(Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.CollisionAPI))
    return {"default_prim": root, "bodies": bodies, "joints": joints, "colliders": colliders,
            "total_mass": sum(b["mass"] or 0.0 for b in bodies.values())}


def main():
    d = Path(sys.argv[1]).resolve()
    out = {}
    for side in ("left", "right"):
        urdf, usd_dir = d / f"yam_sharpa_{side}.urdf", d / f"usd_{side}"
        if usd_dir.exists():
            shutil.rmtree(usd_dir)                      # the importer never overwrites
        cfg = UrdfConverterCfg(
            asset_path=str(urdf), usd_dir=str(usd_dir), fix_base=True, merge_fixed_joints=True, self_collision=True,
            collision_from_visuals=False,
            joint_drive=UrdfConverterCfg.JointDriveCfg(drive_type="force", target_type="position",
                                                       gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)),
            physics_variant="physx", force_usd_conversion=True)
        usd = Path(UrdfConverter(cfg).usd_path)
        note = fix_articulation_root(usd)
        note += "; " + filter_finger_pairs(usd)
        info = describe(usd)
        print(f"[convert] {side}: {usd}\n[convert]   {note}\n[convert]   {len(info['bodies'])} bodies, {len(info['joints'])} revolute joints, "
              f"{info['colliders']} colliders, {info['total_mass']:.3f} kg", flush=True)
        print(f"[convert]   bodies: {sorted(info['bodies'])}", flush=True)
        out[side] = {"usd": str(usd), "urdf": str(urdf), **info}
    (d / "assets.json").write_text(json.dumps(out, indent=1))
    print("CONVERT_OK", d / "assets.json", flush=True)


try:
    main()
except Exception:
    import traceback
    traceback.print_exc(); sys.stdout.flush()
    import os
    os._exit(1)
import os  # noqa: E402
sys.stdout.flush()
os._exit(0)                                             # Kit can hang on a normal exit
