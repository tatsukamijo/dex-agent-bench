"""dvkit: objects from USD files (DexVerse's own assets) in yam_arena task files.

yam_arena task files take single primitives (Box, Cylinder, Sphere) and Arena library assets. The tasks imported from
DexVerse need that project's object files so the geometry matches the recorded finger motion. dvkit adds one object kind:

    import pathlib, sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
    from dvkit import ASSETS, usd

    CAN = usd("can", ASSETS / "ycb/005_tomato_soup_can/tomato_soup_can.usd", pos=(0.4, 0.0, 0.80), quat_xyzw=(...), mass=0.3)
    BOWL = usd("bowl", ASSETS / "synthesis/.../bowl.usd", pos=..., scale=1.5, kinematic=True)
    BOARD = usd("nail_board", ASSETS / "dexverse_authored/nail_board/nail_board.usd", pos=...,
                joints=[Joint("nail_prismatic", stiffness=0.0, damping=5.0, start=0.07)])
    OBJECTS = [CAN, BOWL, BOARD]

- A file without moving joints becomes ONE rigid body at `pos` / `quat_xyzw` (the pose of the file's origin, as the
  source simulator reports an object's root pose): loose with `mass`, or held in place with `kinematic=True`.
- A file with joints listed in `joints` stays an articulation as authored (its own bodies, joints and root).
- A file that authors colliders keeps exactly those; a file with none gets one per drawn shape (convex decomposition
  for meshes). `collide=False` switches every collider off (goal outlines).
- Per object: `gravity=False`, `solver=(position, velocity iterations)`, `max_depenetration`, `contact_offset`;
  per `Joint`: stiffness, damping, friction, dynamic_friction, armature, effort and velocity limits, start, limits.
- `marker(...)` and `ghost_box(...)` are drawn only: nothing collides with them and they never move.
- The server log gets one "DVKIT author" line per object (collider and joint counts) and "DVKIT settle" lines for the
  first control steps (how far each object moved from where it was put).
- success()/score() receive a `State` per object: the origin's pose and velocities, and `joints` by name.

The hooking technique (patching yam_arena.scene and the embodiment from the task file's import, without modifying
yam_arena) is the one of robocurve/benchmark-tasks' labkit.py; this is a smaller, separate implementation.
Everything that needs Isaac Sim is imported lazily: importing this module needs only numpy and yam_arena's pure-Python parts.
"""
from __future__ import annotations

import importlib.abc
import importlib.util
import pathlib
import sys
from dataclasses import dataclass, field

import numpy as np
from yam_arena.task_file import Box, ObjectState, Sphere

ASSETS = pathlib.Path("/projects/work/yang-lab/users/tk3817/sim/dexverse/assets/core/core_assets")
__all__ = ["ASSETS", "Joint", "Usd", "Marker", "Ghost", "State", "usd", "marker", "ghost_box", "on_step", "on_reset"]

_SPECS: dict = {}
_DRAWN: dict = {}


@dataclass(frozen=True)
class Joint:
    """A joint of an articulated file, by its prim name. Positions in metres (slides) or radians (hinges)."""
    name: str
    stiffness: float = 0.0
    damping: float = 0.0
    friction: float | None = None
    start: float = 0.0
    target: float | None = None      # drive target; default: start
    lower: float | None = None       # override the authored limits
    upper: float | None = None
    armature: float | None = None
    dynamic_friction: float | None = None
    effort_limit: float | None = None      # N or N m; None keeps the file's
    velocity_limit: float | None = None    # m/s or rad/s; None keeps the file's


@dataclass(frozen=True)
class Usd(Box):
    usd: str = ""
    quat_xyzw: tuple = (0.0, 0.0, 0.0, 1.0)
    scale: tuple = (1.0, 1.0, 1.0)
    kinematic: bool = False
    collide: bool = True
    friction: tuple | None = None            # (static, dynamic) for every collider of the object
    joints: tuple = ()
    fix_base: str | None = None              # articulations: name of the body prim to pin to the world, if the file does not
    collider: str | None = None              # approximation for meshes that carry none: default convexDecomposition
    solver: tuple = (16, 1)                  # PhysX position / velocity iterations of the body or articulation
    max_depenetration: float = 1.0           # m/s
    contact_offset: float | None = 0.002     # None: keep what the file authors (or the PhysX default)
    gravity: bool = True                     # False: no gravity on any body of the object

    def _check(self) -> None:
        if not pathlib.Path(self.usd).is_file():
            raise ValueError(f"{self.name}: no USD file at {self.usd}")

    @property
    def free(self) -> bool:
        return False                          # never jittered: the layout comes from a recorded demo


def usd(name, path, pos, quat_xyzw=(0.0, 0.0, 0.0, 1.0), scale=1.0, mass=None, kinematic=False, collide=True, friction=None,
        joints=(), fix_base=None, collider=None, solver=(16, 1), max_depenetration=1.0, contact_offset=0.002, gravity=True) -> Usd:
    sc = (float(scale),) * 3 if np.isscalar(scale) else tuple(float(v) for v in scale)
    q = np.asarray(quat_xyzw, float)
    return Usd(name=name, pos=tuple(float(v) for v in pos), size=(0.05, 0.05, 0.05), mass=mass, color=(0.5, 0.5, 0.5), yaw=0.0,
               usd=str(path), quat_xyzw=tuple((q / np.linalg.norm(q)).tolist()), scale=sc, kinematic=bool(kinematic), collide=bool(collide),
               friction=None if friction is None else tuple(friction), joints=tuple(joints), fix_base=fix_base, collider=collider,
               solver=(int(solver[0]), int(solver[1])), max_depenetration=float(max_depenetration), contact_offset=contact_offset, gravity=bool(gravity))


@dataclass(frozen=True)
class Marker(Sphere):
    """A coloured ball that is only drawn: nothing collides with it. For goal positions the source shows as a marker."""

    @property
    def free(self) -> bool:
        return False


def marker(name, pos, radius=0.015, color=(0.1, 0.8, 0.2)) -> Marker:
    return Marker(name=name, pos=tuple(float(v) for v in pos), color=tuple(color), mass=None, yaw=0.0, radius=float(radius))


@dataclass(frozen=True)
class Ghost(Box):
    """A coloured box that is only drawn: nothing collides with it (props the source keeps without collision)."""

    @property
    def free(self) -> bool:
        return False


def ghost_box(name, pos, size, color=(0.8, 0.8, 0.8), yaw=0.0) -> Ghost:
    return Ghost(name=name, pos=tuple(float(v) for v in pos), size=tuple(float(v) for v in size), mass=None, color=tuple(color), yaw=float(yaw))


def _fixed_state(spec) -> "State":
    p = np.array(spec.pos, float)
    h = float(getattr(spec, "yaw", 0.0)) / 2
    return State(pos=p, quat_xyzw=np.array([0.0, 0.0, np.sin(h), np.cos(h)]), lin_vel=np.zeros(3), ang_vel=np.zeros(3), low=p.copy(), high=p.copy())


@dataclass(frozen=True)
class State(ObjectState):
    """An object's origin pose (world frame), velocities and joint positions by joint name. `low`/`high` are not computed."""
    joints: dict = field(default_factory=dict)

    def rotation(self) -> np.ndarray:
        x, y, z, w = self.quat_xyzw
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

    def to_world(self, local) -> np.ndarray:
        return np.asarray(self.pos, float) + self.rotation() @ np.asarray(local, float)


# -- authoring ----------------------------------------------------------------------------------------------------------
def _author(prim_path: str, cfg, translation=None, orientation=None, **kwargs):
    """Reference the file under `prim_path`/model and give it the physics the spec asks for."""
    import isaaclab.sim as sim_utils
    from isaaclab.sim.utils import bind_physics_material
    from isaaclab.sim.utils.stage import get_current_stage
    from pxr import Gf, PhysxSchema, Sdf, Usd as U, UsdGeom, UsdPhysics

    spec: Usd = _SPECS[cfg.part_name]
    stage = get_current_stage()
    root = UsdGeom.Xform.Define(stage, prim_path)
    root.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*(translation or (0.0, 0.0, 0.0))))
    x, y, z, w = orientation if orientation is not None else (0.0, 0.0, 0.0, 1.0)
    root.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, x, y, z))
    mpath = f"{prim_path}/model"
    mprim = stage.DefinePrim(mpath, "Xform")
    mprim.GetReferences().AddReference(spec.usd)
    xf = UsdGeom.Xformable(mprim)
    xf.ClearXformOpOrder()                      # the file's own root transform is replaced: the spec's pose is the origin's pose
    xf.AddScaleOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*spec.scale))
    for _ in range(8):                          # instances can nest: un-instance until a pass finds none
        inst = [p for p in U.PrimRange(mprim) if p.IsInstanceable()]
        if not inst:
            break
        for p in inst:
            p.SetInstanceable(False)
    prims = list(U.PrimRange(mprim))

    # colliders: a file that authors any keeps exactly those; a file with none gets one per drawn shape
    authored = any(p.HasAPI(UsdPhysics.CollisionAPI) for p in prims)
    for p in prims:
        if authored:
            pass
        elif p.IsA(UsdGeom.Mesh) and not p.HasAPI(UsdPhysics.CollisionAPI) and spec.collide:
            if UsdGeom.Imageable(p).ComputePurpose() == UsdGeom.Tokens.guide:
                continue
            UsdPhysics.CollisionAPI.Apply(p)
            UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr(spec.collider or "convexDecomposition")
        elif p.IsA(UsdGeom.Gprim) and not p.HasAPI(UsdPhysics.CollisionAPI) and spec.collide and not p.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(p)
        if p.HasAPI(UsdPhysics.CollisionAPI):
            if not spec.collide:
                UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)
            else:
                if spec.contact_offset is not None:
                    pc = PhysxSchema.PhysxCollisionAPI.Apply(p)
                    pc.CreateContactOffsetAttr(float(spec.contact_offset))
                    pc.CreateRestOffsetAttr(0.0)
    if spec.friction is not None and spec.collide:
        phys = f"{prim_path}/Looks/physics"
        pm = sim_utils.RigidBodyMaterialCfg(static_friction=spec.friction[0], dynamic_friction=spec.friction[1])
        pm.func(phys, pm)
        for p in prims:
            if p.HasAPI(UsdPhysics.CollisionAPI):
                bind_physics_material(str(p.GetPath()), phys, stage=stage)

    print(f"DVKIT author {spec.name}: {len(prims)} prims, colliders {sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in prims)} "
          f"(authored in file: {authored}), meshes {sum(p.IsA(UsdGeom.Mesh) for p in prims)}, bodies in file "
          f"{sum(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in prims)}, joints {[p.GetName() for p in prims if p.IsA(UsdPhysics.Joint)]}, "
          f"still instanced {sum(p.IsInstanceable() or p.IsInstanceProxy() for p in prims)}", flush=True)
    if spec.collide and not any(p.HasAPI(UsdPhysics.CollisionAPI) for p in prims):
        raise RuntimeError(f"{spec.name}: no collider ended up on {spec.usd}")
    if not spec.joints:
        # one rigid body at the file's origin: nested bodies and the joints between them go
        for p in prims:
            if p != mprim and p.HasAPI(UsdPhysics.RigidBodyAPI):
                p.RemoveAPI(UsdPhysics.RigidBodyAPI)
            if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if p.IsA(UsdPhysics.Joint):
                p.SetActive(False)
            if p != mprim and p.HasAPI(UsdPhysics.MassAPI) and spec.mass is not None:
                p.RemoveAPI(UsdPhysics.MassAPI)
        rb = UsdPhysics.RigidBodyAPI.Apply(mprim)
        rb.CreateKinematicEnabledAttr(bool(spec.kinematic))
        if spec.mass is not None:
            UsdPhysics.MassAPI.Apply(mprim).CreateMassAttr(float(spec.mass))
        prb = PhysxSchema.PhysxRigidBodyAPI.Apply(mprim)
        prb.CreateSolverPositionIterationCountAttr(spec.solver[0])
        prb.CreateSolverVelocityIterationCountAttr(spec.solver[1])
        prb.CreateMaxDepenetrationVelocityAttr(spec.max_depenetration)
        prb.CreateDisableGravityAttr(not spec.gravity)
        return root.GetPrim()

    # an articulation, as authored
    byname = {p.GetName(): p for p in prims if p.IsA(UsdPhysics.Joint)}
    for p in prims:
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            prb = PhysxSchema.PhysxRigidBodyAPI.Apply(p)
            prb.CreateDisableGravityAttr(not spec.gravity)
            prb.CreateMaxDepenetrationVelocityAttr(spec.max_depenetration)
    for js in spec.joints:
        jp = byname[js.name]
        hinge = jp.IsA(UsdPhysics.RevoluteJoint)
        kind, k = ("angular", 180.0 / np.pi) if hinge else ("linear", 1.0)
        joint = UsdPhysics.RevoluteJoint(jp) if hinge else UsdPhysics.PrismaticJoint(jp)
        if js.lower is not None:
            joint.GetLowerLimitAttr().Set(js.lower * k)
        if js.upper is not None:
            joint.GetUpperLimitAttr().Set(js.upper * k)
        drive = UsdPhysics.DriveAPI.Apply(jp, kind)
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr().Set(js.stiffness / k)
        drive.CreateDampingAttr().Set(js.damping / k)
        drive.CreateTargetPositionAttr().Set((js.start if js.target is None else js.target) * k)
        if js.effort_limit is not None:
            drive.CreateMaxForceAttr().Set(float(js.effort_limit))
        if js.velocity_limit is not None:
            PhysxSchema.PhysxJointAPI.Apply(jp).CreateMaxJointVelocityAttr().Set(js.velocity_limit * k)
        if js.friction is not None:
            PhysxSchema.PhysxJointAPI.Apply(jp).CreateJointFrictionAttr().Set(js.friction)
        st = PhysxSchema.JointStateAPI.Apply(jp, kind)
        st.CreatePositionAttr().Set(js.start * k)
        st.CreateVelocityAttr().Set(0.0)
    roots = [p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    for p in roots[1:]:                         # a file may mark more than one prim; PhysX takes one
        p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    if spec.fix_base:
        base = next(p for p in prims if p.GetName() == spec.fix_base)
        anchor = UsdPhysics.FixedJoint.Define(stage, f"{prim_path}/fixed_to_world")
        anchor.CreateBody1Rel().SetTargets([base.GetPath()])
        m = Gf.Transform(UsdGeom.Xformable(base).ComputeLocalToWorldTransform(U.TimeCode.Default()))   # where the base stands now
        t, r = m.GetTranslation(), m.GetRotation().GetQuat()
        anchor.CreateLocalPos0Attr().Set(Gf.Vec3f(*t))
        anchor.CreateLocalRot0Attr().Set(Gf.Quatf(float(r.GetReal()), *[float(v) for v in r.GetImaginary()]))
        anchor.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        anchor.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        for p in roots:
            p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
        roots = [root.GetPrim()]
    if not roots:
        UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim()); roots = [root.GetPrim()]
    art = PhysxSchema.PhysxArticulationAPI.Apply(roots[0])
    art.CreateEnabledSelfCollisionsAttr(False)
    art.CreateSolverPositionIterationCountAttr(spec.solver[0])
    art.CreateSolverVelocityIterationCountAttr(spec.solver[1])
    return root.GetPrim()


def _arena_object(spec: Usd):
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg
    from isaaclab.sim.utils import clone
    from isaaclab.utils import configclass
    from isaaclab_arena.assets.object import Object
    from isaaclab_arena.assets.object_type import ObjectType
    from isaaclab_arena.utils.pose import Pose

    @configclass
    class DvSpawnerCfg(SpawnerCfg):
        func: object = clone(_author)
        part_name: str = ""

    class DvObject(Object):
        def _generate_articulation_cfg(self):
            extra = lambda j: {k: v for k, v in (("armature", j.armature), ("dynamic_friction", j.dynamic_friction), ("effort_limit_sim", j.effort_limit), ("velocity_limit_sim", j.velocity_limit)) if v is not None}
            actuators = {j.name: ImplicitActuatorCfg(joint_names_expr=[j.name], stiffness=j.stiffness, damping=j.damping, friction=j.friction, **extra(j))
                         for j in spec.joints}
            init = ArticulationCfg.InitialStateCfg(joint_pos={j.name: (j.start if j.target is None else j.target) for j in spec.joints})
            cfg = ArticulationCfg(prim_path=self.prim_path, spawn=self.spawner_cfg, actuators=actuators, init_state=init)
            return self._add_initial_pose_to_cfg(cfg)

    return DvObject(name=spec.name, object_type=ObjectType.ARTICULATION if spec.joints else ObjectType.RIGID,
                    spawner_cfg=DvSpawnerCfg(part_name=spec.name),
                    initial_pose=Pose(position_xyz=tuple(spec.pos), rotation_xyzw=tuple(spec.quat_xyzw)))


# -- reading state ------------------------------------------------------------------------------------------------------
def _np(x) -> np.ndarray:
    return getattr(x, "torch", x).detach().cpu().numpy().astype(np.float64)


def _state(environment, spec: Usd) -> State:
    base = environment.unwrapped
    asset = base.scene[spec.name]
    origin = _np(base.scene.env_origins[0])
    pose = _np(asset.data.root_link_pose_w)[0]
    vel = _np(asset.data.root_vel_w)[0] if hasattr(asset.data, "root_vel_w") else np.zeros(6)
    joints = {}
    if spec.joints:
        names = list(asset.joint_names)
        q = _np(asset.data.joint_pos)[0]
        joints = {n: float(q[i]) for i, n in enumerate(names)}
    p = pose[:3] - origin
    return State(pos=p, quat_xyzw=pose[3:7], lin_vel=vel[:3], ang_vel=vel[3:6], low=p.copy(), high=p.copy(), joints=joints)


# -- hooks into yam_arena -----------------------------------------------------------------------------------------------
_STEP: list = []
_COUNT = [0]
_RESET: list = []


def on_step(fn):
    """Register fn(env) to run after every control step, before scoring."""
    _STEP.append(fn)
    return fn


def on_reset(fn):
    _RESET.append(fn)
    return fn


def _patch_scene(scene) -> None:
    if getattr(scene, "_dvkit", False):
        return
    base_object, base_states = scene.task_object, scene.object_states

    def task_object(spec):
        if isinstance(spec, (Marker, Ghost)):
            _DRAWN[spec.name] = spec
            import isaaclab.sim as sim_utils
            from isaaclab_arena.assets.object import Object
            from isaaclab_arena.assets.object_type import ObjectType
            from isaaclab_arena.utils.pose import Pose
            from yam_arena.station import linear_rgb
            look = sim_utils.PreviewSurfaceCfg(diffuse_color=linear_rgb(spec.color), roughness=0.4)
            q = _fixed_state(spec).quat_xyzw
            cfg = sim_utils.SphereCfg(radius=spec.radius, visual_material=look) if isinstance(spec, Marker) else sim_utils.CuboidCfg(size=tuple(spec.size), visual_material=look)
            return Object(name=spec.name, object_type=ObjectType.BASE, spawner_cfg=cfg, initial_pose=Pose(position_xyz=tuple(spec.pos), rotation_xyzw=tuple(float(v) for v in q)))
        if isinstance(spec, Usd):
            _SPECS[spec.name] = spec
            return _arena_object(spec)
        return base_object(spec)

    def object_states(environment, names):
        plain = [n for n in names if n not in _SPECS and n not in _DRAWN]
        out = base_states(environment, plain) if plain else {}
        for n in names:
            if n in _SPECS:
                out[n] = _state(environment, _SPECS[n])
            elif n in _DRAWN:                      # drawn only: it never moves
                out[n] = _fixed_state(_DRAWN[n])
        return {n: out[n] for n in names}

    scene.task_object, scene.object_states = task_object, object_states
    scene._dvkit = True


def _patch_embodiment(module) -> None:
    cls = module.YamArenaEmbodiment
    if getattr(cls, "_dvkit", False):
        return
    base_step, base_reset = cls._task_step, cls.reset

    def _task_step(self, *a, **k):
        for fn in _STEP:
            fn(self._env)
        _COUNT[0] += 1
        if _COUNT[0] in (1, 2, 4, 8):           # settle check in the server log: where each object is against where it was put
            for n, sp in _SPECS.items():
                try:
                    st = _state(self._env, sp)
                    d = np.asarray(st.pos) - np.asarray(sp.pos)
                    print(f"DVKIT settle step {_COUNT[0]} {n}: moved {np.round(d * 1000, 1).tolist()} mm, quat {np.round(st.quat_xyzw, 3).tolist()} "
                          f"(put {np.round(sp.quat_xyzw, 3).tolist()}), joints { {j: round(v, 4) for j, v in st.joints.items()} }", flush=True)
                except Exception as e:           # a log line must never stop a run
                    print(f"DVKIT settle {n}: {type(e).__name__}: {e}", flush=True)
        return base_step(self, *a, **k)

    def reset(self, *a, **k):
        obs = base_reset(self, *a, **k)
        for fn in _RESET:
            fn(self._env)
        return obs

    cls._task_step, cls.reset = _task_step, reset
    cls._dvkit = True


_TARGETS = {"yam_arena.scene": _patch_scene, "yam_arena.inspect_embodiment": _patch_embodiment}


class _Loader(importlib.abc.Loader):
    def __init__(self, inner, patch):
        self.inner, self.patch = inner, patch

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        self.patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname not in _TARGETS:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _Loader(spec.loader, _TARGETS[fullname])
        return spec


def install() -> None:
    for name, patch in _TARGETS.items():
        if name in sys.modules:
            patch(sys.modules[name])
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())


install()
