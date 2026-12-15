"""MuJoCo world: run a joint trajectory, judge the result, render pictures."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

from .camera import Camera
from .planner import PHASES, Plan
from .scene import CONTROL_HZ, JOINTS, PRIORITY_SUPPORT, SUBSTEPS, build_mjcf
from .spec import SceneSpec


# Default prior ranges [lo, hi] for Physics.sample when no calibration is available. Contact frictions
# are absolute: printed PLA jaws on plastic, plastic on a wooden desk or a cloth mouse pad.
PHYSICS_PRIOR = {
    "mu_grip": [0.3, 1.0],  # gripper-object (and object-object)
    "mu_support": [0.25, 0.8],  # object-table / object-pad
    "mass_scale": [0.5, 2.0],
    "kp_scale": [0.7, 1.2],  # arm servo stiffness
    "grip_force_scale": [0.5, 1.2],  # gripper servo torque limit (how hard it squeezes)
}


@dataclass
class Physics:
    """Deviations from the nominal model. Used to test a plan against what we do not know."""

    friction_scale: float = 1.0  # legacy: scales the objects' own friction when mu_grip is None
    mass_scale: float = 1.0
    kp_scale: float = 1.0
    joint_offset: list[float] = field(default_factory=lambda: [0.0] * 6)  # rad, calibration error
    mu_grip: float | None = None  # gripper-object friction (objects' priority wins over the gripper's)
    mu_support: float | None = None  # object-support friction (the table's priority wins over objects')
    grip_force_scale: float = 1.0

    @staticmethod
    def sample(rng: np.random.Generator, joint_sigma_deg: float = 0.6, prior: dict | None = None) -> "Physics":
        """One draw from a box prior: PHYSICS_PRIOR, or a calibration's ranges (calib.py writes them)."""
        p = {**PHYSICS_PRIOR, **(prior or {})}
        u = lambda k: float(rng.uniform(*p[k]))
        return Physics(
            mass_scale=u("mass_scale"), kp_scale=u("kp_scale"), mu_grip=u("mu_grip"), mu_support=u("mu_support"),
            grip_force_scale=u("grip_force_scale"),
            joint_offset=np.deg2rad(rng.normal(0, joint_sigma_deg, 6) * [1, 1, 1, 1, 1, 0]).tolist(),
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Result:
    success: bool
    reason: str
    place_error: float  # m, picked object's centre to the intended point
    lifted: bool
    disturbed: float  # m, largest displacement of any other object
    table_force: float  # N, peak contact force between robot and table
    final_xy: list[float]

    def to_dict(self) -> dict:
        return asdict(self)


class World:
    def __init__(
        self,
        spec: SceneSpec,
        camera: Camera | None = None,
        physics: Physics | None = None,
        **mjcf_kwargs,
    ):
        self.spec = spec
        self.physics = physics or Physics()
        self.xml = build_mjcf(spec, camera=camera, **mjcf_kwargs)
        self.model = m = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(m)
        self.qadr = np.array([m.joint(n).qposadr[0] for n in JOINTS])
        self.act = np.array([m.actuator(n).id for n in JOINTS])
        self.ctrl_lo, self.ctrl_hi = m.actuator_ctrlrange[self.act].T
        self.table = m.geom("table").id
        self.obj_body = {o.name: m.body(o.name).id for o in spec.objects}
        robot_root = m.body("base").id
        self.robot_bodies = {b for b in range(m.nbody) if m.body_rootid[b] == robot_root and b != 0}
        # Fixed bodies share the world's root id; keep only the arm's subtree.
        self.robot_bodies = {b for b in self.robot_bodies if self._is_descendant(b, robot_root)}
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self._nominal = {k: getattr(m, k).copy() for k in
                         ("geom_friction", "body_mass", "body_inertia", "actuator_gainprm", "actuator_biasprm", "actuator_forcerange")}
        self._obj_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in set(self.obj_body.values()) and m.geom_contype[g]]
        self._support_geoms = [g for g in range(m.ngeom) if m.geom_priority[g] == PRIORITY_SUPPORT]
        self.set_physics(self.physics)
        self._start_xy: dict[str, np.ndarray] = {}

    def set_physics(self, p: Physics) -> None:
        """Apply a Physics to the compiled model (from the nominal values: cheap, no recompilation)."""
        m = self.model
        for k, v in self._nominal.items():
            getattr(m, k)[:] = v
        self.physics = p
        self.offset = np.asarray(p.joint_offset, float)
        if p.mu_grip is not None:
            m.geom_friction[self._obj_geoms, 0] = p.mu_grip
        elif p.friction_scale != 1.0:
            m.geom_friction[self._obj_geoms, 0] *= p.friction_scale
        if p.mu_support is not None:  # the table and everything on it that objects rest on
            m.geom_friction[self._support_geoms, 0] = p.mu_support
        if p.mass_scale != 1.0:
            for b in self.obj_body.values():
                m.body_mass[b] *= p.mass_scale
                m.body_inertia[b] *= p.mass_scale
        if p.kp_scale != 1.0:
            arm = self.act[:5]
            m.actuator_gainprm[arm, 0] *= p.kp_scale
            m.actuator_biasprm[arm, 1] *= p.kp_scale
        if p.grip_force_scale != 1.0:
            m.actuator_forcerange[self.act[5]] *= p.grip_force_scale

    def _is_descendant(self, b: int, root: int) -> bool:
        while b != 0:
            if b == root:
                return True
            b = self.model.body_parentid[b]
        return False

    # ------------------------------------------------------------------ state
    def reset(self, q) -> None:
        mujoco.mj_resetData(self.model, self.data)
        q = np.asarray(q, float)
        self.data.qpos[self.qadr] = q + self.offset
        self.data.ctrl[self.act] = np.clip(q + self.offset, self.ctrl_lo, self.ctrl_hi)
        mujoco.mj_forward(self.model, self.data)
        for _ in range(int(0.4 * CONTROL_HZ)):
            mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)
        self._start_xy = {n: self.data.xpos[b][:2].copy() for n, b in self.obj_body.items()}

    def step(self, q_cmd) -> None:
        self.data.ctrl[self.act] = np.clip(np.asarray(q_cmd, float) + self.offset, self.ctrl_lo, self.ctrl_hi)
        mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)
        if not np.isfinite(self.data.qpos).all():
            raise RuntimeError("simulation diverged")

    def joints(self) -> np.ndarray:
        """Joint angles as the robot's own encoders would report them."""
        return self.data.qpos[self.qadr] - self.offset

    def set_joints(self, q) -> None:
        self.data.qpos[self.qadr] = np.asarray(q, float) + self.offset
        mujoco.mj_forward(self.model, self.data)

    def object_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        b = self.obj_body[name]
        return self.data.xpos[b].copy(), self.data.xmat[b].reshape(3, 3).copy()

    def object_speed(self, name: str) -> float:
        b = self.obj_body[name]
        if self.model.body_dofnum[b] == 0:
            return 0.0
        adr = self.model.body_dofadr[b]
        return float(np.linalg.norm(self.data.qvel[adr : adr + 3]))

    def touching_robot(self, name: str) -> bool:
        b = self.obj_body[name]
        for c in self.data.contact[: self.data.ncon]:
            b1, b2 = self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]
            if (b1 == b and b2 in self.robot_bodies) or (b2 == b and b1 in self.robot_bodies):
                return True
        return False

    def robot_table_force(self) -> float:
        f, wrench = 0.0, np.zeros(6)
        for i, c in enumerate(self.data.contact[: self.data.ncon]):
            other = c.geom2 if c.geom1 == self.table else c.geom1 if c.geom2 == self.table else None
            if other is not None and self.model.geom_bodyid[other] in self.robot_bodies:
                mujoco.mj_contactForce(self.model, self.data, i, wrench)
                f = max(f, float(wrench[0]))
        return f

    # ------------------------------------------------------------------ pictures
    def render(self, camera: str = "overview", width: int = 640, height: int = 480, segmentation: bool = False, shadows: bool = True) -> np.ndarray:
        key = (width, height)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height, width)
        r = self._renderers[key]
        if segmentation:
            r.enable_segmentation_rendering()
        r.update_scene(self.data, camera=camera)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = int(shadows)
        out = r.render().copy()
        if segmentation:
            r.disable_segmentation_rendering()
        return out

    def foreground_mask(self, camera: str, width: int, height: int) -> np.ndarray:
        """Boolean image: pixels showing the robot or any object (everything that is not table)."""
        seg = self.render(camera, width, height, segmentation=True)
        if not hasattr(self, "_fg_geoms"):
            bodies = self.robot_bodies | set(self.obj_body.values())
            self._fg_geoms = np.array([self.model.geom_bodyid[g] in bodies for g in range(self.model.ngeom)])
        is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        return is_geom & self._fg_geoms[np.clip(seg[..., 0], 0, self.model.ngeom - 1)]

    def robot_mask(self, camera: str, width: int, height: int) -> np.ndarray:
        """Boolean image: pixels showing the robot."""
        seg = self.render(camera, width, height, segmentation=True)
        geom = seg[..., 0]
        is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        robot_geoms = np.array([self.model.geom_bodyid[g] in self.robot_bodies for g in range(self.model.ngeom)])
        return is_geom & robot_geoms[np.clip(geom, 0, self.model.ngeom - 1)]

    def close(self) -> None:
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()

    # ------------------------------------------------------------------ judging
    def evaluate(self, target_xy_intended=None) -> Result:
        """Was the task achieved in the current state? Uses the true object poses."""
        task, spec = self.spec.task, self.spec
        obj = spec.get(task.pick)
        pos, _ = self.object_pose(obj.name)
        ok, reason = True, "ok"
        if task.relation in ("in", "on"):
            tgt = spec.get(task.target)
            t_pos, t_R = self.object_pose(tgt.name)
            local = t_R.T @ (pos - t_pos)
            if tgt.shape == "cylinder":
                inside = np.hypot(local[0], local[1]) <= tgt.size[0] / 2
            else:
                inside = abs(local[0]) <= tgt.size[0] / 2 and abs(local[1]) <= tgt.size[1] / 2
            goal_xy = t_pos[:2]
            if not inside:
                ok, reason = False, "missed the target"
            elif task.relation == "on" and tgt.kind != "bin" and local[2] < tgt.height - 0.004:
                ok, reason = False, "not resting on the target"
            elif task.relation == "in" and tgt.kind == "bin" and local[2] > tgt.height + obj.height:
                ok, reason = False, "perched on the rim"
        else:
            goal_xy = np.asarray(task.target_xy, float)
            if np.linalg.norm(pos[:2] - goal_xy) > 0.03:
                ok, reason = False, "missed the target"
        if target_xy_intended is not None:
            goal_xy = np.asarray(target_xy_intended, float)
        if ok and self.touching_robot(obj.name):
            ok, reason = False, "still held"
        if ok and self.object_speed(obj.name) > 0.05:
            ok, reason = False, "still moving"
        disturbed = 0.0
        for n, b in self.obj_body.items():
            if n not in (obj.name, task.target):
                disturbed = max(disturbed, float(np.linalg.norm(self.data.xpos[b][:2] - self._start_xy[n])))
        return Result(ok, reason, float(np.linalg.norm(pos[:2] - goal_xy)), False, disturbed, 0.0, pos[:2].tolist())


def rollout(world: World, plan: Plan, frames: list | None = None, camera: str = "overview", every: int = 2, log: dict | None = None) -> Result:
    """Execute a plan open-loop in `world`, then judge. Optionally collect video frames / joint log."""
    world.reset(plan.q[0])
    pick = world.spec.task.pick
    z0 = world.object_pose(pick)[0][2]
    lifted, table_force = False, 0.0
    measured = []
    lift_phase, carry_phase = PHASES.index("lift"), PHASES.index("carry")
    for i, q in enumerate(plan.q):
        world.step(q)
        measured.append(world.joints())
        if plan.phase[i] in (lift_phase, carry_phase) and world.object_pose(pick)[0][2] > z0 + 0.015:
            lifted = True
        if i % 3 == 0:
            table_force = max(table_force, world.robot_table_force())
        if frames is not None and i % every == 0:
            frames.append(world.render(camera))
    for i in range(int(0.6 * CONTROL_HZ)):  # let things settle
        world.step(plan.q[-1])
        if frames is not None and i % every == 0:
            frames.append(world.render(camera))
    res = world.evaluate(plan.info.get("target_xy"))
    res.lifted, res.table_force = lifted, table_force
    if not res.success and not lifted:
        res.reason = "never lifted the object"
    if log is not None:
        log["measured"] = np.array(measured)
    return res


def write_video(path, frames, fps: int = 15) -> None:
    import imageio.v2 as imageio

    with imageio.get_writer(str(path), fps=fps, codec="libx264", quality=7, macro_block_size=1) as wr:
        for f in frames:
            wr.append_data(f)
