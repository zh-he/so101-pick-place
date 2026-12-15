"""Pick-and-place planning for the 5-DOF SO-101.

The arm cannot keep the gripper vertical above ~6 cm (wrist_flex limit), so a
plan grasps as close to top-down as reach allows and tilts the gripper outward
("pitch") while it lifts and carries. Every candidate is only a proposal: the
simulator decides which one is used (see pipeline.plan_in_sim).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kin import GRASP_DEPTH, Kin, kin, tool_rotation
from .scene import CONTROL_HZ
from .spec import ObjectSpec, SceneSpec

PHASES = ("reach", "descend", "close", "lift", "carry", "lower", "open", "retreat", "home")
# Rest pose (rad): arm folded back over the base, touching nothing, most of the table visible.
HOME = np.array([0.0, -1.70, 1.40, 1.0, 0.0, 0.0])
PITCHES = np.deg2rad([0, 10, 20, 30, 40, 50, 60, 70])


@dataclass
class PlannerConfig:
    v_max: float = 1.0  # rad/s, peak joint speed
    pre_height: float = 0.05  # m above the grasp before descending
    finger_reach: float = 0.040  # how far below the object's top the grasp point may sit (m)
    table_clear: float = 0.006  # fingertip clearance above the table (m)
    side_clear: float = 0.012  # desired gap between each jaw and the object before closing (m)
    squeeze: float = 0.006  # commanded closing beyond the object width (m)
    grasp_height: float = 0.6  # preferred grasp point, as a fraction of the object's height
    release_extra: float = 0.012  # extra opening when letting go (m)
    carry_margin: float = 0.03  # clearance of the carried object over obstacles (m)
    drop: float = 0.005  # release height above the support surface (m)
    hold_close: float = 0.6  # s
    hold_open: float = 0.5  # s
    side_gap: float = 0.03  # free gap for "left of / right of ..." placements (m)
    roll_range: tuple | None = None  # (lo, hi) rad, sim convention: only grasps whose wrist roll lies in it (e.g. the range the real demonstrations use)
    top_down: bool = True  # offer vertical grasps (False: tilted ones only, as a person teleoperating usually grasps)
    tilt_pitches_deg: tuple = (20, 35, 50)  # pitches of the tilted grasps, in order of preference
    release_above_rim: bool = False  # "in" a bin: let go above the rim (drop = height above it) instead of lowering to its floor
    place_pitches_deg: tuple | None = None  # tool pitches to try at the place pose, in order (default: the most vertical feasible)
    place_clear: float = 0.03  # with release_above_rim: how far above the release point the carry arrives (m)
    grasp_ang_tol_deg: float = 4.0  # how far the solved grasp/place orientation may be from the asked one (a 5-DOF arm cannot reach every one)
    grasp_roll_deg: float = 0.0  # turn the jaw axis about the approach axis by this much (a person rarely holds the wrist exactly level)


@dataclass
class Grasp:
    pitch: float  # rad from vertical, tilting the fingertips away from the base
    width: float  # object extent along the closing direction (m)
    yaw: float | None = None  # world angle of the closing direction; None = tangential
    sign: int = 1
    label: str = ""


@dataclass
class Plan:
    q: np.ndarray  # (T, 6) joint targets, rad (sim convention)
    phase: np.ndarray  # (T,) index into PHASES
    grasp: Grasp
    info: dict = field(default_factory=dict)
    dt: float = 1.0 / CONTROL_HZ

    @property
    def duration(self) -> float:
        return len(self.q) * self.dt

    def save(self, path) -> None:
        np.savez(path, q=self.q, phase=self.phase, dt=self.dt, phases=np.array(PHASES), grasp=str(self.grasp))


class PlanError(RuntimeError):
    pass


# ----------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------

def _approach(az: float, pitch: float) -> np.ndarray:
    return np.array([np.sin(pitch) * np.cos(az), np.sin(pitch) * np.sin(az), -np.cos(pitch)])


def _extent_along(o: ObjectSpec, direction_xy) -> float:
    """Width of the object's footprint along a horizontal direction."""
    d = np.asarray(direction_xy, float)
    d = d / np.linalg.norm(d)
    if o.shape == "cylinder":
        return float(o.size[0])
    pts = o.footprint() - np.asarray(o.xy)
    proj = pts @ d
    return float(proj.max() - proj.min())


def target_point(scene: SceneSpec, cfg: PlannerConfig) -> tuple[np.ndarray, float]:
    """Where the picked object's centre should end up (xy) and the height of the surface under it."""
    task = scene.task
    z = scene.table_z
    if task.relation in ("in", "on"):
        t = scene.get(task.target)
        if task.relation == "in" and t.kind == "bin":
            if cfg.release_above_rim:
                return np.array(t.xy, float), z + t.height
            return np.array(t.xy, float), z + min(0.004, t.height / 2)
        return np.array(t.xy, float), z + t.height
    return np.array(task.target_xy, float), z


def grasp_candidates(obj: ObjectSpec, k: Kin, cfg: PlannerConfig) -> list[Grasp]:
    az = np.arctan2(obj.xy[1], obj.xy[0])
    out: list[Grasp] = []
    min_clear = 0.003
    if not cfg.top_down:
        pass
    elif obj.shape == "box":
        # Top-down, jaws across either pair of faces; narrower side first.
        dims = sorted([(obj.size[0], obj.yaw), (obj.size[1], obj.yaw + np.pi / 2)])
        for w, yaw in dims:
            if w + 2 * min_clear <= k.max_opening:
                for s in (0.0, np.pi):
                    out.append(Grasp(0.0, w, yaw + s, 1, f"top-down across {w * 1000:.0f} mm"))
    else:
        w = obj.size[0]
        if w + 2 * min_clear <= k.max_opening:
            for s in (-np.pi / 2, np.pi / 2, 0.0, np.pi):
                out.append(Grasp(0.0, w, az + s, 1, "top-down"))
    # Tilted grasps for objects too far (or too close) for a vertical wrist: jaws close tangentially.
    tang = np.array([-np.sin(az), np.cos(az)])
    w_t = _extent_along(obj, tang)
    if w_t + 2 * min_clear <= k.max_opening:
        for p in np.deg2rad(list(cfg.tilt_pitches_deg)):
            for sign in (-1, 1):
                out.append(Grasp(float(p), w_t, None, sign, f"tilted {np.rad2deg(p):.0f} deg"))
    return out


# ----------------------------------------------------------------------------
# Planning
# ----------------------------------------------------------------------------

class _Builder:
    def __init__(self, k: Kin, cfg: PlannerConfig):
        self.k, self.cfg = k, cfg
        self.segments: list[tuple[str, np.ndarray, float, float, float]] = []

    def add(self, name: str, knots, g0: float, g1: float, min_time: float = 0.35):
        self.segments.append((name, np.atleast_2d(np.asarray(knots, float)), g0, g1, min_time))

    def trajectory(self, q_start: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        qs, ph = [], []
        cur = np.asarray(q_start[:5], float)
        for name, knots, g0, g1, min_time in self.segments:
            path = np.vstack([cur, knots])
            steps = np.abs(np.diff(path, axis=0))
            # Quintic time scaling peaks at 1.875x the mean speed.
            T = max(min_time, 1.875 * float(steps.sum(axis=0).max()) / self.cfg.v_max)
            n = max(2, int(np.ceil(T * CONTROL_HZ)))
            s = np.arange(1, n + 1) / n
            s = 10 * s**3 - 15 * s**4 + 6 * s**5
            arc = np.r_[0, np.cumsum(steps.max(axis=1))]
            arc = arc / arc[-1] if arc[-1] > 1e-9 else np.linspace(0, 1, len(path))
            arm = np.stack([np.interp(s, arc, path[:, j]) for j in range(5)], axis=1)
            grip = g0 + (g1 - g0) * s
            qs.append(np.c_[arm, grip])
            ph.append(np.full(n, PHASES.index(name)))
            cur = path[-1]
        return np.vstack(qs), np.concatenate(ph)


def _solve_line(k: Kin, p0, p1, pitch0, pitch1, roll0, roll1, q_seed, n=6, pos_tol=0.004, ang_tol=np.deg2rad(6)):
    """IK along a straight tool path with pitch and wrist roll interpolated. Returns knots (n,5) or None."""
    knots, q = [], np.array(q_seed[:5], float)
    for s in np.linspace(0, 1, n + 1)[1:]:
        p = (1 - s) * np.asarray(p0) + s * np.asarray(p1)
        pitch = (1 - s) * pitch0 + s * pitch1
        q = _solve_locked(k, p, pitch, (1 - s) * roll0 + s * roll1, q, pos_tol, ang_tol)
        if q is None:
            return None
        knots.append(q)
    return np.array(knots)


def _solve_locked(k: Kin, p, pitch, roll, q_seed, pos_tol=0.004, ang_tol=np.deg2rad(6)):
    """IK for a tool position + pitch with the wrist-roll joint held at `roll`."""
    az = np.arctan2(p[1], p[0])
    seed = np.array(q_seed[:5], float)
    seed[4] = roll
    q, pe, ae = k.ik(p, _approach(az, pitch), None, seed, iters=80, lock_roll=True)
    if pe > pos_tol or ae > ang_tol or np.abs(q - seed).max() > 1.2:
        return None
    return q


def _min_pitch(k: Kin, p, roll, q_seed, start=0.0):
    """Smallest feasible pitch (>= start) for a tool position, with its solution."""
    for pitch in [start] + [x for x in PITCHES if x > start + 1e-6]:  # the start pitch itself first: it need not be on the grid
        q = _solve_locked(k, p, pitch, roll, q_seed)
        if q is None:  # the seed may be far away; retry from a generic one
            q = _solve_locked(k, p, pitch, roll, np.r_[k.seed(p)[:4], roll], pos_tol=0.004)
        if q is not None:
            return float(pitch), q
    return None, None


def plan_grasp(scene: SceneSpec, grasp: Grasp, cfg: PlannerConfig | None = None, home=HOME) -> Plan:
    """Build the full joint trajectory for one grasp candidate. Raises PlanError when unreachable."""
    cfg = cfg or PlannerConfig()
    k = kin()
    obj = scene.get(scene.task.pick)
    tz = scene.table_z
    xy = np.array(obj.xy, float)
    az = np.arctan2(xy[1], xy[0])
    w = grasp.width

    # --- gripper commands
    clear = float(np.clip((k.max_opening - w) / 2, 0.003, cfg.side_clear))
    g_open = k.grip_for_opening(w + 2 * clear)
    g_close = k.grip_for_opening(max(w - cfg.squeeze, 0.0))
    g_release = k.grip_for_opening(min(w + 2 * clear + cfg.release_extra, k.max_opening))  # let go for sure

    # --- grasp pose
    lip = 0.01 * np.sin(grasp.pitch)  # the pads' lower edge drops when the gripper tilts
    lowest = max(tz + cfg.table_clear + lip + GRASP_DEPTH * np.cos(grasp.pitch), tz + obj.height - cfg.finger_reach + GRASP_DEPTH)
    # Hold it above its centre of mass: a part pinched below it is an inverted pendulum and
    # swings round in the jaws as soon as the gripper tilts.
    gz = max(lowest, tz + cfg.grasp_height * obj.height)
    gz = min(gz, tz + obj.height - 0.004) if obj.height > 0.012 else gz
    G = np.array([xy[0], xy[1], gz])
    a = _approach(az, grasp.pitch)
    if grasp.yaw is not None:
        c = np.array([np.cos(grasp.yaw), np.sin(grasp.yaw), 0.0])
    else:
        c = grasp.sign * np.array([-np.sin(az), np.cos(az), 0.0])
    if cfg.grasp_roll_deg:
        g_ = np.deg2rad(cfg.grasp_roll_deg)
        c = c - np.dot(c, a) * a
        c = c / np.linalg.norm(c)
        c = c * np.cos(g_) + np.cross(a, c) * np.sin(g_)
    R = tool_rotation(a, c)
    x_o = k.tip_x - GRASP_DEPTH
    offset_open = np.array([x_o, 0.0, k.fixed_jaw_z + clear + w / 2])  # object axis in the tool frame
    offset_held = np.array([x_o, 0.0, k.fixed_jaw_z + w / 2])  # after the moving jaw pushed it home
    p_grasp = G - R @ offset_open
    q_g, ok, pe, ae = k.ik_best(p_grasp, a, c, ang_tol=np.deg2rad(cfg.grasp_ang_tol_deg))
    if not ok:
        raise PlanError(f"grasp pose unreachable (pos err {pe * 1000:.1f} mm, angle err {np.rad2deg(ae):.1f} deg)")
    roll_g = q_g[4]
    if cfg.roll_range is not None and not (cfg.roll_range[0] <= roll_g <= cfg.roll_range[1]):
        raise PlanError(f"wrist roll {np.rad2deg(roll_g):.0f} deg outside the allowed range")

    # --- pre-grasp, straight above
    p_pre = p_grasp + [0, 0, cfg.pre_height]
    pitch_pre, q_pre = _min_pitch(k, p_pre, roll_g, q_g, start=grasp.pitch)
    if q_pre is None:
        raise PlanError("pre-grasp pose unreachable")
    down = _solve_line(k, p_pre, p_grasp, pitch_pre, grasp.pitch, roll_g, roll_g, q_pre)
    if down is None:
        raise PlanError("descent path infeasible")
    down[-1] = q_g

    # --- where to put it
    t_xy, surface_z = target_point(scene, cfg)
    az_p = np.arctan2(t_xy[1], t_xy[0])
    P = np.array([t_xy[0], t_xy[1], surface_z + (gz - tz) + cfg.drop])
    # Tool-frame offset is known once the object sits against the fixed jaw.
    held_dz = gz - tz  # grasp point height above the object's bottom

    # Natural jaw direction at the place = the grasp direction carried round by the base rotation.
    dyaw = az_p - az
    c_nat = np.array([np.cos(dyaw) * c[0] - np.sin(dyaw) * c[1], np.sin(dyaw) * c[0] + np.cos(dyaw) * c[1], c[2] if cfg.grasp_roll_deg else 0.0])
    c_place = c_nat
    target = scene.get(scene.task.target) if scene.task.target else None
    if target is not None and obj.shape == "box" and target.shape == "box" and scene.task.relation in ("in", "on"):
        # Square the object up with the target: nearest of the four equivalent orientations.
        rel = np.arctan2(c[1], c[0]) - obj.yaw
        nat = np.arctan2(c_nat[1], c_nat[0])
        options = [target.yaw + rel + i * np.pi / 2 for i in range(4)]
        best = min(options, key=lambda v: abs((v - nat + np.pi) % (2 * np.pi) - np.pi))
        c_place = np.array([np.cos(best), np.sin(best), 0.0])

    def place_pose(pitch, P_):
        a_p = _approach(az_p, pitch)
        R_p = tool_rotation(a_p, c_place)
        return P_ - R_p @ offset_held, a_p

    q_p = None
    # Above a bin's rim the object need not be centred: a far bin may be reached a little short of its centre.
    for slack in ((0.0, 0.01, 0.02) if cfg.release_above_rim else (0.0,)):
        P_try = P - np.r_[t_xy / max(np.linalg.norm(t_xy), 1e-9) * slack, 0.0]
        for pitch_p in (np.deg2rad(list(cfg.place_pitches_deg)) if cfg.place_pitches_deg else PITCHES):
            p_place, a_p = place_pose(pitch_p, P_try)
            q_try, ok, pe, ae = k.ik_best(p_place, a_p, c_place, q0=np.r_[az_p, q_g[1:]], ang_tol=np.deg2rad(cfg.grasp_ang_tol_deg))
            if ok:
                q_p = q_try
                break
        if q_p is not None:
            P = P_try
            break
    if q_p is None:
        raise PlanError("place pose unreachable")
    roll_p = q_p[4]

    # --- carry height: the object's bottom clears every obstacle (and the target's rim)
    others = [o for o in scene.objects if o.name != obj.name]
    obstacle = max([o.height for o in others], default=0.0)
    lift = max(obstacle + cfg.carry_margin, 0.05)
    plan_knots = None
    if cfg.release_above_rim:  # the object must stay above the rim all the way; near the reach limit arrive lower over the bin
        tries = [(l_, c_) for c_ in (cfg.place_clear, 0.015, 0.0) for l_ in np.arange(lift, obstacle + 0.014, -0.01)]
    else:
        tries = [(l_, l_) for l_ in np.arange(lift, 0.019, -0.01)]
    for lift_try, clear_p in tries:
        top_g = p_grasp + [0, 0, lift_try]
        top_p = p_place + [0, 0, clear_p]
        pitch_tg, q_tg = _min_pitch(k, top_g, roll_g, q_g, start=grasp.pitch)
        pitch_tp, q_tp = _min_pitch(k, top_p, roll_p, q_p, start=pitch_p)
        if q_tg is None or q_tp is None:
            continue
        up = _solve_line(k, p_grasp, top_g, grasp.pitch, pitch_tg, roll_g, roll_g, q_g)
        if up is None:
            continue
        # Carry: interpolate in cylindrical coordinates so the tool never cuts across the base.
        r0, r1 = np.hypot(*top_g[:2]), np.hypot(*top_p[:2])
        a0, a1 = np.arctan2(top_g[1], top_g[0]), np.arctan2(top_p[1], top_p[0])
        carry, q, okc = [], up[-1], True
        n = max(4, int(np.ceil(abs(a1 - a0) / 0.15)))
        for s in np.linspace(0, 1, n + 1)[1:]:
            r, ang = (1 - s) * r0 + s * r1, (1 - s) * a0 + s * a1
            p = np.array([r * np.cos(ang), r * np.sin(ang), (1 - s) * top_g[2] + s * top_p[2]])
            q = _solve_locked(k, p, (1 - s) * pitch_tg + s * pitch_tp, (1 - s) * roll_g + s * roll_p, q)
            if q is None:
                okc = False
                break
            carry.append(q)
        if not okc:
            continue
        lower = _solve_line(k, top_p, p_place, pitch_tp, pitch_p, roll_p, roll_p, carry[-1])
        if lower is None:
            continue
        lower[-1] = q_p
        plan_knots = (up, np.array(carry), lower, lift_try, pitch_tg, pitch_tp)
        break
    if plan_knots is None:
        raise PlanError("no feasible lift/carry path")
    up, carry, lower, lift_used, pitch_tg, pitch_tp = plan_knots

    b = _Builder(k, cfg)
    b.add("reach", q_pre, home[5], g_open, 0.8)
    b.add("descend", down, g_open, g_open, 0.6)
    b.add("close", q_g, g_open, g_close, cfg.hold_close)
    b.add("lift", up, g_close, g_close, 0.6)
    b.add("carry", carry, g_close, g_close, 0.8)
    b.add("lower", lower, g_close, g_close, 0.6)
    b.add("open", q_p, g_close, g_release, cfg.hold_open)
    b.add("retreat", lower[::-1][1:].tolist() + [carry[-1].tolist()], g_release, g_release, 0.6)
    b.add("home", home[:5], g_release, home[5], 0.8)
    q, phase = b.trajectory(home)
    q = np.clip(q, k.lo, k.hi)
    info = {
        "grasp_point": G.tolist(),
        "place_point": P.tolist(),
        "target_xy": t_xy.tolist(),
        "surface_z": float(surface_z),
        "held_dz": float(held_dz),
        "g_open": g_open,
        "g_close": g_close,
        "side_clear": clear,
        "lift": float(lift_used),
        "pitch_deg": {
            "grasp": float(np.rad2deg(grasp.pitch)), "pre": float(np.rad2deg(pitch_pre)),
            "carry": [float(np.rad2deg(pitch_tg)), float(np.rad2deg(pitch_tp))], "place": float(np.rad2deg(pitch_p)),
        },
    }
    return Plan(q, phase, grasp, info)


def plan_candidates(scene: SceneSpec, cfg: PlannerConfig | None = None, home=HOME, limit: int = 8) -> tuple[list[Plan], list[str]]:
    """All kinematically feasible plans, best guess first, plus the reasons the others failed."""
    cfg = cfg or PlannerConfig()
    obj = scene.get(scene.task.pick)
    plans, failures = [], []
    for g in grasp_candidates(obj, kin(), cfg):
        try:
            plans.append(plan_grasp(scene, g, cfg, home))
        except PlanError as e:
            failures.append(f"{g.label}: {e}")
        if len(plans) >= limit:
            break
    return plans, failures
