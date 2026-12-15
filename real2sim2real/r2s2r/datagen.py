"""Synthetic demonstrations from the twin, for fine-tuning a visuomotor policy.

Each episode re-arranges the reconstructed scene (object poses, sizes, physics,
camera, light), lets the planner act as an expert that knows the true layout,
keeps the run only if the simulated task succeeded, and records what a real
SO-101 setup would record: camera images, joint state and joint targets, in
LeRobot units, at 30 Hz.

Appearance alternates between two extremes. In "photo" episodes the fixed
camera's images are composited onto the real photo: robot and objects come from
the renderer, everything else is the photographed table with the original
objects painted out, which keeps the real camera's background and colours. In
"texture" episodes the table and surroundings get a new random texture and
colour every time, with coloured light and extra distractor objects, so the
policy cannot rely on any of them.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import mujoco
import numpy as np

from .camera import Camera
from .perception import silhouette
from .planner import PHASES, PlannerConfig, plan_candidates
from .robot import Units
from .scene import CONTROL_HZ, JOINTS
from .sim import Physics, World
from .spec import COLOR_RGBA, ObjectSpec, SceneSpec

FRONT, WRIST = "observation.images.front", "observation.images.wrist"
CONFUSABLE = [{"red", "orange", "pink", "brown"}, {"blue", "cyan", "purple"}, {"yellow", "orange"}, {"green", "cyan"}, {"white", "gray"}, {"black", "gray"}]


@dataclass
class GenConfig:
    width: int = 640  # width of the fixed-camera images; height follows the photo's aspect
    # --- layout: how far things are moved from where the photo shows them (m, half-range)
    pick_range: float = 0.06
    target_range: float = 0.03
    other_range: float = 0.02
    random_yaw: bool = True  # spin the picked object freely
    size_rel: float = 0.05  # covers the reconstruction's size error
    # --- camera: covers calibration error and a camera that got nudged
    cam_pos_sigma: float = 0.008  # m
    cam_rot_sigma_deg: float = 1.2
    focal_rel: float = 0.02
    # --- appearance. Three kinds of episode:
    #   photo   : robot and objects composited onto the real photo (closest to what the real camera sees)
    #   texture : table and surroundings get a random texture and colour, new every episode
    #   plain   : flat table in roughly the photographed colour
    p_real_background: float = 0.5  # share of "photo" episodes
    p_texture: float = 0.85  # of the remaining episodes, share with a random texture
    brightness: float = 0.12  # +- relative brightness of the whole image
    tint: float = 0.08  # +- per colour channel on the whole image (white balance)
    color_jitter: float = 0.08  # +- on object colours; kept small, the instruction names colours
    light_range: float = 0.35  # light position varies by this much (m) around the default
    light_color: float = 0.25  # +- per channel on the light's colour
    max_distractors: int = 2  # extra objects dropped on the table, in colours the task does not use
    noise_sigma: float = 3.0  # camera noise (grey levels of 255), drawn per frame
    blur_sigma: float = 0.8  # largest defocus blur (px at width 640), drawn per episode
    wrist_pos_sigma: float = 0.004  # the wrist camera is never mounted twice the same (m)
    wrist_rot_sigma_deg: float = 3.0
    wrist: bool = True  # also record the wrist camera (rendered only: no real background)
    wrist_width: int = 640  # the MJCF wrist camera is 16:9, so the height is 9/16 of this
    # --- a station whose real recordings the data is mixed with (all optional; defaults keep the generic pipeline)
    front_key: str = "observation.images.front"  # dataset key of the fixed camera (the station's is observation.images.top)
    wrist_height: int | None = None  # set with a calibrated wrist camera (4:3 -> 480); None = 16:9 of wrist_width
    wrist_camera: dict | None = None  # passed to scene.build_mjcf: calibrated mount / intrinsics of the wrist camera
    decor: list | None = None  # passed to scene.build_mjcf: flat things on the table (the mouse pad)
    hide_camera_mount: bool = False  # the arm carries a bare camera board, not the MJCF's printed mount
    sheet: dict | None = None  # passed to scene.build_mjcf: a photo of the empty desk laid on the table as a texture
    #                            ({"png", "center", "size", "yaw_deg"}); both cameras then see the real desk
    p_sheet: float = 1.0  # share of episodes that use it (the others fall back to photo / texture / plain)
    record_until: str | None = None  # planner phase after which frames are no longer recorded (the plan still runs to its end), e.g. "open"
    robot_pose: dict | None = None  # {"pos": [x, y, z], "yaw_deg": a}: where the robot base sits in the scene frame (see scene.build_mjcf)
    sky_rgb: tuple | None = None  # with a sheet: colour of everything beyond the table (the wrist camera sees it when the arm is raised)
    # --- expert
    v_max: float = 1.2  # rad/s
    max_candidates: int = 3  # grasp candidates tried per layout
    joint_sigma_deg: float = 0.6  # joint zero error of the simulated arm
    # --- physics: {param: [lo, hi]} box to draw each episode's physics from. None = sim.PHYSICS_PRIOR.
    #     `gen` fills it from RUN/physics.json (`calib-physics`): narrowed where the recordings pin a
    #     parameter down, the full prior where they do not.
    physics_prior: dict | None = None


# ----------------------------------------------------------------------------
# Background from the photo
# ----------------------------------------------------------------------------

def wrist_size(cfg: GenConfig) -> tuple[int, int]:
    if cfg.wrist_height is not None:
        return cfg.wrist_width, cfg.wrist_height
    h = int(round(cfg.wrist_width * 9 / 16))
    return cfg.wrist_width, h - h % 2


def object_mask(scene: SceneSpec, cam: Camera, grow_px: int = 0) -> np.ndarray:
    mask = np.zeros((cam.height, cam.width), np.uint8)
    for o in scene.objects:
        poly = silhouette(cam, o.shape, o.xy, o.yaw, o.size, scene.table_z)
        cv2.fillConvexPoly(mask, np.round(poly).astype(np.int32), 1)
    if grow_px > 0:
        mask = cv2.dilate(mask, np.ones((2 * grow_px + 1, 2 * grow_px + 1), np.uint8))
    return mask.astype(bool)


def make_background(photo_rgb: np.ndarray, scene: SceneSpec, cam: Camera) -> np.ndarray:
    """The photo with the robot and every reconstructed object painted out."""
    h, w = photo_rgb.shape[:2]
    world = World(SceneSpec(table_z=scene.table_z), camera=cam)
    world.set_joints(scene.robot_q)
    robot = world.robot_mask("photo", w, h)
    world.close()
    grow = max(3, int(0.012 * w))
    hole = object_mask(scene, cam, grow) | cv2.dilate(robot.astype(np.uint8), np.ones((2 * grow + 1,) * 2, np.uint8)).astype(bool)
    # The shadows those things cast must go too, or every composite would carry a ghost shadow.
    # A shadow is a patch next to them that is darker than its surroundings (which a grey-scale
    # closing recovers) but not black: black things (markers, dark objects, the room beyond the table) stay.
    value = cv2.cvtColor(photo_rgb, cv2.COLOR_RGB2HSV)[..., 2]
    k = int(0.16 * w) | 1
    filled_in = cv2.morphologyEx(value, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    near = cv2.dilate(hole.astype(np.uint8), np.ones((int(0.12 * w) | 1,) * 2, np.uint8)).astype(bool)
    ratio = (value.astype(np.float32) + 1) / (filled_in.astype(np.float32) + 1)
    shadow = (ratio < 0.9) & (ratio > 0.42) & (filled_in > 60) & near
    shadow = cv2.dilate(cv2.morphologyEx(shadow.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), np.ones((grow | 1,) * 2, np.uint8))
    hole |= shadow.astype(bool)
    # Inpaint at reduced size: faster, and large holes fill more smoothly.
    s = min(1.0, 480 / w)
    small = cv2.resize(photo_rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    small_hole = cv2.resize(hole.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    filled = cv2.inpaint(small, small_hole * 255, 5, cv2.INPAINT_TELEA)
    filled = cv2.resize(filled, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), grow / 2)[..., None]
    return np.clip(alpha * filled + (1 - alpha) * photo_rgb, 0, 255).astype(np.uint8)


def plane_homography(src: Camera, dst: Camera, table_z: float) -> np.ndarray:
    """Maps pixels of `src` to pixels of `dst` for points on the table."""
    pts = np.array([[0.1, -0.25, table_z], [0.45, -0.25, table_z], [0.45, 0.25, table_z], [0.1, 0.25, table_z]])
    return cv2.getPerspectiveTransform(src.project(pts).astype(np.float32), dst.project(pts).astype(np.float32))


def composite(rgb: np.ndarray, flat: np.ndarray, fg: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Rendered robot and objects over the real background, with the renderer's shadows carried over.

    rgb: full render. flat: the same view rendered without shadows. fg: robot/object pixels.
    """
    lum = rgb.astype(np.float32).sum(axis=2) + 3.0
    lum_flat = flat.astype(np.float32).sum(axis=2) + 3.0
    shade = np.clip(lum / lum_flat, 0.35, 1.0)
    shade[fg] = 1.0
    shade = cv2.GaussianBlur(shade, (0, 0), 1.2)
    alpha = cv2.GaussianBlur(fg.astype(np.float32), (3, 3), 0)[..., None]  # soften the cut-out edge
    out = alpha * rgb + (1 - alpha) * background * shade[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------
# Randomisation
# ----------------------------------------------------------------------------

def sample_layout(scene: SceneSpec, rng: np.random.Generator, cfg: GenConfig, workspace: dict) -> SceneSpec:
    """A new arrangement of the same objects. Objects stay inside the workspace and apart from each other."""
    s = copy.deepcopy(scene)
    task = s.task
    (x0, x1), (y0, y1) = workspace["x"], workspace["y"]
    radius = lambda o: 0.5 * float(np.hypot(o.size[0], o.size[1]) if o.shape == "box" else o.size[0])
    placed: list = []
    order = sorted(s.objects, key=lambda o: 0 if o.name == task.target else 1 if o.name == task.pick else 2)
    for o in order:
        rng_xy = cfg.pick_range if o.name == task.pick else cfg.target_range if o.name == task.target else cfg.other_range
        home_xy, home_yaw = np.array(o.xy, float), o.yaw
        k = 1 + rng.uniform(-cfg.size_rel, cfg.size_rel, 3)
        if o.shape == "cylinder":
            k[1] = k[0]
        o.size = [float(a * b) for a, b in zip(o.size, k)]
        for attempt in range(60):
            xy = home_xy + rng.uniform(-rng_xy, rng_xy, 2) * (1.0 if attempt < 40 else 1.5)
            r = radius(o)
            inside = x0 + r <= xy[0] <= x1 - r and y0 + r <= xy[1] <= y1 - r
            clear = all(np.linalg.norm(xy - p) > r + pr + 0.012 for p, pr in placed)
            if inside and clear:
                break
        else:
            xy = home_xy
        o.xy = [float(xy[0]), float(xy[1])]
        if o.name == task.pick and cfg.random_yaw:
            o.yaw = float(rng.uniform(-np.pi, np.pi))
        else:
            o.yaw = float(home_yaw + np.deg2rad(rng.uniform(-12, 12)))
        if o.name == task.target and task.relation == "at":
            # The goal point was defined relative to the target: move it along.
            goal_xy = np.array(task.target_xy, float) + (xy - home_xy)
            task.target_xy = [float(goal_xy[0]), float(goal_xy[1])]
            placed.append((goal_xy, 0.03))  # keep the destination free
        placed.append((xy, radius(o)))
        c = np.array(o.rgba_or_default(), float)
        c[:3] = np.clip(c[:3] * (1 + rng.uniform(-cfg.color_jitter, cfg.color_jitter, 3)), 0, 1)
        o.rgba = c.tolist()
    if cfg.max_distractors > 0:
        add_distractors(s, placed, rng, cfg, workspace)
    return s


def add_distractors(layout: SceneSpec, placed: list, rng: np.random.Generator, cfg: GenConfig, workspace: dict) -> None:
    """Drop a few unrelated objects on free table space. Their colours avoid every colour already present,
    so the instruction ("the red block") still points at one object only."""
    (x0, x1), (y0, y1) = workspace["x"], workspace["y"]
    used = {o.color for o in layout.objects}
    for group in CONFUSABLE:  # "cyan" next to "the blue box" would make the instruction ambiguous
        if used & group:
            used |= group
    free = [c for c in COLOR_RGBA if c not in used]
    for i in range(int(rng.integers(0, cfg.max_distractors + 1))):
        if not free:
            break
        color = free.pop(int(rng.integers(len(free))))
        shape = "box" if rng.random() < 0.6 else "cylinder"
        a, b, h = rng.uniform(0.02, 0.05), rng.uniform(0.02, 0.05), rng.uniform(0.015, 0.06)
        size = [float(a), float(b if shape == "box" else a), float(h)]
        r = 0.5 * float(np.hypot(size[0], size[1]))
        for _ in range(40):
            xy = np.array([rng.uniform(x0 + r, x1 - r), rng.uniform(y0 + r, y1 - r)])
            if all(np.linalg.norm(xy - p) > r + pr + 0.035 for p, pr in placed):
                rgba = np.array(COLOR_RGBA[color], float)
                rgba[:3] = np.clip(rgba[:3] * (1 + rng.uniform(-0.15, 0.15, 3)), 0, 1)
                layout.objects.append(ObjectSpec(f"distractor_{i}", shape, [float(xy[0]), float(xy[1])], size,
                                                 yaw=float(rng.uniform(-np.pi, np.pi)), color=color, rgba=rgba.tolist()))
                placed.append((xy, r))
                break


def random_color(rng: np.random.Generator) -> np.ndarray:
    """Any hue; from grey to fairly saturated; from dark to bright. RGB in 0..1."""
    hsv = np.uint8([[[rng.integers(0, 180), rng.integers(0, 200), rng.integers(50, 256)]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0].astype(np.float32) / 255


def random_texture(rng: np.random.Generator, size: int = 256) -> np.ndarray:
    """A procedural table-top: clouds, wood-like stripes, tiles, speckle or fine grain, in random colours."""
    c1, c2 = random_color(rng), random_color(rng)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size

    def clouds(octaves=4):
        acc = np.zeros((size, size), np.float32)
        for o in range(octaves):
            n = 2 ** (o + 2)
            grid = rng.random((n, n)).astype(np.float32)
            acc += cv2.resize(np.pad(grid, 1, mode="wrap"), (size + 2 * size // n, size + 2 * size // n), interpolation=cv2.INTER_CUBIC)[
                size // n : size // n + size, size // n : size // n + size] / 2**o
        return (acc - acc.min()) / (np.ptp(acc) + 1e-6)

    kind = rng.choice(["clouds", "wood", "tiles", "speckle", "grain"])
    if kind == "clouds":
        m = clouds()
    elif kind == "wood":
        a = rng.uniform(0, np.pi)
        m = 0.5 + 0.5 * np.sin(2 * np.pi * int(rng.integers(3, 12)) * (xx * np.cos(a) + yy * np.sin(a)) + 6 * clouds(3))
    elif kind == "tiles":
        n = int(rng.integers(2, 7))
        m = ((np.floor(xx * n) + np.floor(yy * n)) % 2) * rng.uniform(0.3, 1.0)
        grout = (np.minimum((xx * n) % 1, (yy * n) % 1) < 0.03)
        m = np.where(grout, 0.5, m)
    elif kind == "speckle":
        m = cv2.GaussianBlur((rng.random((size, size)) > 0.985).astype(np.float32), (0, 0), rng.uniform(0.8, 2.5))
        m = m / (m.max() + 1e-6)
    else:
        m = 0.5 + 0.12 * rng.standard_normal((size, size)).astype(np.float32)
    m = np.clip(m, 0, 1)[..., None]
    tex = c1 * (1 - m) + c2 * m + 0.02 * rng.standard_normal((size, size, 1)).astype(np.float32)
    return (np.clip(tex, 0, 1) * 255).astype(np.uint8)


def jitter_camera(cam: Camera, rng: np.random.Generator, cfg: GenConfig) -> Camera:
    rvec = np.deg2rad(rng.normal(0, cfg.cam_rot_sigma_deg, 3))
    dR = cv2.Rodrigues(rvec)[0]
    centre = cam.center + rng.normal(0, cfg.cam_pos_sigma, 3)
    R = dR @ cam.R
    K = cam.K.copy()
    K[0, 0] = K[1, 1] = K[0, 0] * (1 + rng.uniform(-cfg.focal_rel, cfg.focal_rel))
    return Camera(K, R, -R @ centre, cam.width, cam.height)


# ----------------------------------------------------------------------------
# One episode
# ----------------------------------------------------------------------------

class Observer:
    """Produces the observation dict a real setup would give, from a simulated world."""

    def __init__(self, world: World, cam: Camera, units: Units, cfg: GenConfig, background: np.ndarray | None,
                 gain=1.0, blur: float = 0.0, rng: np.random.Generator | None = None):
        self.world, self.cam, self.units, self.cfg = world, cam, units, cfg
        self.background, self.gain, self.blur, self.rng = background, np.asarray(gain, np.float32), blur, rng

    def _camera_effects(self, rgb: np.ndarray, width: int) -> np.ndarray:
        """Brightness / white balance, defocus and sensor noise: the same for every camera of the episode."""
        img = rgb.astype(np.float32) * self.gain
        if self.blur > 0.05:
            img = cv2.GaussianBlur(img, (0, 0), self.blur * width / 640)
        if self.rng is not None and self.cfg.noise_sigma > 0:
            img += self.rng.normal(0, self.cfg.noise_sigma, img.shape).astype(np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)

    def front(self) -> np.ndarray:
        w, h = self.cam.width, self.cam.height
        rgb = self.world.render("photo", w, h)
        if self.background is not None:
            flat = self.world.render("photo", w, h, shadows=False)
            rgb = composite(rgb, flat, self.world.foreground_mask("photo", w, h), self.background)
        return self._camera_effects(rgb, w)

    def observe(self) -> dict:
        obs = {"observation.state": self.units.to_lerobot(self.world.joints()).astype(np.float32), self.cfg.front_key: self.front()}
        if self.cfg.wrist:
            w, h = wrist_size(self.cfg)
            obs[WRIST] = self._camera_effects(self.world.render("wrist_cam", w, h), w)
        return obs


def build_episode_world(scene: SceneSpec, cam: Camera, background: np.ndarray | None, rng: np.random.Generator,
                        cfg: GenConfig, workspace: dict, units: Units) -> tuple[SceneSpec, World, Observer]:
    """Sample one randomised world (layout, physics, camera, light, colours, textures) with its observer."""
    layout = sample_layout(scene, rng, cfg, workspace)
    cam_j = jitter_camera(cam, rng, cfg)
    use_sheet = cfg.sheet is not None and rng.random() < cfg.p_sheet
    use_photo = not use_sheet and background is not None and rng.random() < cfg.p_real_background
    use_texture = not use_sheet and not use_photo and rng.random() < cfg.p_texture
    light = np.array([0.2, 0.0, 1.5]) + rng.uniform(-cfg.light_range, cfg.light_range, 3) * [1, 1, 0.5]
    kwargs = dict(
        light_pos=light, light_diffuse=float(rng.uniform(0.4, 0.8)), ambient=float(rng.uniform(0.35, 0.55)),
        light_rgb=np.clip(1 + rng.uniform(-cfg.light_color, cfg.light_color, 3), 0.5, 1.3),
    )
    if cfg.wrist_camera is not None:
        kwargs["wrist_camera"] = cfg.wrist_camera
    if cfg.robot_pose:
        kwargs["robot_pose"] = cfg.robot_pose
    if cfg.decor is not None:
        kwargs["decor"] = cfg.decor
    if use_sheet:
        kwargs["sheet"] = cfg.sheet
        if cfg.sky_rgb is not None:
            kwargs["sky_rgb"] = tuple(np.clip(np.asarray(cfg.sky_rgb, float) * (1 + rng.uniform(-0.2, 0.2)), 0, 1))
    with tempfile.TemporaryDirectory(prefix="r2s2r_tex_") as tmp:  # the texture is read when the model compiles
        if use_texture:
            png = Path(tmp) / "table.png"
            cv2.imwrite(str(png), random_texture(rng)[..., ::-1])
            kwargs.update(table_texture=str(png), texture_repeat=float(rng.uniform(1.5, 6.0)), sky_rgb=random_color(rng))
        elif not use_photo:
            base = np.array(scene.table_rgb if scene.table_rgb is not None else [0.62, 0.55, 0.45])
            tint = 1 + rng.uniform(-cfg.color_jitter, cfg.color_jitter, 3) * 0.5  # a slight tint ...
            kwargs["table_rgba"] = [*np.clip(base * tint * (1 + rng.uniform(-0.15, 0.15)), 0, 1), 1]  # ... lighter or darker overall
        world = World(layout, camera=cam_j, physics=Physics.sample(rng, cfg.joint_sigma_deg, prior=cfg.physics_prior), **kwargs)
    if cfg.hide_camera_mount:
        mount = world.model.body("camera_mount").id
        for g in range(world.model.ngeom):
            if world.model.geom_bodyid[g] == mount:
                world.model.geom_group[g] = 4
                world.model.geom_rgba[g, 3] = 0.0
                world.model.geom_contype[g] = world.model.geom_conaffinity[g] = 0
    if cfg.wrist:  # the wrist camera's mount differs from arm to arm
        cid = world.model.camera("wrist_cam").id
        world.model.cam_pos[cid] += rng.normal(0, cfg.wrist_pos_sigma, 3)
        dq, out = np.zeros(4), np.zeros(4)
        rvec = np.deg2rad(rng.normal(0, cfg.wrist_rot_sigma_deg, 3))
        mujoco.mju_axisAngle2Quat(dq, rvec / (np.linalg.norm(rvec) + 1e-12), float(np.linalg.norm(rvec)))
        mujoco.mju_mulQuat(out, world.model.cam_quat[cid], dq)
        world.model.cam_quat[cid] = out
    bg = None
    if use_photo:
        H = plane_homography(cam, cam_j, scene.table_z)
        bg = cv2.warpPerspective(background, H, (cam.width, cam.height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gain = (1 + rng.uniform(-cfg.brightness, cfg.brightness)) * (1 + rng.uniform(-cfg.tint, cfg.tint, 3))
    observer = Observer(world, cam_j, units, cfg, bg, gain, float(rng.uniform(0, cfg.blur_sigma)), np.random.default_rng(int(rng.integers(2**31))))
    observer.kind = "sheet" if use_sheet else "photo" if use_photo else "texture" if use_texture else "plain"
    return layout, world, observer


def in_robot_frame(scene: SceneSpec, pose: dict | None) -> SceneSpec:
    """The scene as the planner must see it when the robot base sits at `pose` in the scene frame (level, yawed)."""
    if not pose:
        return scene
    yaw = np.deg2rad(float(pose.get("yaw_deg", 0.0)))
    c, s_, p = np.cos(yaw), np.sin(yaw), pose.get("pos", [0, 0, 0])
    out = copy.deepcopy(scene)
    for o in out.objects:
        dx, dy = o.xy[0] - p[0], o.xy[1] - p[1]
        o.xy = [float(c * dx + s_ * dy), float(-s_ * dx + c * dy)]
        o.yaw = float(o.yaw - yaw)
    out.table_z = float(scene.table_z - p[2])
    if out.task is not None and getattr(out.task, "target_xy", None):
        dx, dy = out.task.target_xy[0] - p[0], out.task.target_xy[1] - p[1]
        out.task.target_xy = [float(c * dx + s_ * dy), float(-s_ * dx + c * dy)]
    return out


def to_scene_frame(xy, pose: dict | None):
    if xy is None or not pose:
        return xy
    yaw = np.deg2rad(float(pose.get("yaw_deg", 0.0)))
    c, s_, p = np.cos(yaw), np.sin(yaw), pose.get("pos", [0, 0, 0])
    return [float(c * xy[0] - s_ * xy[1] + p[0]), float(s_ * xy[0] + c * xy[1] + p[1])]


def record_episode(scene: SceneSpec, cam: Camera, background: np.ndarray | None, rng: np.random.Generator,
                   cfg: GenConfig, workspace: dict, home: np.ndarray, units: Units, planner_cfg: dict | None = None) -> tuple[list[dict] | None, dict]:
    """Try one randomised layout. Returns (frames, info); frames is None when the expert did not succeed."""
    layout, world, observer = build_episode_world(scene, cam, background, rng, cfg, workspace, units)
    try:
        pc = dict(planner_cfg or {})
        smp = pc.pop("tilt_pitch_sample", None)  # [mean, std, lo, hi] deg: a grasp tilt per episode, as varied as a person's
        if smp:
            p0 = float(np.clip(rng.normal(smp[0], smp[1]), smp[2], smp[3]))
            pc["tilt_pitches_deg"] = (p0, p0 - 8, p0 + 8, p0 - 16)
        smp = pc.pop("grasp_roll_sample", None)  # [mean, std, lo, hi] deg
        if smp:
            pc["grasp_roll_deg"] = float(np.clip(rng.normal(smp[0], smp[1]), smp[2], smp[3]))
        pcfg = PlannerConfig(**{"v_max": cfg.v_max, **pc})
        plans, failures = plan_candidates(in_robot_frame(layout, cfg.robot_pose), pcfg, home, limit=cfg.max_candidates)
        if not plans:
            return None, {"success": False, "reason": "no reachable grasp"}
        pick = layout.task.pick
        info = {"success": False, "reason": "expert failed"}
        last_phase = PHASES.index(cfg.record_until) if cfg.record_until else None
        for plan in plans:
            world.reset(plan.q[0])
            z0 = world.object_pose(pick)[0][2]
            frames, lifted = [], False
            for t, q in enumerate(plan.q):
                if last_phase is None or plan.phase[t] <= last_phase:
                    frame = observer.observe()
                    frame["action"] = units.to_lerobot(q).astype(np.float32)
                    frames.append(frame)
                world.step(q)
                if plan.phase[t] in (PHASES.index("lift"), PHASES.index("carry")) and world.object_pose(pick)[0][2] > z0 + 0.015:
                    lifted = True
            for _ in range(int(0.5 * CONTROL_HZ)):
                world.step(plan.q[-1])
            res = world.evaluate(to_scene_frame(plan.info.get("target_xy"), cfg.robot_pose))
            info = {"success": bool(res.success and lifted), "reason": res.reason, "grasp": plan.grasp.label, "steps": len(frames),
                    "pick_xy": layout.get(pick).xy, "appearance": observer.kind}
            if info["success"]:
                return frames, info
        return None, info
    finally:
        world.close()


# ----------------------------------------------------------------------------
# Dataset writing (LeRobot format)
# ----------------------------------------------------------------------------

def features(cam: Camera, cfg: GenConfig) -> dict:
    names = [f"{j}.pos" for j in JOINTS]
    f = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": names},
        "action": {"dtype": "float32", "shape": (6,), "names": names},
        cfg.front_key: {"dtype": "video", "shape": (cam.height, cam.width, 3), "names": ["height", "width", "channels"]},
    }
    if cfg.wrist:
        w, h = wrist_size(cfg)
        f[WRIST] = {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
    return f


def generation_camera(scene: SceneSpec, cfg: GenConfig) -> Camera:
    cam = Camera.from_dict(scene.camera)
    cam = cam.scaled(cfg.width / cam.width)
    cam.height -= cam.height % 2  # video encoders want even sizes
    return cam


def generate_shard(run_dir: Path, root: Path, repo_id: str, episodes: int, seed: int, cfg: GenConfig, app_cfg: dict, log=print) -> dict:
    """Generate `episodes` successful episodes into one LeRobot dataset at `root`."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    scene = SceneSpec.load(run_dir / "scene.json")
    photo = cv2.imread(str(run_dir / "photo.jpg"), cv2.IMREAD_COLOR) if cfg.p_real_background else None
    cam = generation_camera(scene, cfg)
    background = None
    if photo is not None and cfg.p_real_background > 0:
        photo_rgb = cv2.resize(photo[..., ::-1], (cam.width, cam.height), interpolation=cv2.INTER_AREA)
        background = make_background(photo_rgb, scene, cam)
    units = Units(app_cfg["robot"])
    home = np.r_[np.deg2rad(app_cfg["home_deg"]), app_cfg.get("home_gripper_rad", 0.0)]
    home_jitter = app_cfg.get("home_jitter_deg")  # per-episode spread of the start pose (deg, five arm joints)
    rng = np.random.default_rng(seed)
    if root.exists():
        raise FileExistsError(root)
    import inspect
    video_args = {}
    if codec := app_cfg.get("vcodec"):
        if "rgb_encoder" in inspect.signature(LeRobotDataset.create).parameters:
            from lerobot.configs.video import RGBEncoderConfig
            video_args["rgb_encoder"] = RGBEncoderConfig(vcodec=codec)
        else:
            video_args["vcodec"] = codec
    ds = LeRobotDataset.create(repo_id, fps=CONTROL_HZ, features=features(cam, cfg), root=root,
                              robot_type=app_cfg.get("robot_type", "so101_follower"), use_videos=True,
                              **video_args)
    stats = {"episodes": 0, "attempts": 0, "frames": 0, "failures": {}, "appearance": {}}
    t0 = time.time()
    while stats["episodes"] < episodes and stats["attempts"] < 4 * episodes + 20:
        stats["attempts"] += 1
        home_i = home if not home_jitter else np.r_[home[:5] + np.deg2rad(rng.normal(0.0, home_jitter, 5)), home[5]]
        frames, info = record_episode(scene, cam, background, rng, cfg, app_cfg["workspace"], home_i, units, app_cfg.get("planner"))
        if frames is None:
            stats["failures"][info["reason"]] = stats["failures"].get(info["reason"], 0) + 1
            continue
        stats["appearance"][info["appearance"]] = stats["appearance"].get(info["appearance"], 0) + 1
        for f in frames:
            ds.add_frame({**f, "task": scene.task.instruction})
        ds.save_episode()
        stats["episodes"] += 1
        stats["frames"] += len(frames)
        log(f"  [{repo_id}] episode {stats['episodes']}/{episodes} ({len(frames)} frames, {info['grasp']}) "
            f"{(time.time() - t0) / stats['episodes']:.1f} s/episode")
    ds.finalize()
    stats["seconds"] = round(time.time() - t0, 1)
    return stats


def _shard_entry(args) -> None:
    run_dir, root, repo_id, episodes, seed, cfg, app_cfg = args
    stats = generate_shard(Path(run_dir), Path(root), repo_id, episodes, seed, cfg, app_cfg)
    (Path(root) / "gen_stats.json").write_text(json.dumps(stats, indent=2))


def generate(run_dir: Path, out: Path, episodes: int, cfg: GenConfig, app_cfg: dict, workers: int = 1, seed: int = 0,
             name: str = "so101_r2s2r", egl_devices: list[int] | None = None, log=print) -> dict:
    """Generate a dataset at `out/dataset`, in parallel shards that are merged at the end."""
    import multiprocessing as mp

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    repo = f"local/{name}"
    final_root = out / "dataset"
    if final_root.exists():
        raise FileExistsError(f"{final_root} already exists; choose another --out or remove it first")
    workers = max(1, min(workers, episodes))
    counts = [episodes // workers + (i < episodes % workers) for i in range(workers)]
    (out / "gen_config.json").write_text(json.dumps({"gen": asdict(cfg), "episodes": episodes, "seed": seed, "run_dir": str(run_dir)}, indent=2))
    if workers == 1:
        stats = [generate_shard(Path(run_dir), final_root, repo, episodes, seed, cfg, app_cfg, log)]
    else:
        from lerobot.datasets.aggregate import aggregate_datasets

        ctx = mp.get_context("spawn")
        jobs, roots, repos = [], [], []
        for i, n in enumerate(counts):
            root, rid = out / "shards" / f"shard_{i:03d}", f"{repo}_shard_{i:03d}"
            roots.append(root)
            repos.append(rid)
            if egl_devices:  # spread the renderers over GPUs; inherited by the child
                os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_devices[i % len(egl_devices)])
            p = ctx.Process(target=_shard_entry, args=((str(run_dir), str(root), rid, n, seed * 1000 + i, cfg, app_cfg),))
            p.start()
            jobs.append(p)
        for p in jobs:
            p.join()
        bad = [i for i, p in enumerate(jobs) if p.exitcode != 0]
        if bad:
            raise RuntimeError(f"shard(s) {bad} failed; see the log above. Shards are kept in {out / 'shards'}")
        stats = [json.loads((r / "gen_stats.json").read_text()) for r in roots]
        log("merging shards ...")
        aggregate_datasets(repos, repo, roots=roots, aggr_root=final_root)
        # Retain original shards for audit.
    total = {
        "dataset": str(final_root), "repo_id": repo,
        "episodes": sum(s["episodes"] for s in stats), "frames": sum(s["frames"] for s in stats),
        "attempts": sum(s["attempts"] for s in stats), "failures": {}, "appearance": {},
    }
    for s in stats:
        for key in ("failures", "appearance"):
            for k, v in s[key].items():
                total[key][k] = total[key].get(k, 0) + v
    total["expert_success_rate"] = round(total["episodes"] / max(total["attempts"], 1), 3)
    (out / "gen_stats.json").write_text(json.dumps(total, indent=2))
    return total


def preview(run_dir: Path, out_path: Path, cfg: GenConfig, app_cfg: dict, n: int = 10, seed: int = 0) -> None:
    """A contact sheet of first frames from randomised episodes, next to the real photo. Cheap sanity check."""
    scene = SceneSpec.load(run_dir / "scene.json")
    photo = cv2.imread(str(run_dir / "photo.jpg"), cv2.IMREAD_COLOR) if cfg.p_real_background else None
    cam = generation_camera(scene, cfg)
    tiles, background = [], None
    if photo is not None:
        photo_rgb = cv2.resize(photo[..., ::-1], (cam.width, cam.height), interpolation=cv2.INTER_AREA)
        background = make_background(photo_rgb, scene, cam)
        tiles.extend([photo_rgb, background])
    units = Units(app_cfg["robot"])
    home = np.r_[np.deg2rad(app_cfg["home_deg"]), 0.0]
    rng = np.random.default_rng(seed)
    if n < 1:
        raise ValueError("Preview requires at least one scene")
    for _ in range(n):
        _, world, observer = build_episode_world(scene, cam, background, rng, cfg, app_cfg["workspace"], units)
        world.reset(home)
        tiles.append(observer.front())
        world.close()
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out_path), np.vstack(rows)[..., ::-1])
