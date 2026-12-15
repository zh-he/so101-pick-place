"""Scene description shared by perception, simulation and planning.

Everything is plain data and round-trips through JSON, so a reconstructed scene
can be inspected and corrected by hand before planning.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

COLOR_RGBA = {
    "red": [0.85, 0.10, 0.10, 1],
    "orange": [0.95, 0.50, 0.08, 1],
    "yellow": [0.95, 0.85, 0.10, 1],
    "green": [0.10, 0.65, 0.20, 1],
    "cyan": [0.10, 0.75, 0.80, 1],
    "blue": [0.10, 0.25, 0.85, 1],
    "purple": [0.50, 0.15, 0.70, 1],
    "pink": [0.95, 0.45, 0.65, 1],
    "white": [0.92, 0.92, 0.92, 1],
    "gray": [0.5, 0.5, 0.5, 1],
    "black": [0.08, 0.08, 0.08, 1],
    "brown": [0.45, 0.28, 0.12, 1],
}


@dataclass
class ObjectSpec:
    name: str
    shape: str  # "box" | "cylinder"
    xy: list[float]  # centre on the table, robot base frame (m)
    size: list[float]  # box: [lx, ly, h]; cylinder: [d, d, h]  (m)
    yaw: float = 0.0  # rad, about world z
    kind: str = "block"  # "block" (solid) | "plate" (low, solid) | "bin" (open container)
    color: str = "gray"
    rgba: list[float] | None = None
    movable: bool = True
    mass: float | None = None  # kg; None = estimated from volume
    friction: float = 1.0
    fit_iou: float = 0.0  # silhouette agreement with the photo (0..1)
    label: str = ""  # free-text description from the detector
    # Optional real geometry (see r2s2r/meshes.py): an asset folder with visual meshes and convex
    # collision parts. The mesh is scaled so its bounding box matches `size`; `shape` stays the
    # box / cylinder proxy that perception, planning and the success check reason about.
    mesh: str | None = None

    @property
    def height(self) -> float:
        return float(self.size[2])

    def footprint(self, margin: float = 0.0) -> np.ndarray:
        """(N,2) polygon of the footprint on the table."""
        if self.shape == "cylinder":
            a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            r = self.size[0] / 2 + margin
            return np.c_[np.cos(a), np.sin(a)] * r + np.asarray(self.xy)
        hx, hy = self.size[0] / 2 + margin, self.size[1] / 2 + margin
        local = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return local @ np.array([[c, s], [-s, c]]) + np.asarray(self.xy)

    def contains_xy(self, xy, margin: float = 0.0) -> bool:
        """Is a table point inside the footprint shrunk by `margin`?"""
        d = np.asarray(xy, float) - np.asarray(self.xy)
        if self.shape == "cylinder":
            return bool(np.hypot(*d) <= self.size[0] / 2 - margin)
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        lx, ly = c * d[0] + s * d[1], -s * d[0] + c * d[1]
        return bool(abs(lx) <= self.size[0] / 2 - margin and abs(ly) <= self.size[1] / 2 - margin)

    def rgba_or_default(self) -> list[float]:
        return list(self.rgba) if self.rgba else list(COLOR_RGBA.get(self.color, COLOR_RGBA["gray"]))


@dataclass
class TaskSpec:
    instruction: str
    pick: str  # object name
    relation: str  # "in" | "on" | "at"
    target: str | None = None  # object name for "in"/"on"
    target_xy: list[float] | None = None  # table point for "at"


@dataclass
class SceneSpec:
    objects: list[ObjectSpec] = field(default_factory=list)
    task: TaskSpec | None = None
    table_z: float = 0.0
    camera: dict | None = None  # Camera.to_dict() of the photo
    robot_q: list[float] | None = None  # joint angles (rad, sim convention) when the photo was taken
    calibration: str = "markers"  # how the camera was calibrated: "markers" | "points" | "robot"
    table_rgb: list[float] | None = None  # table colour measured in the photo (0..1)
    robot_rgb: list[float] | None = None  # colour of the arm's printed parts measured in the photo (0..1)
    notes: list[str] = field(default_factory=list)

    def get(self, name: str) -> ObjectSpec:
        for o in self.objects:
            if o.name == name:
                return o
        raise KeyError(f"No object named {name!r}; have {[o.name for o in self.objects]}")

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)

    def save(self, path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @staticmethod
    def from_dict(d: dict) -> "SceneSpec":
        d = dict(d)
        d["objects"] = [ObjectSpec(**o) for o in d.get("objects", [])]
        d["task"] = TaskSpec(**d["task"]) if d.get("task") else None
        return SceneSpec(**d)

    @staticmethod
    def load(path) -> "SceneSpec":
        scene = SceneSpec.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        for obj in scene.objects:
            if obj.mesh and not Path(obj.mesh).is_absolute():
                obj.mesh = str((Path(path).resolve().parent / obj.mesh).resolve())
        return scene
