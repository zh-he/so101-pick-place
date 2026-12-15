"""Build a MuJoCo scene (SO-101 + table + objects) from a SceneSpec."""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .camera import Camera
from .spec import ObjectSpec, SceneSpec

ROOT = Path(__file__).resolve().parent.parent
SO101_XML = ROOT / "assets/so101/so101.xml"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
TIMESTEP = 1 / 480  # 16 physics steps per 30 Hz control tick
CONTROL_HZ = 30
SUBSTEPS = 16
WALL = 0.004  # container wall / bottom thickness (m)
# Which geom's friction a contact uses. MuJoCo takes the higher-priority geom's values and, at equal
# priority, the element-wise maximum. The SO-101 MJCF gives its gripper priority 1 (friction 1.0), so
# with objects and table at the default 0 every gripper-object contact used 1.0 and every
# object-table contact max(object, 1.0): object friction below 1 had no effect at all.
# Now the table (and anything else objects rest on) decides object-support friction and the objects
# decide gripper-object (and object-object) friction: two separate, identifiable parameters.
PRIORITY_SUPPORT = 3
PRIORITY_OBJECT = 2
TABLE_FRICTION = 1.0


def estimate_mass(o: ObjectSpec, asset: dict | None = None) -> float:
    if o.mass is not None:
        return float(o.mass)
    if asset is not None and asset.get("mass_kg"):  # from the reconstruction, scaled with the size
        return float(asset["mass_kg"] * np.prod(np.asarray(o.size) / np.asarray(asset["extents"])))
    lx, ly, h = o.size
    vol = lx * ly * h * (np.pi / 4 if o.shape == "cylinder" else 1.0)
    if o.kind == "bin":
        vol *= 0.25  # hollow
    return float(np.clip(vol * 450.0, 0.004, 0.4))  # light wood / printed plastic


def _fmt(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in np.atleast_1d(v))


def _add_mesh_object(asset: ET.Element, body: ET.Element, o: ObjectSpec) -> None:
    """Visual meshes + convex collision parts of an imported asset, scaled to o.size."""
    from .meshes import load_asset

    a = load_asset(o.mesh)
    scale = np.asarray(o.size, float) / np.asarray(a["extents"], float)
    tint = np.ones(3)
    if o.rgba is not None:  # colour jitter / measured colour, relative to the asset's dominant colour
        tint = np.clip(np.asarray(o.rgba[:3], float) / np.maximum(np.asarray(a["rgba"][:3], float), 0.02), 0.2, 5.0)
    for i, v in enumerate(a["visual"]):
        ET.SubElement(asset, "mesh", name=f"{o.name}_vis{i}", file=str(a["dir"] / v["file"]), scale=_fmt(scale), inertia="shell")
        rgba = np.r_[np.clip(np.asarray(v["rgba"][:3]) * tint, 0, 1), 1.0]
        ET.SubElement(body, "geom", name=f"{o.name}_v{i}", type="mesh", mesh=f"{o.name}_vis{i}", rgba=_fmt(rgba),
                      contype="0", conaffinity="0", group="2", mass="0")
    vols = np.asarray([c["volume"] for c in a["collision"]], float)
    masses = estimate_mass(o, a) * vols / vols.sum()
    for i, (c, m) in enumerate(zip(a["collision"], masses)):
        ET.SubElement(asset, "mesh", name=f"{o.name}_col{i}", file=str(a["dir"] / c["file"]), scale=_fmt(scale))
        ET.SubElement(body, "geom", name=f"{o.name}_g{i}", type="mesh", mesh=f"{o.name}_col{i}", mass=f"{m:.6g}", group="3",
                      rgba="0.5 0.5 0.5 0", friction=_fmt([o.friction, 0.02, 0.002]), condim="4", solref="0.004 1",
                      priority=str(PRIORITY_OBJECT))


def _add_object(world: ET.Element, o: ObjectSpec, table_z: float, asset: ET.Element | None = None) -> None:
    lx, ly, h = (float(v) for v in o.size)
    rgba = _fmt(o.rgba_or_default())
    body = ET.SubElement(
        world, "body", name=o.name, pos=_fmt([o.xy[0], o.xy[1], table_z + 0.0005]),
        quat=_fmt([np.cos(o.yaw / 2), 0, 0, np.sin(o.yaw / 2)]),
    )
    if o.movable:
        ET.SubElement(body, "freejoint", name=f"{o.name}_free")
    if o.mesh:
        _add_mesh_object(asset, body, o)
        return
    common = dict(rgba=rgba, friction=_fmt([o.friction, 0.02, 0.002]), condim="4", solref="0.004 1", priority=str(PRIORITY_OBJECT))
    parts: list[dict] = []
    if o.kind == "bin":
        t = min(WALL, lx / 6, ly / 6)
        if o.shape == "cylinder":
            r = lx / 2
            parts.append(dict(type="cylinder", size=_fmt([r, t / 2]), pos=_fmt([0, 0, t / 2])))
            n = 14
            seg = 2 * (r - t / 2) * np.tan(np.pi / n) / 2 + t / 2
            for i in range(n):
                a = 2 * np.pi * i / n
                parts.append(dict(
                    type="box", size=_fmt([t / 2, seg, h / 2]),
                    pos=_fmt([(r - t / 2) * np.cos(a), (r - t / 2) * np.sin(a), h / 2]),
                    quat=_fmt([np.cos(a / 2), 0, 0, np.sin(a / 2)]),
                ))
        else:
            parts.append(dict(type="box", size=_fmt([lx / 2, ly / 2, t / 2]), pos=_fmt([0, 0, t / 2])))
            for sx in (-1, 1):
                parts.append(dict(type="box", size=_fmt([t / 2, ly / 2, h / 2]), pos=_fmt([sx * (lx / 2 - t / 2), 0, h / 2])))
            for sy in (-1, 1):
                parts.append(dict(type="box", size=_fmt([lx / 2, t / 2, h / 2]), pos=_fmt([0, sy * (ly / 2 - t / 2), h / 2])))
    elif o.shape == "cylinder":
        parts.append(dict(type="cylinder", size=_fmt([lx / 2, h / 2]), pos=_fmt([0, 0, h / 2])))
    else:
        parts.append(dict(type="box", size=_fmt([lx / 2, ly / 2, h / 2]), pos=_fmt([0, 0, h / 2])))
    mass = estimate_mass(o) / len(parts)
    for i, p in enumerate(parts):
        ET.SubElement(body, "geom", name=f"{o.name}_g{i}", mass=f"{mass:.6g}", **common, **p)


def build_mjcf(
    spec: SceneSpec,
    camera: Camera | None = None,
    sheet: dict | None = None,
    table_rgba=None,
    extra_cameras: dict[str, dict] | None = None,
    light_pos=(0.2, 0.0, 1.5),
    light_diffuse: float = 0.6,
    ambient: float = 0.45,
    light_rgb=(1.0, 1.0, 1.0),
    table_texture: str | None = None,
    texture_repeat: float = 3.0,
    sky_rgb=None,
    decor: list[dict] | None = None,
    wrist_camera: dict | None = None,
    robot_pose: dict | None = None,
) -> str:
    """Return MJCF for the scene.

    camera: the calibrated photo camera, added as camera "photo".
    sheet:  {"png": path, "center": [x, y], "yaw_deg": a, "size": [w, h]} marker sheet lying on the table.
    decor:  static flat things lying on the table that objects may rest on (a mouse pad):
            [{"name", "xy": [x, y], "size": [lx, ly, h], "yaw": rad, "rgba": [...], "texture": png?}]
    wrist_camera: {"fovy": deg, "pos": [x, y, z]?, "euler": [a, b, c]?} replaces the MJCF's 16:9 wrist camera
            (whose sensor size fixes its aspect) by a plain pinhole one, for 4:3 wrist images.
            A calibrated camera instead gives {"K": 3x3 pixels, "size": [w, h], "pos": [...], "quat": [w, x, y, z]}
            (pose of the MuJoCo camera frame in the gripper body; see Camera.mujoco_attrs for the conventions).
    robot_pose: {"pos": [x, y, z], "yaw_deg": a} pose of the robot base in the scene frame (default: the origin).
    """
    root = ET.parse(SO101_XML).getroot()
    root.find("compiler").set("meshdir", str(SO101_XML.parent / "assets"))
    opt = root.find("option")
    opt.set("timestep", f"{TIMESTEP:.8f}")
    opt.set("iterations", "30")
    visual = root.find("visual")
    w = max(1280, camera.width if camera else 0)
    h = max(960, camera.height if camera else 0)
    ET.SubElement(visual, "global", offwidth=str(w), offheight=str(h))
    ET.SubElement(visual, "headlight", ambient=_fmt([ambient] * 3), diffuse="0.5 0.5 0.5", specular="0 0 0")
    ET.SubElement(visual, "quality", shadowsize="4096")
    # Shadows are mapped over the model's "extent": keep it to the workspace, or close-ups
    # (the wrist camera) show staircase shadows.
    ET.SubElement(root, "statistic", extent="0.7", center=_fmt([0.2, 0.0, spec.table_z + 0.1]))
    asset = root.find("asset")
    world = root.find("worldbody")
    if robot_pose:  # where the robot base really sits in the frame the cameras and the table were calibrated in
        base = world.find("body[@name='base']")
        yaw = np.deg2rad(float(robot_pose.get("yaw_deg", 0.0)))
        base.set("pos", _fmt(robot_pose.get("pos", [0, 0, 0])))
        base.set("quat", _fmt([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
    ET.SubElement(world, "light", pos=_fmt(light_pos), dir="0 0 -1", diffuse=_fmt(np.asarray(light_rgb) * light_diffuse), castshadow="true")
    if sky_rgb is not None:  # what the camera sees beyond the table
        ET.SubElement(asset, "texture", type="skybox", builtin="flat", rgb1=_fmt(sky_rgb), rgb2=_fmt(sky_rgb), width="32", height="192")
    if spec.robot_rgb is not None:  # the arm's printed parts, as seen in the photo
        for mat in asset.findall("material"):
            if mat.get("rgba", "").startswith("1 0.82 0.12"):
                mat.set("rgba", _fmt([*spec.robot_rgb, 1]))
    if table_rgba is None:
        table_rgba = [*spec.table_rgb, 1] if spec.table_rgb is not None else (0.62, 0.55, 0.45, 1)
    z = spec.table_z
    table = ET.SubElement(
        world, "geom", name="table", type="box", pos=_fmt([0.2, 0, z - 0.02]), size="0.6 0.6 0.02",
        rgba=_fmt(table_rgba), friction=_fmt([TABLE_FRICTION, 0.02, 0.002]), priority=str(PRIORITY_SUPPORT),
    )
    if wrist_camera is not None:
        for cam_el in root.iter("camera"):
            if cam_el.get("name") == "wrist_cam":
                for k in ("sensorsize", "focal", "resolution", "focalpixel", "principal", "principalpixel"):
                    cam_el.attrib.pop(k, None)
                if wrist_camera.get("K") is not None:
                    K = np.asarray(wrist_camera["K"], float)
                    cw, ch = (int(v) for v in wrist_camera.get("size", (640, 480)))
                    cam_el.set("resolution", f"{cw} {ch}")
                    cam_el.set("focalpixel", f"{K[0, 0]:.4f} {K[1, 1]:.4f}")
                    cam_el.set("principalpixel", f"{cw / 2 - K[0, 2] - 0.5:.4f} {ch / 2 - K[1, 2] - 0.5:.4f}")
                    cam_el.set("sensorsize", f"{cw * 1e-5:.6f} {ch * 1e-5:.6f}")
                else:
                    cam_el.set("fovy", f"{float(wrist_camera.get('fovy', 70.0)):.6g}")
                if wrist_camera.get("pos") is not None:
                    cam_el.set("pos", _fmt(wrist_camera["pos"]))
                if wrist_camera.get("quat") is not None:
                    cam_el.attrib.pop("euler", None)
                    cam_el.set("quat", " ".join(f"{float(v):.8f}" for v in wrist_camera["quat"]))
                elif wrist_camera.get("euler") is not None:
                    cam_el.set("euler", _fmt(wrist_camera["euler"]))
    for i, d in enumerate(decor or []):
        lx, ly, dh = (float(v) for v in d["size"])
        attrs = dict(name=d.get("name", f"decor_{i}"), type="box", size=_fmt([lx / 2, ly / 2, dh / 2]),
                     pos=_fmt([d["xy"][0], d["xy"][1], z + dh / 2]), quat=_fmt([np.cos(d.get("yaw", 0) / 2), 0, 0, np.sin(d.get("yaw", 0) / 2)]),
                     rgba=_fmt(d.get("rgba", [0.3, 0.3, 0.3, 1])), friction=_fmt([d.get("friction", TABLE_FRICTION), 0.02, 0.002]),
                     priority=str(PRIORITY_SUPPORT))
        if d.get("texture"):
            ET.SubElement(asset, "texture", name=f"decor_tex{i}", type="2d", file=str(d["texture"]))
            ET.SubElement(asset, "material", name=f"decor_mat{i}", texture=f"decor_tex{i}", specular="0", shininess="0")
            attrs["material"], attrs["rgba"] = f"decor_mat{i}", "1 1 1 1"
        ET.SubElement(world, "geom", **attrs)
    if table_texture is not None:
        ET.SubElement(asset, "texture", name="table_tex", type="2d", file=str(table_texture))
        ET.SubElement(asset, "material", name="table_mat", texture="table_tex", texrepeat=_fmt([texture_repeat] * 2), texuniform="true", specular="0", shininess="0")
        table.set("material", "table_mat")
        table.set("rgba", "1 1 1 1")
    if sheet is not None:
        sw, sh = sheet["size"]
        ET.SubElement(asset, "texture", name="sheet_tex", type="2d", file=str(sheet["png"]))
        ET.SubElement(asset, "material", name="sheet_mat", texture="sheet_tex", specular="0", shininess="0")
        # Explicit UVs: image top-left = (-w/2, +h/2) seen from above (v = 0 is the top row).
        ET.SubElement(
            asset, "mesh", name="sheet_mesh",
            vertex=_fmt([-sw / 2, -sh / 2, 0, sw / 2, -sh / 2, 0, sw / 2, sh / 2, 0, -sw / 2, sh / 2, 0,
                         -sw / 2, -sh / 2, -0.0004, sw / 2, -sh / 2, -0.0004, sw / 2, sh / 2, -0.0004, -sw / 2, sh / 2, -0.0004]),
            texcoord="0 1  1 1  1 0  0 0  0 1  1 1  1 0  0 0",
            face="0 1 2  0 2 3  4 6 5  4 7 6",
        )
        a = np.deg2rad(sheet.get("yaw_deg", 0.0))
        ET.SubElement(
            world, "geom", name="marker_sheet", type="mesh", mesh="sheet_mesh", material="sheet_mat",
            pos=_fmt([sheet["center"][0], sheet["center"][1], z + 0.0005]),
            quat=_fmt([np.cos(a / 2), 0, 0, np.sin(a / 2)]), contype="0", conaffinity="0",
        )
    if camera is not None:
        ET.SubElement(world, "camera", name="photo", **camera.mujoco_attrs())
    ET.SubElement(world, "camera", name="overview", pos="0.66 -0.46 0.50", xyaxes="0.707 0.707 0 -0.382 0.382 0.841", fovy="45")
    for name, attrs in (extra_cameras or {}).items():
        ET.SubElement(world, "camera", name=name, **attrs)
    for o in spec.objects:
        _add_object(world, o, z, asset)
    return ET.tostring(root, encoding="unicode")


def perturbed(spec: SceneSpec, rng: np.random.Generator, xy_sigma=0.004, yaw_sigma_deg=4.0, size_rel=0.06) -> SceneSpec:
    """A copy of the scene with object poses and sizes jittered, to model perception error."""
    s = copy.deepcopy(spec)
    for o in s.objects:
        o.xy = [float(v + rng.normal(0, xy_sigma)) for v in o.xy]
        o.yaw = float(o.yaw + np.deg2rad(rng.normal(0, yaw_sigma_deg)))
        k = 1 + rng.uniform(-size_rel, size_rel, 3)
        if o.shape == "cylinder":
            k[1] = k[0]
        o.size = [float(a * b) for a, b in zip(o.size, k)]
    return s
