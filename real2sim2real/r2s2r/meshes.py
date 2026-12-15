"""Real object geometry for the twin.

An *asset* is a folder with
  asset.json     extents (bounding box, m), dominant colour, mass, proxy shape, provenance
  visual_*.obj   meshes for rendering (one per material colour)
  col_*.stl      convex parts for collision (CoACD), with their volumes

Coordinates: z up, origin at the centre of the bounding box's bottom face, so an asset placed at
(x, y, table_z) stands on the table. `ObjectSpec.mesh` points at the folder; the scene scales the
meshes so that the bounding box matches `ObjectSpec.size`.

Sources:
  import_r2w2r   an accepted Real2Worlds2Real object run (its `runtime.json` collision bodies, z up,
                 plus `object.glb` for colours); one asset per rigid body
  write_asset    any list of trimesh meshes (used for the stand-in's hidden ground truth)
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

ASSET_FILE = "asset.json"
Y_UP_TO_Z_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)  # glTF (y up) -> z up


@lru_cache(maxsize=64)
def _load(path: str) -> dict:
    d = json.loads((Path(path) / ASSET_FILE).read_text())
    d["dir"] = Path(path)
    return d


def load_asset(path) -> dict:
    return _load(str(Path(path).resolve()))


def proxy_shape(mesh) -> str:
    """'cylinder' if the footprint is round, else 'box'."""
    from shapely.geometry import MultiPoint

    hull = MultiPoint(mesh.vertices[:, :2]).convex_hull
    lo, hi = mesh.bounds[:, :2]
    lx, ly = hi - lo
    if abs(lx - ly) > 0.08 * max(lx, ly):
        return "box"
    circle = np.pi * (max(lx, ly) / 2) ** 2
    return "cylinder" if 0.93 < hull.area / circle < 1.07 else "box"  # a square scores 4/pi


def convex_parts(mesh, threshold: float = 0.04, max_hulls: int = 24) -> list:
    """CoACD approximate convex decomposition (a single hull when the shape is convex enough)."""
    import trimesh

    hull = mesh.convex_hull
    if mesh.is_watertight and mesh.volume > 0.97 * hull.volume:
        return [hull]
    import coacd

    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces)), threshold=threshold,
                            max_convex_hull=max_hulls, preprocess_mode="auto", seed=0)
    out = []
    for v, f in parts:
        p = trimesh.Trimesh(v, f, process=True).convex_hull
        if p.volume > 1e-10:
            out.append(p)
    return out


def write_asset(parts: list[tuple], out_dir, mass_kg: float | None = None, density: float | None = None, source: str = "",
                collision=None, coacd_threshold: float = 0.04, extra: dict | None = None) -> dict:
    """parts: [(trimesh.Trimesh, rgba)] in metres, z up, any origin. collision: mesh to decompose
    (default: all parts merged). Writes the asset folder and returns its description."""
    import trimesh

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in list(out.glob("visual_*.obj")) + list(out.glob("col_*.stl")):
        f.unlink()
    merged = trimesh.util.concatenate([m for m, _ in parts])
    geo = collision if collision is not None else merged
    lo, hi = geo.bounds
    shift = -np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    T = np.eye(4)
    T[:3, 3] = shift
    visual, areas = [], []
    for i, (m, rgba) in enumerate(parts):
        m = m.copy()
        m.apply_transform(T)
        name = f"visual_{i}.obj"
        trimesh.Trimesh(m.vertices, m.faces, process=False).export(out / name)
        visual.append({"file": name, "rgba": [float(c) for c in rgba]})
        areas.append(float(m.area))
    geo = geo.copy()
    geo.apply_transform(T)
    hulls = convex_parts(geo, coacd_threshold)
    collision_desc = []
    for i, h in enumerate(hulls):
        name = f"col_{i}.stl"
        h.export(out / name)
        collision_desc.append({"file": name, "volume": float(h.volume)})
    if mass_kg is None and density is not None:
        vol = float(geo.volume) if geo.is_watertight else sum(c["volume"] for c in collision_desc)
        mass_kg = density * abs(vol)
    w = np.asarray(areas) / max(sum(areas), 1e-12)
    rgba = (np.asarray([v["rgba"] for v in visual]) * w[:, None]).sum(axis=0)
    desc = {
        "extents": [float(v) for v in (hi - lo)], "rgba": [float(c) for c in rgba], "mass_kg": mass_kg,
        "proxy_shape": proxy_shape(geo), "visual": visual, "collision": collision_desc, "source": source, **(extra or {}),
    }
    (out / ASSET_FILE).write_text(json.dumps(desc, indent=2))
    _load.cache_clear()
    return desc


# ----------------------------------------------------------------------------
# Real2Worlds2Real
# ----------------------------------------------------------------------------

def _glb_colours(glb: Path) -> dict[str, list[tuple]]:
    """{body name: [(mesh in z-up world coordinates, rgba)]} from an R2W2R object.glb."""
    import trimesh

    scene = trimesh.load(str(glb), force="scene")
    out: dict[str, list[tuple]] = {}
    for node in scene.graph.nodes_geometry:
        T, gname = scene.graph.get(node)
        m = scene.geometry[gname].copy()
        rgba = [0.6, 0.6, 0.6, 1.0]
        mat = getattr(m.visual, "material", None)
        base = getattr(mat, "baseColorFactor", None) if mat is not None else None
        if base is not None:
            base = np.asarray(base, float)
            rgba = (base / 255.0 if base.max() > 1.0 else base).tolist()
        elif mat is not None and getattr(mat, "main_color", None) is not None:
            rgba = (np.asarray(mat.main_color, float) / 255.0).tolist()
        m.apply_transform(Y_UP_TO_Z_UP @ T)
        body = re.sub(r"_[0-9a-f]{6}$", "", node)
        out.setdefault(body, []).append((m, rgba))
    return out


def _pose_matrix(pose) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    T = np.eye(4)
    T[:3, 3] = pose[:3]
    T[:3, :3] = Rotation.from_quat(pose[3:7]).as_matrix()  # x y z w
    return T


def find_accepted_attempt(run_dir) -> Path:
    """The attempt folder an accepted R2W2R run points at, and its rigid-contact evidence."""
    run_dir = Path(run_dir)
    final = json.loads((run_dir / "final.json").read_text())
    if final.get("delivery_status") not in ("simulation_verified", "accepted", "verified"):
        raise RuntimeError(f"{run_dir}: run not accepted (delivery_status={final.get('delivery_status')})")
    return run_dir / "attempts" / final["attempt_id"]


def import_r2w2r(run_dir, out_root, names: dict[str, str] | None = None, masses: dict[str, float] | None = None,
                 coacd_threshold: float = 0.04) -> dict[str, Path]:
    """One asset per rigid body of an accepted R2W2R object run. Returns {object name: asset folder}.

    names:  {r2w2r body id: object name in the twin} (default: the body id)
    masses: {object name: kg} measured masses; otherwise R2W2R's assumed density x volume
    """
    import trimesh

    attempt = find_accepted_attempt(run_dir)
    contact = sorted(attempt.glob("rigid-contact-*/runtime.json"))
    if not contact:
        raise FileNotFoundError(f"{attempt}: no rigid-contact runtime.json (the contact review never ran)")
    runtime = json.loads(contact[-1].read_text())
    density = float(runtime.get("contact", {}).get("density_kg_m3", 900.0))
    colours = _glb_colours(attempt / "object.glb") if (attempt / "object.glb").exists() else {}
    out: dict[str, Path] = {}
    for b in runtime["bodies"]:
        name = (names or {}).get(b["id"], b["id"])
        T_body = _pose_matrix(b["pose"])
        coll = trimesh.Trimesh(np.asarray(b["vertices"], float), np.asarray(b["triangles"], int), process=True)
        if np.abs(coll.bounds).max() > 0.5 or coll.bounds[0][2] > 0.2:  # world coordinates rather than body-local
            coll.apply_transform(np.linalg.inv(T_body))
        parts = []
        for vis_name in b.get("visual_objects", []):
            for m, rgba in colours.get(vis_name, []):
                m = m.copy()
                m.apply_transform(np.linalg.inv(T_body))
                parts.append((m, rgba))
        if not parts:
            parts = [(coll, [0.6, 0.6, 0.6, 1.0])]
        dest = Path(out_root) / name
        write_asset(parts, dest, mass_kg=(masses or {}).get(name), density=density, collision=coll, coacd_threshold=coacd_threshold,
                    source=f"r2w2r:{Path(run_dir).name}/{attempt.name}/{b['id']}",
                    extra={"r2w2r": {"run": str(Path(run_dir).resolve()), "body": b["id"], "assumed_density_kg_m3": density,
                                     "assumed_friction": runtime.get("contact", {}).get("friction")}})
        out[name] = dest
    return out


# ----------------------------------------------------------------------------
# Procedural shapes (stand-in ground truth)
# ----------------------------------------------------------------------------

def rounded_box(extents, radius: float = 0.0015):
    """A box with rounded edges (Minkowski sum of a smaller box and a sphere, as a convex hull)."""
    import trimesh

    e = np.asarray(extents, float) / 2 - radius
    s = trimesh.creation.icosphere(subdivisions=1, radius=radius)
    corners = np.array([[x, y, z] for x in (-e[0], e[0]) for y in (-e[1], e[1]) for z in (-e[2], e[2])])
    return trimesh.Trimesh(np.concatenate([s.vertices + c for c in corners])).convex_hull


def cup(d_bottom: float, d_top: float, height: float, wall: float = 0.003, floor: float = 0.004, sections: int = 48):
    """An open container: a revolved profile (outer wall up, rim, inner wall down, floor)."""
    import trimesh

    rb, rt = d_bottom / 2, d_top / 2
    profile = np.array([[0.0, 0.0], [rb, 0.0], [rt, height], [rt - wall, height], [rb - wall, floor], [0.0, floor]])
    return trimesh.creation.revolve(profile, sections=sections)
