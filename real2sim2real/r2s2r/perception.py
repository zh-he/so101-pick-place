"""Photo -> objects on the table.

1. find object masks (colour segmentation here; vlm.py adds a language-model detector),
2. fit a box or a cylinder standing on the table to each mask by matching silhouettes
   through the calibrated camera (analysis by synthesis: no depth sensor needed).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from .camera import Camera
from .spec import COLOR_RGBA, ObjectSpec

HUES = [  # OpenCV hue (0..180) upper bounds
    (8, "red"), (20, "orange"), (34, "yellow"), (85, "green"), (100, "cyan"), (130, "blue"), (150, "purple"), (170, "pink"), (181, "red"),
]


@dataclass
class Detection:
    mask: np.ndarray  # bool (H, W)
    color: str
    label: str = ""
    shape_hint: str | None = None  # "box" | "cylinder" | None
    kind_hint: str | None = None  # "block" | "plate" | "bin" | None


# ----------------------------------------------------------------------------
# Colour
# ----------------------------------------------------------------------------

def color_name(bgr_pixels: np.ndarray) -> str:
    """Name the dominant colour of a set of pixels (N,3 uint8 BGR)."""
    hsv = cv2.cvtColor(bgr_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    chroma = (hsv[:, 1] > 70) & (hsv[:, 2] > 50)
    if chroma.mean() < 0.4:
        v = np.median(hsv[:, 2])
        return "white" if v > 170 else "black" if v < 75 else "gray"
    names = _hue_class(hsv[chroma, 0])
    vals, counts = np.unique(names, return_counts=True)
    return str(HUE_NAMES[vals[np.argmax(counts)]])


HUE_NAMES = ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink"]


def _hue_class(h: np.ndarray) -> np.ndarray:
    out = np.zeros(h.shape, int)
    for bound, name in reversed(HUES):
        out[h < bound] = HUE_NAMES.index(name)
    return out


def workspace_mask(cam: Camera, workspace: dict, table_z: float, grow: float = 0.03) -> np.ndarray:
    (x0, x1), (y0, y1) = workspace["x"], workspace["y"]
    corners = np.array([[x0 - grow, y0 - grow], [x1 + grow, y0 - grow], [x1 + grow, y1 + grow], [x0 - grow, y1 + grow]])
    uv = cam.project(np.c_[corners, np.full(4, table_z)])
    mask = np.zeros((cam.height, cam.width), np.uint8)
    cv2.fillConvexPoly(mask, np.round(uv).astype(np.int32), 1)
    return mask.astype(bool)


def segment_by_color(image_bgr: np.ndarray, roi: np.ndarray, markers: np.ndarray | None = None, min_area: int | None = None, thresh: float = 14.0) -> list[Detection]:
    """Objects = connected regions inside `roi` whose colour differs from the background.

    `markers` marks where the calibration markers lie (they may be partly hidden).
    The background is modelled as the few dominant colours inside the region of
    interest (table top, paper sheet). Works for coloured objects, and for black or
    white ones on a table of a different brightness. Grey shadows are ignored, so
    grey objects on a grey or white table are not found (use the vlm backend).
    """
    H, W = image_bgr.shape[:2]
    min_area = min_area or max(120, int(2.5e-4 * H * W))
    blur = cv2.GaussianBlur(image_bgr, (5, 5), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    px = lab[roi]
    if len(px) < 500:
        return []
    sample = px[np.random.default_rng(0).choice(len(px), min(len(px), 20000), replace=False)]
    feat = sample * np.array([0.35, 1.0, 1.0], np.float32)
    _, labels, centers = cv2.kmeans(feat, 4, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    centers = centers / np.array([0.35, 1.0, 1.0], np.float32)
    share = np.bincount(labels.ravel(), minlength=4) / len(sample)
    chroma = np.hypot(centers[:, 1] - 128, centers[:, 2] - 128)
    # A colour covering a quarter of the work area is a surface (table, mat, mouse pad), not an object.
    bg = [c for c, s, ch in zip(centers, share, chroma) if s >= 0.25 or (s >= 0.08 and ch < 12)]
    if not bg:
        bg = [centers[np.argmax(share)]]
    # A pixel is background if it has a background colour's chroma and is not much brighter.
    # Darker is allowed (that is a shadow) unless it is close to black.
    is_bg = np.zeros(lab.shape[:2], bool)
    for c in bg:
        d_ab = np.hypot(lab[..., 1] - c[1], lab[..., 2] - c[2])
        d_l = lab[..., 0] - c[0]
        is_bg |= (d_ab < thresh) & (d_l < 40) & ((lab[..., 0] > 60) | (np.abs(d_l) < 25))
    if markers is not None:  # printed markers are black and white; coloured pixels there are objects on top
        is_bg |= markers & (np.hypot(lab[..., 1] - 128, lab[..., 2] - 128) < 12)
    fg = (~is_bg & roi).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # Split the foreground by colour class so that touching objects (a block in a bin) stay separate.
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV).astype(int)
    chromatic = (hsv[..., 1] > 70) & (hsv[..., 2] > 50)
    cls = np.where(chromatic, _hue_class(hsv[..., 0]), -1)
    comps: list[tuple[np.ndarray, int]] = []
    for c in list(range(len(HUE_NAMES))) + [-1]:
        m = (fg.astype(bool) & (cls == c)).astype(np.uint8)
        if m.sum() < min_area // 4:
            continue
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab_img, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= min_area // 4:
                comps.append((lab_img == i, c))
    # Dark, unsaturated fragments next to a coloured region are its shaded faces: merge them.
    chrom = [(m, c) for m, c in comps if c >= 0]
    for m, c in comps:
        if c >= 0:
            continue
        grown = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        touching = [(int((grown & cm).sum()), j) for j, (cm, _) in enumerate(chrom)]
        touching = [t for t in touching if t[0] > 0]
        if touching and m.sum() < 1.5 * chrom[max(touching)[1]][0].sum():
            j = max(touching)[1]
            chrom[j] = (chrom[j][0] | m, chrom[j][1])
        else:
            chrom.append((m, c))
    out = []
    for m, c in chrom:
        if m.sum() < min_area:
            continue
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(m)
        cv2.drawContours(filled, [max(cnts, key=cv2.contourArea)], -1, 1, -1)  # a bin's interior belongs to the bin
        out.append(Detection(filled.astype(bool), color_name(image_bgr[m.astype(bool)])))
    out.sort(key=lambda d: -int(d.mask.sum()))
    return out


def refine_box_with_grabcut(image_bgr: np.ndarray, box, forbid: np.ndarray | None = None) -> np.ndarray:
    """Mask of the object inside a bounding box (x0, y0, x1, y1) via GrabCut."""
    H, W = image_bgr.shape[:2]
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W - 1, x1), min(H - 1, y1)
    pad = int(0.35 * max(x1 - x0, y1 - y0)) + 8
    cx0, cy0, cx1, cy1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    crop = image_bgr[cy0:cy1, cx0:cx1]
    mask = np.zeros(crop.shape[:2], np.uint8)
    rect = (x0 - cx0, y0 - cy0, max(2, x1 - x0), max(2, y1 - y0))
    try:
        cv2.grabCut(crop, mask, rect, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
        fg = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    except cv2.error:
        fg = np.zeros(crop.shape[:2], bool)
    if fg.sum() < 0.15 * rect[2] * rect[3]:  # GrabCut gave up: fall back to the box itself
        fg = np.zeros(crop.shape[:2], bool)
        fg[rect[1] : rect[1] + rect[3], rect[0] : rect[0] + rect[2]] = True
    full = np.zeros((H, W), bool)
    full[cy0:cy1, cx0:cx1] = fg
    if forbid is not None:
        full &= ~forbid
    n, lab_img, stats, _ = cv2.connectedComponentsWithStats(full.astype(np.uint8), connectivity=8)
    if n > 2:
        full = lab_img == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return full


# ----------------------------------------------------------------------------
# Silhouette fitting
# ----------------------------------------------------------------------------

_CIRCLE = np.c_[np.cos(np.linspace(0, 2 * np.pi, 20, endpoint=False)), np.sin(np.linspace(0, 2 * np.pi, 20, endpoint=False))]


def primitive_vertices(shape: str, xy, yaw: float, size, table_z: float) -> np.ndarray:
    lx, ly, h = size
    if shape == "cylinder":
        base = _CIRCLE * (lx / 2)
    else:
        local = np.array([[-lx, -ly], [lx, -ly], [lx, ly], [-lx, ly]]) / 2
        c, s = np.cos(yaw), np.sin(yaw)
        base = local @ np.array([[c, s], [-s, c]])
    base = base + np.asarray(xy)
    n = len(base)
    return np.r_[np.c_[base, np.full(n, table_z)], np.c_[base, np.full(n, table_z + h)]]


def silhouette(cam: Camera, shape: str, xy, yaw, size, table_z: float) -> np.ndarray:
    """(N,2) convex outline of the primitive in the image."""
    uv = cam.project(primitive_vertices(shape, xy, yaw, size, table_z))
    return cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)


def fit_primitive(mask: np.ndarray, cam: Camera, table_z: float = 0.0, shape_hint: str | None = None) -> tuple[str, list[float], float, list[float], float]:
    """Fit a box / cylinder standing on the table to a mask. Returns (shape, xy, yaw, size, IoU)."""
    ys, xs = np.nonzero(mask)
    pad = 12
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    x1, y1 = min(mask.shape[1], xs.max() + pad + 1), min(mask.shape[0], ys.max() + pad + 1)
    crop = mask[y0:y1, x0:x1]
    area = float(crop.sum())
    shift = np.array([x0, y0], np.float32)
    buf = np.zeros(crop.shape, np.uint8)

    def iou(shape, xy, yaw, size) -> float:
        if min(size) <= 0.003 or size[2] > 0.25 or max(size[:2]) > 0.4:
            return 0.0
        poly = silhouette(cam, shape, xy, yaw, size, table_z) - shift
        buf[:] = 0
        cv2.fillConvexPoly(buf, np.round(poly).astype(np.int32), 1)
        inter = float((buf.astype(bool) & crop).sum())
        return inter / (area + float(buf.sum()) - inter + 1e-9)

    # Initial guess: the mask pushed down onto the table is the footprint smeared away from the camera.
    # Every boundary pixel (not just polygon corners): a straight edge needs samples along it too.
    cnt = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    ground = cam.to_plane(cnt.reshape(-1, 2), table_z)[:, :2].astype(np.float32)
    (gcx, gcy), (gw, gh), gang = cv2.minAreaRect(ground)
    cam_xy, cam_h = cam.center[:2], cam.center[2] - table_z
    view = np.array([gcx, gcy]) - cam_xy
    dist = np.linalg.norm(view)
    view = view / (dist + 1e-9)
    yaw0 = np.deg2rad(gang)
    axes = np.array([[np.cos(yaw0), np.sin(yaw0)], [-np.sin(yaw0), np.cos(yaw0)]])  # rows: rect x, rect y

    # Outline samples: the model's outline must pass through them.
    step = max(1, len(cnt) // 120)
    samples = [(float(u - x0), float(v - y0)) for u, v in cnt.reshape(-1, 2)[::step]]
    if len(samples) < 8:
        raise ValueError("mask too small to fit a shape")

    best = None
    shapes = [shape_hint] if shape_hint in ("box", "cylinder") else ["box", "cylinder"]
    for shape in shapes:
        for h0 in (0.012, 0.03, 0.055, 0.09):
            smear = h0 * dist / max(cam_h - h0, 0.05)
            c0 = np.array([gcx, gcy]) - view * smear / 2
            lx0 = max(0.01, gw - smear * abs(axes[0] @ view))
            ly0 = max(0.01, gh - smear * abs(axes[1] @ view))
            if shape == "box":
                x_init = np.array([c0[0], c0[1], yaw0, lx0, ly0, h0])
                scale = np.array([0.01, 0.01, 0.2, 0.01, 0.01, 0.01])
                unpack = lambda p: (p[:2], p[2], [abs(p[3]), abs(p[4]), abs(p[5])])
            else:
                d0 = max(0.01, min(lx0, ly0))
                x_init = np.array([c0[0], c0[1], d0, h0])
                scale = np.array([0.01, 0.01, 0.01, 0.01])
                unpack = lambda p: (p[:2], 0.0, [abs(p[2]), abs(p[2]), abs(p[3])])

            def residuals(z, shape=shape, unpack=unpack, x_init=x_init, scale=scale):
                xy, yaw, size = unpack(x_init + z * scale)
                if min(size) <= 0.003 or size[2] > 0.25 or max(size[:2]) > 0.4:
                    return np.full(len(samples), 50.0)
                poly = (silhouette(cam, shape, xy, yaw, size, table_z) - shift).astype(np.float32)
                return np.array([cv2.pointPolygonTest(poly, pt, True) for pt in samples])

            # Signed outline distances are smooth in the parameters; IoU is not.
            def jac(z, f=residuals):  # own finite differences: 0.3 mm / 0.3 deg steps, large enough for a pixel outline
                h = 0.03
                return np.stack([(f(z + h * e) - f(z - h * e)) / (2 * h) for e in np.eye(len(z))], axis=1)

            res = least_squares(residuals, np.zeros(len(x_init)), jac=jac, method="lm", max_nfev=60)
            xy, yaw, size = unpack(x_init + res.x * scale)
            score = iou(shape, xy, yaw, size)
            # A cylinder has fewer parameters: prefer it when it explains the mask about as well.
            rank = score + (0.012 if shape == "cylinder" else 0.0)
            if best is None or rank > best[0]:
                best = (rank, shape, [float(v) for v in xy], float(yaw), [float(v) for v in size], float(score))
            if score > 0.985:
                break
    _, shape, xy, yaw, size, score = best
    if shape == "box":
        yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
    return shape, xy, float(yaw), size, score


def fit_known_size(mask: np.ndarray, cam: Camera, table_z: float, shape: str, size, xy0, yaw0: float = 0.0) -> tuple[list[float], float, float]:
    """Pose (xy, yaw) of an object whose shape and size are already known (a reconstructed mesh's proxy),
    from its mask. Only the position, and the yaw of a box, are fitted. Returns (xy, yaw, IoU)."""
    cnt = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    step = max(1, len(cnt) // 120)
    samples = [(float(u), float(v)) for u, v in cnt.reshape(-1, 2)[::step]]
    area = float(mask.sum())
    buf = np.zeros(mask.shape, np.uint8)
    n = 3 if shape == "box" else 2
    scale = np.array([0.01, 0.01, 0.2])[:n]  # 1 cm, 0.2 rad per unit

    def outline(p):
        return silhouette(cam, shape, p[:2], p[2] if n == 3 else 0.0, size, table_z).astype(np.float32)

    best = None
    for start_yaw in ([yaw0 + k * np.pi / 8 for k in range(4)] if n == 3 else [0.0]):
        p0 = np.r_[xy0, start_yaw][:n]

        def residuals(z, p0=p0):  # signed distance of each mask outline sample to the model outline
            pl = outline(p0 + z * scale)
            return np.array([cv2.pointPolygonTest(pl, pt, True) for pt in samples])

        jac = lambda z, f=residuals: np.stack([(f(z + 0.03 * e) - f(z - 0.03 * e)) / 0.06 for e in np.eye(n)], axis=1)
        r = least_squares(residuals, np.zeros(n), jac=jac, method="lm", max_nfev=80)
        p = p0 + r.x * scale
        buf[:] = 0
        cv2.fillConvexPoly(buf, np.round(outline(p)).astype(np.int32), 1)
        inter = float((buf.astype(bool) & mask).sum())
        iou = inter / (area + float(buf.sum()) - inter + 1e-9)
        if best is None or iou > best[2]:
            best = ([float(p[0]), float(p[1])], float(p[2]) if n == 3 else 0.0, float(iou))
    xy, yaw, iou = best
    if n == 3:  # a square footprint repeats every 90 deg, a rectangle every 180
        period = np.pi / 2 if abs(size[0] - size[1]) < 0.02 * max(size[:2]) else np.pi
        yaw = (yaw + period / 2) % period - period / 2
    return xy, yaw, iou


def measured_rgb(image_bgr: np.ndarray, mask: np.ndarray) -> list[float]:
    """Colour of a region as RGB in 0..1: median of its brighter half (the lit faces, not the shaded ones)."""
    px = image_bgr[mask].astype(np.float32)
    lum = px.sum(axis=1)
    lit = px[lum >= np.median(lum)]
    return [float(v) / 255 for v in np.median(lit, axis=0)[::-1]]


def detections_to_objects(dets: list[Detection], cam: Camera, table_z: float, workspace: dict | None = None,
                          image_bgr: np.ndarray | None = None) -> list[ObjectSpec]:
    objs: list[ObjectSpec] = []
    used: dict[str, int] = {}
    for d in dets:
        try:
            shape, xy, yaw, size, score = fit_primitive(d.mask, cam, table_z, d.shape_hint)
        except ValueError:
            continue
        if workspace is not None:
            (x0, x1), (y0, y1) = workspace["x"], workspace["y"]
            if not (x0 - 0.02 <= xy[0] <= x1 + 0.02 and y0 - 0.02 <= xy[1] <= y1 + 0.02):
                continue
        kind = d.kind_hint or "block"
        if d.label:  # the detector already named it
            base = "".join(ch if ch.isalnum() else "_" for ch in d.label).strip("_") or "object"
        else:
            base = f"{d.color}_{'cylinder' if shape == 'cylinder' else 'block'}" if kind == "block" else f"{d.color}_{kind}"
        used[base] = used.get(base, 0) + 1
        name = base if used[base] == 1 else f"{base}_{used[base]}"
        objs.append(ObjectSpec(
            name=name, shape=shape, xy=xy, yaw=yaw, size=size, kind=kind, color=d.color,
            rgba=[*measured_rgb(image_bgr, d.mask), 1.0] if image_bgr is not None else COLOR_RGBA.get(d.color),
            fit_iou=round(score, 3), label=d.label,
        ))
    return objs


def draw_overlay(image_bgr: np.ndarray, cam: Camera, objects: list[ObjectSpec], table_z: float, task=None) -> np.ndarray:
    """Photo with the fitted primitives drawn on top (the quickest check of the reconstruction)."""
    out = image_bgr.copy()
    for o in objects:
        verts = cam.project(primitive_vertices(o.shape, o.xy, o.yaw, o.size, table_z))
        n = len(verts) // 2
        col = (0, 255, 255)
        if task is not None:
            col = (0, 255, 0) if o.name == task.pick else (255, 128, 0) if o.name == task.target else (200, 200, 200)
        for ring in (verts[:n], verts[n:]):
            cv2.polylines(out, [np.round(ring).astype(np.int32)], True, col, 2, cv2.LINE_AA)
        for i in range(0, n, max(1, n // 4)):
            cv2.line(out, tuple(np.round(verts[i]).astype(int)), tuple(np.round(verts[n + i]).astype(int)), col, 1, cv2.LINE_AA)
        u, v = np.round(verts[n:].mean(axis=0)).astype(int)
        cv2.putText(out, o.name, (int(u) - 30, int(verts[n:, 1].min()) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, o.name, (int(u) - 30, int(verts[n:, 1].min()) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    if task is not None and task.target_xy is not None and task.relation == "at":
        u, v = np.round(cam.project(np.array([[*task.target_xy, table_z]]))[0]).astype(int)
        cv2.drawMarker(out, (int(u), int(v)), (255, 128, 0), cv2.MARKER_CROSS, 18, 2)
    return out
