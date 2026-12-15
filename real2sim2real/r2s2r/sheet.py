"""Printable ArUco sheet that ties the photo to the robot base frame.

Sheet frame: origin at the paper centre, +X to the right and +Y up when you read
the sheet. Lay it flat on the table; `center` and `yaw_deg` say where that frame
sits in the robot base frame. With the default yaw of -90 deg the bottom edge of
the sheet faces the robot and the sheet's "up" points away from it (+x).
"""

from __future__ import annotations

import cv2
import numpy as np

from .camera import aruco_dict

# Text and ruler are printed light so that colour segmentation does not take them for objects.
INK = 205
PAPER_MM = {"A4": (297.0, 210.0), "A3": (420.0, 297.0), "LETTER": (279.4, 215.9)}  # landscape


def sheet_layout(paper: str = "A4", marker_mm: float = 40.0, margin_mm: float = 12.0) -> dict:
    """Marker centres in the sheet frame (metres). ids: 0 top-left, 1 top-right, 2 bottom-right, 3 bottom-left."""
    w, h = PAPER_MM[paper.upper()]
    cx, cy = w / 2 - margin_mm - marker_mm / 2, h / 2 - margin_mm - marker_mm / 2
    centres = {0: (-cx, cy), 1: (cx, cy), 2: (cx, -cy), 3: (-cx, -cy)}
    return {
        "size": [w / 1000, h / 1000],
        "marker_size": marker_mm / 1000,
        "markers": {i: [x / 1000, y / 1000] for i, (x, y) in centres.items()},
    }


def render_sheet(paper: str = "A4", marker_mm: float = 40.0, margin_mm: float = 12.0, dict_name: str = "DICT_4X4_50", px_per_mm: float = 10.0) -> np.ndarray:
    """Greyscale image of the sheet, to print at 100 % scale (no 'fit to page')."""
    lay = sheet_layout(paper, marker_mm, margin_mm)
    w_mm, h_mm = PAPER_MM[paper.upper()]
    W, H = int(round(w_mm * px_per_mm)), int(round(h_mm * px_per_mm))
    img = np.full((H, W), 255, np.uint8)
    side = int(round(marker_mm * px_per_mm))
    d = aruco_dict(dict_name)
    for mid, (x, y) in lay["markers"].items():
        marker = cv2.aruco.generateImageMarker(d, int(mid), side)
        u = int(round((x * 1000 + w_mm / 2) * px_per_mm - side / 2))
        v = int(round((h_mm / 2 - y * 1000) * px_per_mm - side / 2))
        img[v : v + side, u : u + side] = marker
    s = px_per_mm / 10
    cv2.putText(img, f"SO-101 r2s2r | {paper} | marker {marker_mm:.0f} mm | print at 100%", (int(W * 0.30), int(H - 30 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, INK, max(1, int(2 * s)), cv2.LINE_AA)
    cv2.putText(img, "v  ROBOT ON THIS SIDE  v", (int(W * 0.36), int(H - 70 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0 * s, INK, max(1, int(2 * s)), cv2.LINE_AA)
    # 100 mm ruler to check the print scale.
    x0, y0 = int(W / 2 - 50 * px_per_mm), int(40 * s)
    cv2.line(img, (x0, y0), (x0 + int(100 * px_per_mm), y0), INK, max(1, int(2 * s)))
    for k in (0, 100):
        cv2.line(img, (x0 + int(k * px_per_mm), y0 - int(8 * s)), (x0 + int(k * px_per_mm), y0 + int(8 * s)), INK, max(1, int(2 * s)))
    cv2.putText(img, "100 mm", (x0 + int(40 * px_per_mm), y0 + int(32 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, INK, max(1, int(2 * s)), cv2.LINE_AA)
    return img


def markers_in_base(sheet_cfg: dict) -> dict[int, dict]:
    """Marker poses in the robot base frame for a sheet config
    {paper, marker_mm, margin_mm, center: [x, y], yaw_deg}."""
    lay = sheet_layout(sheet_cfg.get("paper", "A4"), sheet_cfg.get("marker_mm", 40.0), sheet_cfg.get("margin_mm", 12.0))
    yaw = float(sheet_cfg.get("yaw_deg", -90.0))
    a = np.deg2rad(yaw)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = np.asarray(sheet_cfg.get("center", [0.27, 0.0]), float)
    return {
        int(i): {"center": (rot @ np.asarray(p) + c).tolist(), "yaw_deg": yaw, "size": lay["marker_size"]}
        for i, p in lay["markers"].items()
    }


def sheet_outline_in_base(sheet_cfg: dict) -> np.ndarray:
    """(4,2) corners of the paper in the base frame."""
    w, h = sheet_layout(sheet_cfg.get("paper", "A4"))["size"]
    a = np.deg2rad(float(sheet_cfg.get("yaw_deg", -90.0)))
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    local = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    return local @ rot.T + np.asarray(sheet_cfg.get("center", [0.27, 0.0]), float)
