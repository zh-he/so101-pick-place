"""Pinhole camera + single-photo calibration from points on the table plane.

World frame = robot base frame: x forward, y left, z up. The table top is z = table_z.
Camera convention is OpenCV's: x right, y down, z forward, Xc = R @ Xw + t.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Camera:
    K: np.ndarray  # 3x3 intrinsics (pixels)
    R: np.ndarray  # 3x3 world -> camera
    t: np.ndarray  # (3,)
    width: int
    height: int

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t

    def project(self, pts_world: np.ndarray) -> np.ndarray:
        """(N,3) world points -> (N,2) pixels."""
        p = np.atleast_2d(np.asarray(pts_world, float)) @ self.R.T + self.t
        uv = p @ self.K.T
        return uv[:, :2] / uv[:, 2:3]

    def depth(self, pts_world: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(pts_world) @ self.R.T + self.t)[:, 2]

    def to_plane(self, uv: np.ndarray, z: float = 0.0) -> np.ndarray:
        """Back-project (N,2) pixels onto the horizontal plane at height z -> (N,3)."""
        uv = np.atleast_2d(np.asarray(uv, float))
        rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(self.K).T @ self.R  # world dirs
        c = self.center
        s = (z - c[2]) / rays[:, 2]
        return c + s[:, None] * rays

    def scaled(self, s: float) -> "Camera":
        K = self.K.copy()
        K[:2] *= s
        return Camera(K, self.R.copy(), self.t.copy(), int(round(self.width * s)), int(round(self.height * s)))

    # --- MuJoCo: camera looks along -z with +y up, so flip y and z of the OpenCV frame.
    def mujoco_pos_quat(self) -> tuple[np.ndarray, np.ndarray]:
        import mujoco

        R_wc = self.R.T @ np.diag([1.0, -1.0, -1.0])
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R_wc.flatten())
        return self.center, quat

    def mujoco_attrs(self) -> dict[str, str]:
        """MJCF <camera> attributes that reproduce this camera exactly.

        The principalpixel convention was measured against the renderer
        (tests/test_units.py): cx = W/2 - px, cy = H/2 - py, and rendered pixel i
        is centred at i + 0.5 where OpenCV centres it at i.
        """
        pos, quat = self.mujoco_pos_quat()
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        return {
            "pos": " ".join(f"{v:.6f}" for v in pos),
            "quat": " ".join(f"{v:.8f}" for v in quat),
            "resolution": f"{self.width} {self.height}",
            "focalpixel": f"{fx:.4f} {fy:.4f}",
            "principalpixel": f"{self.width / 2 - cx - 0.5:.4f} {self.height / 2 - cy - 0.5:.4f}",
            "sensorsize": f"{self.width * 1e-5:.6f} {self.height * 1e-5:.6f}",
        }

    def to_dict(self) -> dict:
        return {
            "K": self.K.tolist(),
            "R": self.R.tolist(),
            "t": self.t.tolist(),
            "width": self.width,
            "height": self.height,
        }

    @staticmethod
    def from_dict(d: dict) -> "Camera":
        return Camera(np.array(d["K"], float), np.array(d["R"], float), np.array(d["t"], float), d["width"], d["height"])


# ----------------------------------------------------------------------------
# Markers
# ----------------------------------------------------------------------------

def aruco_dict(name: str = "DICT_4X4_50"):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def detect_markers(image_bgr: np.ndarray, dict_name: str = "DICT_4X4_50") -> dict[int, np.ndarray]:
    """Return {marker id: (4,2) corners}, corners ordered TL, TR, BR, BL of the marker image."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(aruco_dict(dict_name), params)
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).astype(float) for i, c in zip(ids.flatten(), corners)}


def marker_corners_world(center_xy, yaw_deg: float, size: float, z: float = 0.0) -> np.ndarray:
    """World corners (TL, TR, BR, BL) of a marker lying flat, printed side up.

    Marker frame: image-right is +X, image-up is +Y. `yaw_deg` rotates it about world z.
    """
    h = size / 2
    local = np.array([[-h, h], [h, h], [h, -h], [-h, -h]])
    a = np.deg2rad(yaw_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    xy = local @ rot.T + np.asarray(center_xy, float)
    return np.c_[xy, np.full(4, z)]


# ----------------------------------------------------------------------------
# Calibration from one photo
# ----------------------------------------------------------------------------

@dataclass
class CalibResult:
    camera: Camera
    rms_px: float
    focal_source: str  # "given" | "estimated" | "default"
    n_points: int


def _focal_from_homography(H: np.ndarray, cx: float, cy: float, extent: float) -> float | None:
    """Zhang's two constraints for square pixels and a known principal point.

    Returns None when the view is (near) fronto-parallel: then focal length and
    camera height trade off and the plane alone cannot separate them.
    `extent` is the size of the calibration pattern in metres.
    """
    H = H / H[2, 2]
    T = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
    h1, h2 = (T @ H)[:, 0], (T @ H)[:, 1]
    # Relative depth change across the pattern; below ~4 % the perspective signal is noise.
    if np.hypot(h1[2], h2[2]) * extent < 0.04:
        return None
    num = [-(h1[0] * h2[0] + h1[1] * h2[1]), (h1[0] ** 2 + h1[1] ** 2) - (h2[0] ** 2 + h2[1] ** 2)]
    den = [h1[2] * h2[2], h2[2] ** 2 - h1[2] ** 2]
    # Each constraint reads f^2 * den = num. Solve both in least squares.
    den_a, num_a = np.array(den), np.array(num)
    f2 = float(den_a @ num_a / (den_a @ den_a))
    if not np.isfinite(f2) or f2 <= 0:
        return None
    return float(np.sqrt(f2))


def calibrate_from_plane(
    world_pts: np.ndarray,
    image_pts: np.ndarray,
    image_size: tuple[int, int],
    K: np.ndarray | None = None,
    default_hfov_deg: float = 65.0,
) -> CalibResult:
    """Camera pose (and focal length when K is not given) from >= 4 coplanar points.

    world_pts: (N,3), all on the table plane. image_pts: (N,2). image_size: (width, height).
    """
    world_pts = np.asarray(world_pts, np.float64)
    image_pts = np.asarray(image_pts, np.float64)
    if len(world_pts) < 4:
        raise ValueError("Need at least 4 table points (one ArUco marker gives 4).")
    w, h = image_size
    source = "given"
    if K is None:
        cx, cy = w / 2, h / 2
        H, _ = cv2.findHomography(world_pts[:, :2], image_pts)
        extent = float(np.linalg.norm(np.ptp(world_pts[:, :2], axis=0)))
        f = _focal_from_homography(H, cx, cy, extent) if H is not None else None
        f_default = (w / 2) / np.tan(np.deg2rad(default_hfov_deg) / 2)
        # Reject absurd values (roughly 15..120 degrees of horizontal field of view).
        if f is None or not (0.29 * w < f < 3.8 * w):
            f, source = f_default, "default"
        else:
            source = "estimated"
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    K = np.asarray(K, np.float64)

    ok, rvec, tvec = cv2.solvePnP(world_pts, image_pts, K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise RuntimeError("solvePnP failed")
    # IPPE returns the better of the two planar solutions; make sure the camera is above the table.
    R = cv2.Rodrigues(rvec)[0]
    if (-R.T @ tvec.ravel())[2] < world_pts[:, 2].mean():
        _, rvecs, tvecs, _ = cv2.solvePnPGeneric(world_pts, image_pts, K, None, flags=cv2.SOLVEPNP_IPPE)
        for rv, tv in zip(rvecs, tvecs):
            if (-cv2.Rodrigues(rv)[0].T @ tv.ravel())[2] > world_pts[:, 2].mean():
                rvec, tvec = rv, tv
                break

    if source == "estimated" and len(world_pts) >= 8:
        # Jointly polish focal length and pose (square pixels, centred principal point, no distortion).
        flags = (
            cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
            | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3
        )
        try:
            _, K2, _, rvecs, tvecs = cv2.calibrateCamera(
                [world_pts.astype(np.float32)], [image_pts.astype(np.float32)], (w, h), K.copy(), None, flags=flags
            )
            if 0.29 * w < K2[0, 0] < 3.8 * w and (-cv2.Rodrigues(rvecs[0])[0].T @ tvecs[0].ravel())[2] > 0:
                K, rvec, tvec = K2, rvecs[0], tvecs[0]
        except cv2.error:
            pass
    rvec, tvec = cv2.solvePnPRefineLM(world_pts, image_pts, K, None, rvec, tvec)

    cam = Camera(K, cv2.Rodrigues(rvec)[0], np.asarray(tvec, float).ravel(), w, h)
    rms = float(np.sqrt(np.mean(np.sum((cam.project(world_pts) - image_pts) ** 2, axis=1))))
    return CalibResult(cam, rms, source, len(world_pts))


def calibrate_from_markers(
    image_bgr: np.ndarray,
    markers: dict[int, dict],
    table_z: float = 0.0,
    K: np.ndarray | None = None,
    dict_name: str = "DICT_4X4_50",
    default_hfov_deg: float = 65.0,
) -> tuple[CalibResult, dict[int, np.ndarray]]:
    """markers: {id: {"center": [x, y], "yaw_deg": float, "size": metres}} in the robot base frame."""
    found = detect_markers(image_bgr, dict_name)
    world, image = [], []
    for mid, corners in found.items():
        if mid in markers:
            m = markers[mid]
            world.append(marker_corners_world(m["center"], m.get("yaw_deg", 0.0), m["size"], table_z))
            image.append(corners)
    if not world:
        raise RuntimeError(
            f"No known ArUco marker found in the photo (saw ids {sorted(found)}, expected {sorted(markers)})."
        )
    h, w = image_bgr.shape[:2]
    res = calibrate_from_plane(np.vstack(world), np.vstack(image), (w, h), K, default_hfov_deg)
    return res, found


# ----------------------------------------------------------------------------
# Intrinsics from a ChArUco board held at several angles (as Real2Worlds2Real's measurement camera)
# ----------------------------------------------------------------------------

# Fits on A4 landscape. Its own dictionary, so it is never confused with the table sheet's markers.
CHARUCO = {"squares": [7, 5], "square_mm": 38.0, "marker_mm": 28.0, "dict": "DICT_5X5_100"}


def charuco_board(spec: dict | None = None):
    s = {**CHARUCO, **(spec or {})}
    return cv2.aruco.CharucoBoard(tuple(s["squares"]), s["square_mm"] / 1000, s["marker_mm"] / 1000, aruco_dict(s["dict"]))


def render_charuco(spec: dict | None = None, px_per_mm: float = 10.0, margin_mm: float = 8.0) -> np.ndarray:
    """The board as a printable image (grey levels), with a white margin."""
    s = {**CHARUCO, **(spec or {})}
    w_mm, h_mm = s["squares"][0] * s["square_mm"], s["squares"][1] * s["square_mm"]
    m = int(round(margin_mm * px_per_mm))
    img = charuco_board(s).generateImage((int(round(w_mm * px_per_mm)) + 2 * m, int(round(h_mm * px_per_mm)) + 2 * m), marginSize=m)
    return img


def calibrate_intrinsics(images_bgr: list[np.ndarray], spec: dict | None = None, min_corners: int = 8) -> dict:
    """K and distortion (k1, k2) from photos of the ChArUco board at different angles and distances.

    Needs views where the board is clearly tilted (30-45 deg): a board seen face-on cannot separate the
    focal length from its distance, which is exactly what a single top-down sheet photo cannot do either.
    """
    board = charuco_board(spec)
    det = cv2.aruco.CharucoDetector(board)
    objs, imgs, used = [], [], []
    size = None
    for i, img in enumerate(images_bgr):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        size = gray.shape[::-1]
        ch_corners, ch_ids, _, _ = det.detectBoard(gray)
        if ch_ids is None or len(ch_ids) < min_corners:
            continue
        o, p = board.matchImagePoints(ch_corners, ch_ids)
        if o is None or len(o) < min_corners:
            continue
        objs.append(o.astype(np.float32))
        imgs.append(p.astype(np.float32))
        used.append(i)
    if len(objs) < 5:
        raise RuntimeError(f"only {len(objs)} usable board views (need >= 5 with >= {min_corners} corners each)")
    flags = cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3
    rms, K, dist, rvecs, _ = cv2.calibrateCamera(objs, imgs, size, None, None, flags=flags)
    tilts = []
    for r in rvecs:
        R = cv2.Rodrigues(r)[0]
        tilts.append(float(np.degrees(np.arccos(np.clip(abs(R[2, 2]), -1, 1)))))
    return {"K": K.tolist(), "dist": dist.ravel().tolist(), "size": list(size), "rms_px": float(rms), "views_used": used,
            "views_total": len(images_bgr), "board_tilt_deg": [round(t, 1) for t in tilts]}
