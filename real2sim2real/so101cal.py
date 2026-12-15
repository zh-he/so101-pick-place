"""SO-101 camera calibration from the SO-101 rig (2026-12-13,
so101_new_calib.urdf), plus the forward kinematics it was calibrated with.

Conventions (from the hand-over): metres, radians, OpenCV cameras (+x right, +y down, +z forward),
T_A_B maps points from B to A.  base = base_link, eef = gripper_frame_link.

Not established by the calibration (said in the hand-over):
  - z = 0 of base_link is not the table top; the table height has to be found separately;
  - 4.46 mm (median) / 8.78 mm (max) is top-vs-wrist 3D consistency, not absolute end-effector accuracy.
"""
import json

import cv2
import numpy as np

SIZE = (640, 480)

K_TOP = np.array([[483.234904249, 0.0, 308.435207536], [0.0, 482.842950753, 276.706887845], [0.0, 0.0, 1.0]])
D_TOP = np.array([0.053925231774, 0.100645216632, -0.000052676573, 0.002459218742, -0.288924918936])  # k1 k2 p1 p2 k3
T_BASE_TOPCAM = np.array([
    [-0.167187727, 0.971966545, 0.165315759, 0.120099761],
    [0.983709448, 0.175685191, -0.038084579, 0.259525699],
    [-0.066060467, 0.156255400, -0.985505081, 0.534920759],
    [0.0, 0.0, 0.0, 1.0]])

K_WRIST = np.array([[482.313153382, 0.0, 327.000191034], [0.0, 482.142300155, 258.019439164], [0.0, 0.0, 1.0]])
D_WRIST = np.array([0.062263099583, 0.056451935577, -0.001387274756, 0.000006604754, -0.238837209152])
T_MOUNT_WRISTCAM = np.array([  # wrist camera -> gripper_frame_link
    [-0.163593875, 0.915082304, 0.368593843, -0.071506629],
    [-0.986445427, -0.156560894, -0.049133555, 0.006488200],
    [0.012746135, -0.371635660, 0.928291157, -0.089718354],
    [0.0, 0.0, 0.0, 1.0]])

# joint origins of so101_new_calib.urdf: (xyz m, rpy rad). Joints 1..5 turn about local z; the 6th is the
# fixed gripper_frame_link.
ORIGINS = [
    ((0.0388353, 0, 0.0624), (3.14159, 0, -3.14159)),
    ((-0.0303992, -0.0182778, -0.0542), (-1.5708, -1.5708, 0)),
    ((-0.11257, -0.028, 0), (0, 0, 1.5708)),
    ((-0.1349, 0.0052, 0), (0, 0, -1.5708)),
    ((0, -0.0611, 0.0181), (1.5708, 0.0486795, 3.14159)),
    ((-0.0079, -0.000218121, -0.0981274), (0, 3.14159, 0)),
]
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
T_CV_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx  # URDF fixed-axis roll, pitch, yaw


def _T(xyz, rpy):
    T = np.eye(4)
    T[:3, :3] = _rpy(*rpy)
    T[:3, 3] = xyz
    return T


def _rz(q):
    T = np.eye(4)
    c, s = np.cos(q), np.sin(q)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def fk(q_rad, all_frames=False):
    """base_link -> gripper_frame_link for the five arm joint angles (rad, URDF zero)."""
    T = np.eye(4)
    frames = []
    for i in range(5):
        T = T @ _T(*ORIGINS[i]) @ _rz(q_rad[i])
        frames.append(T.copy())
    T = T @ _T(*ORIGINS[5])
    frames.append(T.copy())
    return frames if all_frames else T


def q_from_lerobot(state, sign=(1, 1, 1, 1, 1), offset_deg=(0, 0, 0, 0, 0)):
    """LeRobot so_follower degrees -> URDF radians. Identity mapping unless told otherwise."""
    s = np.asarray(state, float)[:5]
    return np.deg2rad((s - np.asarray(offset_deg, float)) * np.asarray(sign, float))


def T_base_cam(camera, state=None, **kw):
    """Camera pose in base_link (OpenCV camera frame). camera: 'top' | 'wrist'."""
    if camera == "top":
        return T_BASE_TOPCAM
    return fk(q_from_lerobot(state, **kw)) @ T_MOUNT_WRISTCAM


def intrinsics(camera):
    return (K_TOP, D_TOP) if camera == "top" else (K_WRIST, D_WRIST)


def project(camera, pts_base, state=None, **kw):
    """Base-frame points -> pixels of the raw (distorted) image."""
    K, D = intrinsics(camera)
    Tcb = np.linalg.inv(T_base_cam(camera, state, **kw))
    pc = (Tcb[:3, :3] @ np.asarray(pts_base, float).reshape(-1, 3).T).T + Tcb[:3, 3]
    uv, _ = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
    return uv.reshape(-1, 2), pc[:, 2]


def ray(camera, uv, state=None, **kw):
    """Raw pixel(s) -> (origin, unit direction) in base_link."""
    K, D = intrinsics(camera)
    n = cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), K, D).reshape(-1, 2)
    d = np.c_[n, np.ones(len(n))]
    T = T_base_cam(camera, state, **kw)
    d = (T[:3, :3] @ d.T).T
    return T[:3, 3], d / np.linalg.norm(d, axis=1, keepdims=True)


def undistort(camera, img):
    """Raw image -> pinhole image with the same K (zero distortion), as the simulator renders it."""
    K, D = intrinsics(camera)
    return cv2.undistort(img, K, D, None, K)


def dump(path):
    json.dump({
        "source": "user hand-over 2026-12-13 (pasted, ~9-12 significant digits); follower_v4, so101_new_calib.urdf",
        "conventions": "metres, radians, OpenCV camera frames, T_A_B maps B points into A",
        "image_size": list(SIZE),
        "top": {"K": K_TOP.tolist(), "distortion_k1k2p1p2k3": D_TOP.tolist(), "T_base_cam": T_BASE_TOPCAM.tolist()},
        "wrist": {"K": K_WRIST.tolist(), "distortion_k1k2p1p2k3": D_WRIST.tolist(),
                  "T_gripper_frame_link_cam": T_MOUNT_WRISTCAM.tolist()},
        "urdf_joint_origins_xyz_rpy": ORIGINS,
        "reported_accuracy": {"top_intrinsics_rms_px": 0.0475, "wrist_intrinsics_rms_px": 0.2022,
                              "two_camera_3d_consistency_median_mm": 4.46, "max_mm": 8.78, "angle_median_deg": 1.19},
        "not_established": ["table height (base z=0 is not the table)", "absolute end-effector accuracy"],
    }, open(path, "w"), indent=1)


if __name__ == "__main__":
    import sys
    dump(sys.argv[1])
    for n, T in (("top R", T_BASE_TOPCAM), ("wrist R", T_MOUNT_WRISTCAM)):
        R = T[:3, :3]
        print(n, "det", round(float(np.linalg.det(R)), 6), "orthogonality err", float(np.abs(R @ R.T - np.eye(3)).max()))
    print("fk(0) gripper_frame_link pos", fk(np.zeros(5))[:3, 3].round(4))
