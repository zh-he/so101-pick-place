"""The real SO-101 pick-and-place station, as the twin sees it. Shared by the scripts that build the
per-episode twins, preview them and generate data.

What comes from where
  cameras          user's calibration of 2026-12-13 (so101cal.py)
  wrist_roll       real angle (URDF zero) = LeRobot reading - 90 deg. Found on 2026-12-13: with 0 the twin's jaws
                   open across the wrist image's vertical, the real ones across its horizontal; with -90 the jaws,
                   their shapes and the camera board's side all match (twin_check/). The hand-eye absorbs the same
                   90 deg, so the camera's world pose is unaffected; the camera is re-attached accordingly here.
  table height     top of the mouse pad, z = -0.0506 m in the frame the cameras were calibrated in (+-5 mm; triangulated pad
                   features; the pad measures 413 mm there against the 415 mm the user measured). In the robot's own frame
                   (after the kinematic correction below) the pad is about 20 mm under the base origin.
  objects          Real2Worlds2Real object run (block, pen_holder), imported with r2s2r.meshes.import_r2w2r
  start pose       median first frame of the 50 real demos
"""
from __future__ import annotations

import os
import sys

import mujoco
import json
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import so101cal as C

TABLE_Z = -0.0506
ROLL_OFFSET_DEG = -90.0          # sim (URDF) wrist_roll = LeRobot reading + this
TOP, WRIST = "observation.images.top", "observation.images.wrist"
TASK = "pick up the object and put it in the storage box"   # the sentence the real dataset (…_trimstart_en) uses
GRIPPER = {"real_closed": 2.1186439990997314, "real_open": 100.0, "sim_closed": -0.1745, "sim_open": 1.4878033812497273}
# median first frame of the real demos (LeRobot units): shoulder_pan .. wrist_roll, gripper
START_READING = [-15.1, -76.0, 95.0, 62.0, -18.0, 2.1]


# Kinematic correction fitted on the real recordings (pnp_wrist.py + fit_joint.py; numbers and quality in kinematic_correction.json).
# The calibrated chain (readings -> FK -> hand-eye) put the wrist camera ~25 px away from where the wrist images show it and the
# gripper ~3 cm away from the block it had just grasped. With the correction: ~8.5 px and ~1 cm (held-out episodes).
# The cameras, the table picture and the objects stay in the calibrated frame ("scene frame"); the robot base sits at ROBOT_POSE
# in it, reading = true angle + JOINT_ZERO_DEG, and the wrist camera sits at T_MOUNT @ HANDEYE_CORRECTION on the gripper frame.
# The cause is not known (joint zeros, sag, or the camera calibration having absorbed them): an empirical fit near the task's poses.
_CORR = json.loads((Path(__file__).parent / "kinematic_correction.json").read_text())
JOINT_ZERO_DEG = _CORR["joint_zero_deg"]
ROBOT_POSE = _CORR["robot_pose"]
HANDEYE_CORRECTION = np.array(_CORR["handeye_correction"])


def robot_cfg(corrected: bool = True) -> dict:
    """r2s2r.robot.Units config: reading = sign * sim_deg + offset."""
    off = [(JOINT_ZERO_DEG[i] if corrected else 0.0) + (-ROLL_OFFSET_DEG if i == 4 else 0.0) for i in range(5)]
    return {"joint_sign": [1, 1, 1, 1, 1], "joint_offset_deg": off, "gripper": GRIPPER}


def top_camera():
    from r2s2r.camera import Camera
    Tcb = np.linalg.inv(C.T_BASE_TOPCAM)
    return Camera(C.K_TOP.copy(), Tcb[:3, :3].copy(), Tcb[:3, 3].copy(), C.SIZE[0], C.SIZE[1])


def wrist_camera(xml_path: str) -> dict:
    """Calibrated wrist camera as build_mjcf's `wrist_camera`: pose of the MuJoCo camera frame in the gripper body."""
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)                                   # q = 0
    b = m.body("camera_mount").id
    Twb = np.eye(4); Twb[:3, :3] = d.xmat[b].reshape(3, 3); Twb[:3, 3] = d.xpos[b]
    T = np.linalg.inv(Twb) @ C.fk(np.zeros(5)) @ C.T_MOUNT_WRISTCAM @ HANDEYE_CORRECTION   # OpenCV camera in the body, readings as they are
    a = np.radians(ROLL_OFFSET_DEG)
    Rz = np.eye(4); Rz[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    T = np.linalg.inv(Rz) @ T @ C.T_CV_GL                     # body turned by the roll offset; then OpenCV -> MuJoCo camera axes
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.ascontiguousarray(T[:3, :3]).flatten())
    return {"K": C.K_WRIST.tolist(), "size": list(C.SIZE), "pos": T[:3, 3].tolist(), "quat": q.tolist()}


def app_cfg(start_reading=None) -> dict:
    """What datagen.generate needs besides the scene: units, start pose, workspace, planner settings.
    start_reading: the six joint readings the episodes start from (default START_READING); the real recordings
    start with the gripper closed and end right after the release."""
    from r2s2r.robot import Units
    u = Units(robot_cfg())
    home = u.from_lerobot(np.asarray(START_READING if start_reading is None else start_reading, float))
    return {"robot": robot_cfg(), "home_deg": np.rad2deg(home[:5]).tolist(), "home_gripper_rad": float(home[5]), "home_jitter_deg": 2.0,
            "robot_type": "so_follower", "vcodec": "h264",   # as the real recordings (h264, g 2, crf 30): one merged dataset, same compression look
            "workspace": {"x": [0.10, 0.46], "y": [-0.10, 0.42]},
            # wrist roll: the real grasps use readings -26..-9 deg (sim = reading + ROLL_OFFSET_DEG); the mirrored grasp is never demonstrated
            # as the real demonstrations do it (station/real_style.json): tilted grasp 48 +- 7 deg, wrist roll readings -26..-9 deg
            # (sim = reading + ROLL_OFFSET_DEG; the mirrored grasp is never demonstrated), release ~3 cm above the holder's rim at ~70 deg
            "planner": {"v_max": 1.0, "roll_range": [float(np.deg2rad(-45 + ROLL_OFFSET_DEG)), float(np.deg2rad(25 + ROLL_OFFSET_DEG))],
                        "top_down": False, "tilt_pitch_sample": [48.0, 7.0, 36.0, 62.0], "release_above_rim": True, "drop": 0.025,
                        "carry_margin": 0.045, "place_pitches_deg": [70, 60, 80, 50, 40, 30], "hold_close": 1.0, "hold_open": 0.8, "grasp_ang_tol_deg": 9.0,
                        "grasp_roll_sample": [14.0, 5.0, 3.0, 26.0]}}   # real: wrist roll reading -16 +- 4, jaw axis 14 deg off level


def gen_config(xml_path: str, sheet: dict | None):
    from r2s2r.datagen import GenConfig
    return GenConfig(width=640, front_key=TOP, wrist=True, wrist_width=640, wrist_height=480, wrist_camera=wrist_camera(xml_path),
                     hide_camera_mount=True, record_until="open", robot_pose=ROBOT_POSE, sky_rgb=(0.30, 0.32, 0.33), sheet=sheet, p_sheet=1.0 if sheet else 0.0, p_real_background=0.0,
                     # the twin is of this very desk: keep the randomisation near what the real recordings span
                     pick_range=0.04, target_range=0.02, size_rel=0.03, cam_pos_sigma=0.004, cam_rot_sigma_deg=0.6, focal_rel=0.01,
                     wrist_pos_sigma=0.004, wrist_rot_sigma_deg=1.5, max_distractors=0, color_jitter=0.05,
                     # one desk, one lamp: little colour variation; the absolute kinematics are only known to about 1 cm / 1 deg
                     brightness=0.06, tint=0.03, light_color=0.08, joint_sigma_deg=0.6)
