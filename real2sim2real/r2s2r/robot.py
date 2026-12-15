"""Robot back-ends behind one small interface, and the open-loop executor.

All joint values crossing this interface are radians in the simulator's convention
(the MJCF zero pose); RealSO101 converts to and from LeRobot units.
"""

from __future__ import annotations

import time
from typing import Protocol

import numpy as np

from .scene import CONTROL_HZ, JOINTS


class Units:
    """Simulator radians <-> LeRobot SO-101 units (degrees for the arm, 0..100 % for the gripper).

    Datasets, policies and the real arm all speak LeRobot units, so synthetic data
    recorded through this class can be mixed with real recordings.
    """

    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.sign = np.asarray(cfg.get("joint_sign", [1, 1, 1, 1, 1]), float)
        self.offset_deg = np.asarray(cfg.get("joint_offset_deg", [0, 0, 0, 0, 0]), float)
        g = cfg.get("gripper", {})
        self.g_real = (float(g.get("real_closed", 0.0)), float(g.get("real_open", 100.0)))
        self.g_sim = (float(g.get("sim_closed", -0.1745)), float(g.get("sim_open", 1.7453)))

    def to_lerobot(self, q) -> np.ndarray:
        q = np.asarray(q, float)
        return np.r_[self.sign * np.rad2deg(q[:5]) + self.offset_deg, np.interp(q[5], self.g_sim, self.g_real)]

    def from_lerobot(self, v) -> np.ndarray:
        v = np.asarray(v, float)
        return np.r_[np.deg2rad((v[:5] - self.offset_deg) * self.sign), np.interp(v[5], self.g_real, self.g_sim)]


class Robot(Protocol):
    realtime: bool

    def read_joints(self) -> np.ndarray: ...
    def command(self, q: np.ndarray) -> None: ...


def execute(robot: Robot, q_traj: np.ndarray, v_approach: float = 0.6, on_step=None) -> dict:
    """Move smoothly to the first waypoint, then stream the trajectory at CONTROL_HZ.

    Returns a log with commanded and measured joints for comparing real against sim.
    """
    dt = 1.0 / CONTROL_HZ
    start = robot.read_joints()
    gap = np.abs(q_traj[0] - start)
    n = max(int(np.ceil(1.875 * gap[:5].max() / v_approach * CONTROL_HZ)), int(0.5 * CONTROL_HZ))
    s = np.arange(1, n + 1) / n
    s = (10 * s**3 - 15 * s**4 + 6 * s**5)[:, None]
    full = np.vstack([start + s * (q_traj[0] - start), q_traj])
    cmd, meas, stamps = [], [], []
    t0 = time.perf_counter()
    try:
        for i, q in enumerate(full):
            robot.command(q)
            if robot.realtime:
                delay = t0 + (i + 1) * dt - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            cmd.append(q)
            meas.append(robot.read_joints())
            stamps.append(time.perf_counter() - t0)
            if on_step is not None:
                on_step(i - n, q)
    except KeyboardInterrupt:
        print("\nInterrupted: holding the current position.")
        robot.command(robot.read_joints())
        raise
    return {"commanded": np.array(cmd), "measured": np.array(meas), "t": np.array(stamps), "lead_in": n}


class RealSO101:
    """SO-101 follower arm through LeRobot (Feetech STS3215 bus)."""

    realtime = True

    def __init__(self, cfg: dict):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        self.units = Units(cfg)
        self.robot = SO101Follower(SO101FollowerConfig(
            port=cfg["port"], id=cfg.get("id", "so101_follower"), use_degrees=True,
            max_relative_target=cfg.get("max_relative_target", {**{j: 8.0 for j in JOINTS[:5]}, "gripper": 25.0}),
        ))
        self.robot.connect()

    def to_real(self, q: np.ndarray) -> dict[str, float]:
        return {f"{j}.pos": float(v) for j, v in zip(JOINTS, self.units.to_lerobot(q))}

    def from_real(self, obs: dict) -> np.ndarray:
        return self.units.from_lerobot([obs[f"{j}.pos"] for j in JOINTS])

    def read_joints(self) -> np.ndarray:
        return self.from_real(self.robot.get_observation())

    def command(self, q: np.ndarray) -> None:
        self.robot.send_action(self.to_real(np.asarray(q, float)))

    def close(self) -> None:
        self.robot.disconnect()
