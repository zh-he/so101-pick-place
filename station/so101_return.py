"""Feedback-checked return to the measured SO-101 session start pose."""
import time
import json
import math
from itertools import chain
from pathlib import Path
import numpy as np
from so101_episode_control import JOINTS, positions

POLICY_HOME_EPISODE = 29


def demonstration_home(episode_index=POLICY_HOME_EPISODE):
    """Read the selected training episode's first measured follower state."""
    import pyarrow.parquet as pq
    from settings import value
    root = Path(value("real_data", Path(__file__).resolve().parent / "so101_pick_place_top_wrist_clean50"))
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    names = info["features"]["observation.state"]["names"]
    rows = pq.read_table(root / "data", columns=["observation.state"],
                         filters=[("episode_index", "=", episode_index), ("frame_index", "=", 0)])
    if rows.num_rows != 1:
        raise ValueError(f"训练示范 {episode_index + 1} 的首帧记录数异常：{rows.num_rows}")
    home = dict(zip(names, rows["observation.state"][0].as_py(), strict=True))
    if set(home) != set(JOINTS) or not all(map(math.isfinite, home.values())):
        raise ValueError("训练示范起点数据不匹配")
    return home


def policy_home():
    return demonstration_home(), f"so101_pick_place_top_wrist_clean50/episode_{POLICY_HOME_EPISODE}/frame_0"


def successful_start_path(home):
    path = Path(__file__).with_name("so101_success_start.json")
    sample = json.loads(path.read_text(encoding="utf-8"))
    source = sample["reference"]
    poses = np.asarray(sample["observations"], dtype=float)
    count = source["handoff_frame"] - source["first_frame"] + 1
    if (tuple(sample["joints"]) != tuple(JOINTS) or poses.shape != (count, len(JOINTS))
            or count < 2 or not np.isfinite(poses).all()):
        raise ValueError("成功起步轨迹缺少有效的关节读数。")
    if (np.max(np.abs(poses[0] - [home[j] for j in JOINTS])) > 2.5
            or np.max(np.abs(np.diff(poses, axis=0))) > 3.0):
        raise ValueError("成功起步轨迹与示范起点不匹配或存在跳变。")
    return source, poses


def return_home(robot, home, stopped, *, clock=time.monotonic, sleep=time.sleep,
                on_observation=None, arm_tolerance=2.5, motion="复位", peak_speed=None):
    target = positions(home)
    if stopped():
        return False
    start = positions(robot.get_observation())
    span = max(abs(target[k] - start[k]) for k in JOINTS)
    duration = max(1.0, span / 18.0 if peak_speed is None else 1.5 * span / peak_speed)
    began = clock()
    stable_since = None
    while not stopped():
        tick = clock()
        elapsed = tick - began
        actual = positions(robot.get_observation())
        if on_observation is not None:
            on_observation(actual)
        fraction = min(elapsed / duration, 1.0)
        fraction = fraction * fraction * (3.0 - 2.0 * fraction)
        goal = {}
        arrived = True
        for key in JOINTS:
            desired = start[key] + fraction * (target[key] - start[key])
            step = max(-2.0, min(2.0, desired - actual[key]))
            goal[key] = actual[key] + step
            tol = 2.0 if key == "gripper.pos" else arm_tolerance
            arrived = arrived and abs(target[key] - actual[key]) <= tol
        if stopped():
            return False
        robot.send_action(goal)
        if arrived and fraction == 1:
            stable_since = tick if stable_since is None else stable_since
            if tick - stable_since >= 0.25:
                return True
        else:
            stable_since = None
        if elapsed > duration + 4:
            worst = max(JOINTS, key=lambda k: abs(target[k] - actual[k]))
            raise RuntimeError(f"从臂{motion}未到位：{worst} 当前 {actual[worst]:.1f}，目标 {target[worst]:.1f}")
        sleep(max(0, 1 / 30 - (clock() - tick)))
    return False


def align_for_trial(robot, home, stopped, *, clock=time.monotonic, sleep=time.sleep, on_observation=None):
    """Bring the arm to the recorded compact pose before turning the base."""
    if stopped():
        return False
    actual = positions(robot.get_observation())
    options = dict(clock=clock, sleep=sleep, peak_speed=10., on_observation=on_observation)
    pan, grip = "shoulder_pan.pos", "gripper.pos"
    if any(abs(actual[j] - home[j]) > 2.5 for j in JOINTS[1:-1]):
        folded = {**home, pan: actual[pan], grip: actual[grip]}
        if not return_home(robot, folded, stopped, motion="收臂对齐", **options):
            return False
        actual = positions(robot.get_observation())
    if abs(actual[pan] - home[pan]) > 2.5:
        if not return_home(robot, {**actual, pan: home[pan]}, stopped, motion="底座对齐", **options):
            return False
    return return_home(robot, home, stopped, motion="起点对齐", **options)


def reverse_return(robot, trace, home, stopped, *, clock=time.monotonic, sleep=time.sleep):
    """Follow this episode's measured arm path backwards, then restore the gripper."""
    if stopped():
        return False
    target = positions(home)
    present = positions(robot.get_observation())
    arm = JOINTS[:-1]
    start = np.array([present[j] for j in arm])
    finish = np.array([target[j] for j in arm])
    recorded = np.asarray(trace, dtype=float)
    if recorded.ndim != 2 or recorded.shape[1] != len(arm) or not len(recorded) or not np.isfinite(recorded).all():
        raise RuntimeError("本轮缺少有效关节轨迹，无法沿原路回位。")
    # Detect missing stretches before sending a command. A small final correction
    # is allowed only between the first measured pose and the verified home.
    if np.max(np.abs(recorded[0] - finish)) > 3.0:
        raise RuntimeError("录制首帧与复位目标不相邻，已停止原路回位。")
    if np.max(np.abs(recorded[-1] - start)) > 5.0:
        raise RuntimeError("从臂已离开录制末帧，已停止原路回位。")
    if len(recorded) > 1 and np.max(np.abs(np.diff(recorded, axis=0))) > 10.0:
        raise RuntimeError("本轮关节轨迹存在跳变，已停止原路回位。")

    if not _follow_arm_path(robot, start, chain(reversed(recorded), (finish,)), present["gripper.pos"],
                            stopped, clock, sleep, speed=18., motion="倒放回位"):
        return False
    # Only change the jaw opening after feedback confirms arrival at the start.
    actual = positions(robot.get_observation())
    if any(abs(actual[j]-target[j]) > 2.5 for j in arm):
        raise RuntimeError("从臂尚未沿原路回到起点，夹爪保持当前开度。")
    return return_home(robot, target, stopped, clock=clock, sleep=sleep)


def _follow_arm_path(robot, previous, points, grip, stopped, clock, sleep, *, speed,
                     motion, on_observation=None):
    arm = JOINTS[:-1]
    period = 1 / 30
    # Skip stationary samples and subdivide moving segments at the specified rate.
    for point in points:
        if stopped():
            return False
        delta = point - previous
        span = float(np.max(np.abs(delta)))
        if span < 0.25:
            continue
        steps = math.ceil(span / (speed * period))
        for i in range(1, steps + 1):
            reference = previous + delta * (i / steps)
            deadline = clock() + 2.0
            while not stopped():
                tick = clock()
                actual = positions(robot.get_observation())
                if on_observation is not None:
                    on_observation(actual)
                current = np.array([actual[j] for j in arm])
                error = reference - current
                lag = float(np.max(np.abs(error)))
                if tick > deadline or lag > 6.0:
                    worst = int(np.argmax(np.abs(error)))
                    raise RuntimeError(f"{motion}未跟上：{arm[worst]} 实测 {current[worst]:.1f}°，"
                                       f"目标 {reference[worst]:.1f}°。")
                goal = dict(zip(arm, current + np.clip(error, -2., 2.), strict=True))
                goal["gripper.pos"] = grip
                if stopped():
                    return False
                robot.send_action(goal)
                sleep(max(0, tick + period - clock()))
                if lag <= 2.0:
                    break
            if stopped():
                return False
        previous = point
    return True


def move_to_success_start(robot, poses, stopped, on_observation, *, clock=time.monotonic, sleep=time.sleep):
    if stopped():
        return False
    actual = positions(robot.get_observation())
    start = np.array([actual[j] for j in JOINTS[:-1]])
    if np.max(np.abs(start - poses[0, :-1])) > 5.0:
        raise RuntimeError("从臂已离开示范起点，无法开始辅助起步。")
    if not _follow_arm_path(robot, start, poses[:, :-1], actual["gripper.pos"], stopped, clock, sleep,
                            speed=10., motion="辅助起步", on_observation=on_observation):
        return False
    target = dict(zip(JOINTS, poses[-1], strict=True))
    return return_home(robot, target, stopped, clock=clock, sleep=sleep, peak_speed=10.,
                       on_observation=on_observation, arm_tolerance=1.5, motion="辅助起步")
