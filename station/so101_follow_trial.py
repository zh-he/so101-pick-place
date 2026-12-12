"""Compare two bounded shoulder settings during operator-led teleoperation."""
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np

from so101_episode_control import EpisodeControl, JOINTS, positions


BASE = 10.0
TRIAL = 12.0
SHOULDER = "shoulder_lift.pos"
PROFILE = Path(__file__).with_name("so101_follow_profile.json")


def joint_limits(shoulder):
    if shoulder not in (BASE, TRIAL):
        raise ValueError("此工作站支持的肩部试调值为 10 或 12 度。")
    return {k.removesuffix(".pos"): shoulder if k == SHOULDER else BASE for k in JOINTS}


def selected_limit():
    if not PROFILE.is_file():
        return BASE
    shoulder = json.loads(PROFILE.read_text(encoding="utf-8"))["shoulder_lift"]
    joint_limits(shoulder)
    return shoulder


def save_limit(shoulder):
    joint_limits(shoulder)
    with NamedTemporaryFile("w", encoding="utf-8", dir=PROFILE.parent, delete=False) as tmp:
        json.dump({"shoulder_lift": shoulder}, tmp)
        tmp.write("\n")
    Path(tmp.name).replace(PROFILE)


class TrialControls(EpisodeControl):
    def key(self, name):
        if name == "enter" and self.phase == "await_enter":
            self.phase = "align"
        else:
            super().key(name)


def measure(controls, follower, leader, limit, duration=12):
    follower.config.max_relative_target = joint_limits(limit)
    controls.phase = "await_enter"
    print(f"\n肩部 {limit:g}° 试验。对齐两臂，按 Enter 准备。看到【开始试跟随】再移动。", flush=True)
    while controls.phase == "await_enter" and not controls.events["stop_recording"]:
        time.sleep(0.04)
    if controls.events["stop_recording"] or controls.wait_for_alignment(leader) is None:
        return None
    controls.phase = "trial"
    print(f"【开始试跟随】共 {duration} 秒，空载、匀速做几次肩部抬起、放回和停住。Esc 结束。", flush=True)
    start = time.perf_counter()
    samples = []
    while time.perf_counter() - start < duration and not controls.events["stop_recording"]:
        tick = time.perf_counter()
        observed = positions(follower.get_observation())
        action = positions(leader.get_action())
        if controls.events["stop_recording"]:
            return None
        follower.send_action(action)
        samples.append((tick - start, action[SHOULDER], observed[SHOULDER]))
        time.sleep(max(0, 1/30 - (time.perf_counter() - tick)))
    if controls.events["stop_recording"]:
        return None
    follower.send_action(positions(follower.get_observation()))
    return np.array(samples)


def describe(samples):
    when, goal, actual = samples.T
    gap = abs(goal - actual)
    speed = abs(np.diff(goal) / np.diff(when))
    return (f"肩部目标行程 {np.ptp(goal):.1f}°，速度 P90 {np.percentile(speed,90):.1f}°/s，"
            f"跟随误差 P95 {np.percentile(gap,95):.1f}°，最大误差 {gap.max():.1f}°")


def run_trial():
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    logging.getLogger("lerobot.robots.utils").setLevel(logging.ERROR)
    print("本次只试跟随。两轮各 12 秒，请空载、在同一范围内以相近速度抬肩、放回并停住。")
    print("试验结束会断开电机，请选便于支撑的姿态。按 Esc 可随时退出试验。")
    input("请先关好对焦窗口、对齐主从臂，准备连接时按 Enter。")
    robot = SO101Follower(SO101FollowerConfig(port="COM5", id="follower_v4", max_relative_target=joint_limits(BASE)))
    leader = SO101Leader(SO101LeaderConfig(port="COM6", id="leader_v2"))
    controls = TrialControls(None)
    controls.robot = robot
    results = []
    listener, _ = controls.listener()
    try:
        if controls.events["stop_recording"]:
            return
        leader.connect()
        if controls.events["stop_recording"]:
            return
        robot.connect()
        for limit in (BASE, TRIAL):
            data = measure(controls, robot, leader, limit)
            if data is None or len(data) < 2:
                return
            results.append(data)
            print(describe(data), flush=True)
    finally:
        try:
            if robot.is_connected:
                robot.disconnect()
        finally:
            try:
                if leader.is_connected:
                    leader.disconnect()
            finally:
                listener.stop()
    print("\nA（10°）", describe(results[0]))
    print("B（12°）", describe(results[1]))
    print("两轮行程和速度相近时再比较误差，也看停住后有没有过冲、来回摆。")
    if any(np.ptp(samples[:,1]) < 5 for samples in results):
        print("至少一轮肩部目标行程不足 5°，本次不足以判断快动作跟随。")
    answer = input("下次采集使用哪个设置？A 原设置 / B 试调设置 / Enter 保留当前设置：").strip().upper()
    if answer in ("A","B"):
        chosen = BASE if answer == "A" else TRIAL
        save_limit(chosen)
        print(f"已保存，下一次采集使用肩部 {chosen:g}°。")
    else:
        print(f"下次采集仍使用肩部 {selected_limit():g}°。")
