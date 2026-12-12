"""Policy-test start and graded reset for the SO-101 pick/place station.

起步：和采集一样，从从臂当前的收起姿态开始，不再先移到训练数据里的固定起点。
      可选的辅助起步把成功录像里的起步动作当作相对位移，叠加在当前姿态上。
复位：评分之后才执行。
      成功：合爪 → 竖直抬高 → 在高处一边后撤一边转回底座方向 → 收臂回本轮起点。
      失败：和采集页一样，沿本轮实测轨迹倒放回本轮起点，到位后再恢复夹爪开度。

Tracking. The follower runs position control with P = 16, so the pitch joints sag
2–3° under gravity (the demonstrations show the same gap between action and state).
The reference therefore advances along the path at a fixed joint speed, waits
while the arm lags, and adds a bounded bias on the three pitch joints. Errors are
raised only when the arm is blocked or ends far from the target. All exit paths
are planned and checked before the first command.
"""
import json
import math
import time
from pathlib import Path

import numpy as np

from so101_cup_return import fixed_pitch_segment, tip_position, tool_offset
from so101_episode_control import JOINTS, positions

ARM = JOINTS[:-1]
GRIPPER = JOINTS[-1]
PERIOD = 1 / 30

# Millimetres in the shoulder plane (real = forward reach, imag = height above
# base_link; see so101_cup_return). In the 50 demonstrations the table is near
# -38 mm, objects are picked at 156–320 mm reach and released at <= 116 mm height.
# The taught return (episode_20261202_213932) rose to 170 mm and only descended
# inside about 180–200 mm reach.
LIFT_HEIGHT = 165.
RETRACT_REACH = 200.
FOLD_CLEAR_REACH = 140.  # outside this reach the fold must stay above FOLD_MIN_HEIGHT
FOLD_MIN_HEIGHT = 0.
# Every demonstration starts folded: TCP reach 37–62 mm.
FOLDED_REACH = 120.
# Median first frame of the 50 training demonstrations. Used only by the
# "收回起始姿态" button before the batch has a start pose of its own.
REST_POSE = dict(zip(JOINTS, (-1.85, -103.3, 96.31, 79.16, -9.58, 2.12), strict=True))
START_SAMPLE = Path(__file__).with_name("so101_success_start.json")

LAG_PAUSE = 5.0  # deg: the reference waits while an arm joint lags more than this
STALL_SECONDS = 3.0  # waiting this long means the arm is blocked
LEAD_LIMIT = 8.0  # max command lead over the measured pose; the follower clamps at 10°
BIAS_LIMIT = 3.0  # gravity compensation on shoulder_lift, elbow_flex, wrist_flex
BIAS_GAIN = 0.1
SETTLE_TOLERANCE = 2.5
SOFT_TOLERANCE = 6.0  # accepted after SETTLE_SECONDS, with a note in sr.json
SETTLE_SECONDS = 3.0
GRIPPER_TOLERANCE = 3.0

LIFT_SPEED = 15.
RETRACT_SPEED = 20.
FOLD_SPEED = 30.
REVERSE_SPEED = 18.  # same rate as the collection page's reverse replay
BOOST_SPEED = 10.
GRIPPER_SPEED = 60.


def vector(pose):
    values = np.array([float(pose[j]) for j in JOINTS])
    if not np.isfinite(values).all():
        raise ValueError("关节位置包含无效数值")
    return values


def is_folded(pose):
    """True for a rest pose like the start of every demonstration."""
    return tip_position(vector(pose)).real <= FOLDED_REACH


class Tracker:
    """Moves a reference along joint-space paths and waits for the measured arm."""

    def __init__(self, robot, stopped, *, clock=time.monotonic, sleep=time.sleep, hold=None,
                 on_pose=None, notes=None):
        self.robot = robot
        self.stopped = stopped
        self.clock = clock
        self.sleep = sleep
        self.on_pose = on_pose
        self.notes = notes if notes is not None else {}
        self.bias = np.zeros(len(JOINTS))
        if hold is not None:
            # Keep the policy's last preload on the pitch joints when control changes hands.
            self.bias[1:4] = np.clip(vector(hold)[1:4] - self.read()[1:4], -BIAS_LIMIT, BIAS_LIMIT)

    def read(self):
        pose = positions(self.robot.get_observation())
        if self.on_pose is not None:
            self.on_pose(pose)
        return vector(pose)

    def note(self, key, text):
        self.notes.setdefault(key, []).append(text)

    def halt(self):
        """Stop in place: command the measured pose."""
        try:
            self.robot.send_action(dict(zip(JOINTS, self.read().tolist(), strict=True)))
        except Exception:
            pass

    def command(self, ref, actual):
        error = ref - actual
        loaded = np.abs(error[1:4]) < 4.
        self.bias[1:4] = np.clip(self.bias[1:4] + BIAS_GAIN * error[1:4] * loaded, -BIAS_LIMIT, BIAS_LIMIT)
        goal = ref.copy()
        goal[1:4] += self.bias[1:4]
        goal = np.clip(goal, actual - LEAD_LIMIT, actual + LEAD_LIMIT)
        self.robot.send_action(dict(zip(JOINTS, goal.tolist(), strict=True)))

    def follow(self, points, *, speed, motion, settle=SETTLE_TOLERANCE, soft=SOFT_TOLERANCE):
        """Advance along `points` at `speed` (fastest joint, deg/s) and settle on the last point.

        Returns False when stopped. The gripper is commanded but never gates progress:
        a held object may keep it open.
        """
        path = [np.asarray(p, dtype=float) for p in points]
        actual = self.read()
        ref = actual.copy()
        index = 0
        waiting = settling = stable = None
        while True:
            if self.stopped():
                self.halt()
                return False
            tick = self.clock()
            actual = self.read()
            lag = np.abs(ref - actual)[:5]
            if lag.max() > LAG_PAUSE:
                waiting = tick if waiting is None else waiting
                if tick - waiting > STALL_SECONDS:
                    worst = int(np.argmax(lag))
                    self.halt()
                    raise RuntimeError(f"{motion}受阻：{JOINTS[worst]} 实测 {actual[worst]:.1f}°，"
                                       f"目标 {ref[worst]:.1f}°，已等待 {STALL_SECONDS:g} 秒。")
            else:
                waiting = None
                budget = speed * PERIOD
                while budget > 1e-9 and index < len(path):
                    delta = path[index] - ref
                    distance = float(np.max(np.abs(delta)))
                    if distance <= budget:
                        ref = path[index].copy()
                        budget -= distance
                        index += 1
                    else:
                        ref = ref + delta * (budget / distance)
                        budget = 0.
            if self.stopped():
                self.halt()
                return False
            self.command(ref, actual)
            if index >= len(path):
                settling = tick if settling is None else settling
                error = float(np.max(np.abs(ref - actual)[:5]))
                if error <= settle:
                    stable = tick if stable is None else stable
                    if tick - stable >= .25:
                        return True
                else:
                    stable = None
                if tick - settling > SETTLE_SECONDS:
                    worst = int(np.argmax(np.abs(ref - actual)[:5]))
                    text = (f"{JOINTS[worst]} 实测 {actual[worst]:.1f}°，目标 {ref[worst]:.1f}°")
                    if error <= soft:
                        self.note("settle", f"{motion}：{text}")
                        return True
                    self.halt()
                    raise RuntimeError(f"{motion}未到位：{text}。")
            self.sleep(max(0., tick + PERIOD - self.clock()))

    def move_gripper(self, target, *, motion):
        """Ramp the jaw while the arm holds. A blocked jaw is noted, not raised."""
        actual = self.read()
        ref = actual.copy()
        began = best_at = self.clock()
        best = actual[-1]
        waiting = None
        while True:
            if self.stopped():
                self.halt()
                return False
            tick = self.clock()
            actual = self.read()
            lag = np.abs(ref - actual)[:5]
            if lag.max() > LAG_PAUSE:
                waiting = tick if waiting is None else waiting
                if tick - waiting > STALL_SECONDS:
                    worst = int(np.argmax(lag))
                    self.halt()
                    raise RuntimeError(f"{motion}时手臂移位：{JOINTS[worst]} 实测 {actual[worst]:.1f}°，"
                                       f"应保持 {ref[worst]:.1f}°。")
            else:
                waiting = None
            step = GRIPPER_SPEED * PERIOD
            # Land exactly on the target so the comparison below is reliable.
            ref[-1] = target if abs(target - ref[-1]) <= step else ref[-1] + math.copysign(step, target - ref[-1])
            if abs(actual[-1] - best) > .5:
                best, best_at = actual[-1], tick
            if self.stopped():
                self.halt()
                return False
            self.command(ref, actual)
            if ref[-1] == target:
                if abs(actual[-1] - target) <= GRIPPER_TOLERANCE:
                    return True
                if tick - best_at > .6 or tick - began > 4.:
                    self.note("gripper", f"{motion}：夹爪停在 {actual[-1]:.1f}%（目标 {target:.1f}%），可能夹着物体")
                    return True
            self.sleep(max(0., tick + PERIOD - self.clock()))


def _vertical_lift(q, height):
    origin = tip_position(q)
    turn = math.degrees(math.atan2(height - origin.imag, abs(tool_offset(q[4]))))
    reason = ""
    # Same wrist shares as the taught exit planner: tilt the jaw up while rising.
    for share in (1., .75, 1.25, .5, 0.):
        try:
            return fixed_pitch_segment(q, complex(origin.real, height), pitch_end=sum(q[1:4]) - turn * share)
        except RuntimeError as error:
            reason = str(error)
    raise RuntimeError(f"从当前末端（前伸 {origin.real:.0f} mm，高 {origin.imag:.0f} mm）无法规划竖直抬高。{reason}")


def _level_retract(q, reach, height):
    reason = ""
    for change in (0., 10., -10., 20., -20.):
        try:
            return fixed_pitch_segment(q, complex(reach, height), pitch_end=sum(q[1:4]) + change)
        except RuntimeError as error:
            reason = str(error)
    raise RuntimeError(f"无法在 {height:.0f} mm 高度后撤到前伸 {reach:.0f} mm。{reason}")


def plan_exit(actual, target, grip):
    """Stages from the measured pose to `target`. Raises before any command if no safe path exists."""
    q = np.asarray(actual, dtype=float).copy()
    target = np.asarray(target, dtype=float)
    q[-1] = grip
    stages = []
    origin = tip_position(q)
    if origin.real > FOLDED_REACH:
        height = max(LIFT_HEIGHT, origin.imag)
        if origin.imag < height - .5:
            lift = _vertical_lift(q, height)
            stages.append(("竖直抬高", lift))
            q = lift[-1].copy()
        slide = _level_retract(q, RETRACT_REACH, height) if tip_position(q).real > RETRACT_REACH else [q.copy()]
        # Turn the base and roll back while pushing in at height, above the pick area and the box.
        turned = []
        for i, point in enumerate(slide, 1):
            point = point.copy()
            point[[0, 4]] = q[[0, 4]] + (i / len(slide)) * (target[[0, 4]] - q[[0, 4]])
            turned.append(point)
        stages.append(("高处后撤并转回", turned))
        q = turned[-1].copy()
    fold = np.linspace(q, target, 2 + int(np.max(np.abs(target - q))))
    for point in fold:
        tip = tip_position(point)
        if tip.real > FOLD_CLEAR_REACH and tip.imag < FOLD_MIN_HEIGHT:
            raise RuntimeError(f"收臂路径在前伸 {tip.real:.0f} mm 处只有 {tip.imag:.0f} mm 高，"
                               "已停止规划，未发出命令。")
    stages.append(("收臂回本轮起点", list(fold)))
    return stages


def success_reset(robot, start, stopped, stage, *, hold=None, notes=None,
                  clock=time.monotonic, sleep=time.sleep):
    """成功：合爪 → 竖直抬高 → 高处后撤并转回 → 收臂回本轮起点。"""
    if stopped():
        return False
    tracker = Tracker(robot, stopped, clock=clock, sleep=sleep, hold=hold, notes=notes)
    actual = tracker.read()
    target = vector(start)
    closed = min(actual[-1], target[-1])
    plan = plan_exit(actual, target, closed)
    stage("合拢夹爪")
    if not tracker.move_gripper(closed, motion="合拢夹爪"):
        return False
    speeds = {"竖直抬高": LIFT_SPEED, "高处后撤并转回": RETRACT_SPEED, "收臂回本轮起点": FOLD_SPEED}
    for name, points in plan:
        stage(name)
        if not tracker.follow(points, speed=speeds[name], motion=name):
            return False
    return True


def failure_reset(robot, trace, start, stopped, stage, *, hold=None, notes=None,
                  clock=time.monotonic, sleep=time.sleep):
    """失败：沿本轮实测轨迹倒放回本轮起点（同采集页），到位后恢复夹爪开度。"""
    if stopped():
        return False
    tracker = Tracker(robot, stopped, clock=clock, sleep=sleep, hold=hold, notes=notes)
    actual = tracker.read()
    target = vector(start)
    recorded = np.asarray(trace, dtype=float)
    if recorded.ndim != 2 or recorded.shape[1] != len(ARM) or not len(recorded) or not np.isfinite(recorded).all():
        raise RuntimeError("本轮缺少有效关节轨迹，无法倒放回位。")
    if np.max(np.abs(recorded[0] - target[:5])) > 5.:
        raise RuntimeError("本轮轨迹的首帧不是本轮起点，已停止倒放。")
    gap = float(np.max(np.abs(recorded[-1] - actual[:5])))
    if gap > 10.:
        raise RuntimeError(f"从臂已离开本轮末帧 {gap:.1f}°，已停止倒放。")
    if len(recorded) > 1 and np.max(np.abs(np.diff(recorded, axis=0))) > 10.:
        raise RuntimeError("本轮关节轨迹存在跳变，已停止倒放。")
    grip = actual[-1]
    points = [np.append(p, grip) for p in recorded[::-1]]
    points.append(np.append(target[:5], grip))
    stage("倒放本轮轨迹")
    if not tracker.follow(points, speed=REVERSE_SPEED, motion="倒放回位"):
        return False
    # Change the jaw only after the arm is back at the start, as on the collection page.
    stage("恢复夹爪")
    return tracker.move_gripper(target[-1], motion="恢复夹爪")


def return_to_rest(robot, target, stopped, stage, *, notes=None, clock=time.monotonic, sleep=time.sleep):
    """「收回起始姿态」按钮：保持夹爪，抬高、高处后撤并转回、收臂，最后恢复夹爪。"""
    if stopped():
        return False
    tracker = Tracker(robot, stopped, clock=clock, sleep=sleep, notes=notes)
    actual = tracker.read()
    target = vector(target)
    speeds = {"竖直抬高": LIFT_SPEED, "高处后撤并转回": RETRACT_SPEED, "收臂回本轮起点": FOLD_SPEED}
    for name, points in plan_exit(actual, target, actual[-1]):
        stage("收臂回起始姿态" if name == "收臂回本轮起点" else name)
        if not tracker.follow(points, speed=speeds[name], motion=name):
            return False
    stage("恢复夹爪")
    return tracker.move_gripper(target[-1], motion="恢复夹爪")


def relative_start_path(current):
    """The measured success start-up as a displacement, applied to the current pose. The jaw is kept."""
    sample = json.loads(START_SAMPLE.read_text(encoding="utf-8"))
    source = sample["reference"]
    poses = np.asarray(sample["observations"], dtype=float)
    count = source["handoff_frame"] - source["first_frame"] + 1
    if (tuple(sample["joints"]) != tuple(JOINTS) or poses.shape != (count, len(JOINTS))
            or count < 2 or not np.isfinite(poses).all()):
        raise ValueError("成功起步轨迹缺少有效的关节读数。")
    if np.max(np.abs(np.diff(poses, axis=0))) > 3.0:
        raise ValueError("成功起步轨迹存在跳变。")
    base = vector(current)
    path = base + (poses - poses[0])
    path[:, -1] = base[-1]
    return source, path


def assisted_start(robot, current, stopped, on_pose, *, clock=time.monotonic, sleep=time.sleep, notes=None):
    """辅助起步：从当前姿态叠加成功录像里的起步位移，到位后交给策略。"""
    if stopped():
        return False
    _, path = relative_start_path(current)
    tracker = Tracker(robot, stopped, clock=clock, sleep=sleep, on_pose=on_pose, notes=notes)
    return tracker.follow(path, speed=BOOST_SPEED, motion="辅助起步", settle=3.)
