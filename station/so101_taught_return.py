"""Use the operator's close, lift and retract sequence from the measured pose."""
import json
import math
import time
from pathlib import Path

import numpy as np

from so101_cup_return import CLEAR_HEIGHT, fixed_pitch_segment, tip_position, tool_offset
from so101_return import JOINTS, align_for_trial, positions

RECORDING = "episode_20261202_213932_343642"
SOURCE = Path(__file__).with_name("return_demonstrations") / RECORDING / "episode.json"
# Skip the pause after the marker and end in the demonstrated compact pose.
FIRST_FRAME, LAST_FRAME = 705, 821
COMPACT_RADIUS = 170.
RETRACT_ANCHOR = 60  # the taught pose after pulling back from the rim
TIP_TOLERANCE = 8.  # mm of tracking allowance above the minimum exit height


def episode_exit_path(start, taught):
    """Plan from live feedback. Keep the base and roll fixed until tucked."""
    closed = start.copy()
    closed[-1] = min(start[-1], taught[-1, -1])
    origin = tip_position(closed)
    tuck = taught[RETRACT_ANCHOR:].copy()
    tuck[:, [0, 4, 5]] = closed[[0, 4, 5]]
    # Join only a point inward of the current reach, including early endings.
    for index, point in enumerate(tuck):
        if 0 <= tip_position(point).real <= origin.real:
            tuck = tuck[index:]
            break
    else:
        raise RuntimeError(f"前伸 {origin.real:.0f} mm，无法向内接入示教收臂段。")
    inner = tip_position(tuck[0])
    anchor_pitch = sum(tuck[0, 1:4])
    lift_height = max(CLEAR_HEIGHT + TIP_TOLERANCE, origin.imag, inner.imag)
    turn = math.degrees(math.atan2(lift_height-origin.imag, abs(tool_offset(start[4]))))
    # Vary how much the wrist contributes to a vertical lift. Check the whole
    # approach on the same IK branch before commanding the gripper.
    for share in (1., .75, 1.25, .5, 0.):
        try:
            lift = fixed_pitch_segment(closed, complex(origin.real, lift_height),
                                       pitch_end=sum(closed[1:4])-turn*share)
            slide = fixed_pitch_segment(lift[-1], complex(inner.real, lift_height), pitch_end=anchor_pitch)
            join = fixed_pitch_segment(slide[-1], inner, pitch_end=anchor_pitch)
            if not np.allclose(join[-1], tuck[0], atol=.05):
                raise RuntimeError("肘部姿态无法连续接入示教收臂段。")
            break
        except RuntimeError as error:
            reason = str(error)
    else:
        raise RuntimeError(f"从当前末端（前伸 {origin.real:.0f} mm，高 {origin.imag:.0f} mm）"
                           f"规划抬腕后撤失败。{reason}")
    return [("合拢夹爪", closed), *(("抬腕离筒", q) for q in lift),
            *(("后撤收臂", q) for q in slide), *(("沿示教收臂", q) for q in [*join, *tuck])]


def load_taught_return(source=SOURCE):
    data = json.loads(source.read_text(encoding="utf-8"))
    rows = np.asarray(data["observations"], dtype=float)
    mark = data["return_start_frame"]
    if (data["columns"] != ["elapsed_s", *JOINTS] or data["follower"] != "follower_v4"
            or not isinstance(mark, int) or not 0 <= mark <= FIRST_FRAME
            or rows.ndim != 2 or rows.shape[1] != len(JOINTS)+1 or len(rows) <= LAST_FRAME):
        raise RuntimeError("找不到本次示教的有效复位段。")
    rows = rows[FIRST_FRAME:LAST_FRAME+1]
    path = rows[:, 1:]
    if (not np.isfinite(rows).all() or np.any(np.diff(rows[:, 0]) <= 0)
            or np.max(np.abs(np.diff(path, axis=0))) > 4.
            or np.any((path[:, -1] < 0.) | (path[:, -1] > 100.))):
        raise RuntimeError("实测复位轨迹存在异常读数或跳变。")
    return path


def _compact_alignment(start, finish):
    return all(abs(tip_position(p).real) < COMPACT_RADIUS for p in np.linspace(start, finish, 65))


def taught_return(robot, home, stopped, stage, *, hold=None,
                  clock=time.monotonic, sleep=time.sleep):
    if stopped():
        return False
    def read():
        return np.array(list(positions(robot.get_observation()).values()))

    start = read()
    finish = np.array(list(positions(home).values()))
    if not _compact_alignment(start, finish):
        stage("规划抬腕后撤")
        waypoints = episode_exit_path(start, load_taught_return())
        if not _compact_alignment(waypoints[-1][1], finish):
            raise RuntimeError("示教末帧无法在底座附近对齐原始起点。")
        period = 1/30
        previous = start
        bias = np.zeros(len(JOINTS))
        if hold is not None:
            hold_pose = np.array(list(positions(hold).values()))
            bias[1:4] = np.clip(hold_pose[1:4]-start[1:4], -1.75, 1.75)
        last_stage = None
        for index, (name, point) in enumerate(waypoints):
            if name != last_stage:
                stage(name)
                last_stage = name
            span = float(np.max(np.abs(point-previous)))
            final_point = index == len(waypoints)-1 or waypoints[index+1][0] != name
            if span < .23 and not final_point:
                continue
            steps = max(1, math.ceil(span/(12.*period)))
            for i in range(1, steps+1):
                ref = previous+(point-previous)*(i/steps)
                ref_tip = tip_position(ref)
                deadline = clock()+2.5
                sent = False
                while not stopped():
                    tick = clock()
                    actual = read()
                    error = ref-actual
                    actual_tip = tip_position(actual)
                    tip_error = abs(actual_tip-ref_tip)
                    if name == "后撤收臂" and actual_tip.imag < CLEAR_HEIGHT:
                        raise RuntimeError(f"后撤时末端高度不足：实测关节推算 "
                                           f"{actual_tip.imag:.0f} mm，要求 {CLEAR_HEIGHT:.0f} mm。")
                    if tick > deadline or tip_error > 20. or np.any(np.abs(error) > [4.,6.,6.,6.,6.,9.]):
                        worst = int(np.argmax(np.abs(error)))
                        unit = " 个百分点" if worst == len(JOINTS)-1 else "°"
                        raise RuntimeError(f"{name}未跟上第 {index+1} 个目标。"
                                           f" {JOINTS[worst]} 偏差 {abs(error[worst]):.1f}{unit}，"
                                           f"末端在抬臂平面偏差 {tip_error:.1f} mm。")
                    if sent and tip_error <= TIP_TOLERANCE and np.all(np.abs(error) <= [1.5,1.5,1.5,1.5,1.5,2.5]):
                        break
                    if sent:
                        bias[1:4] = np.clip(bias[1:4]+.12*error[1:4], -1.75, 1.75)
                    goal = actual + np.clip(error+bias, -2., 2.)
                    if stopped():
                        return False
                    robot.send_action(dict(zip(JOINTS, goal, strict=True)))
                    sent = True
                    sleep(max(0., tick+period-clock()))
                if stopped():
                    return False
            previous = point
        if not _compact_alignment(read(), finish):
            raise RuntimeError("从臂尚未确认收紧，已停止底座对齐。")

    stage("收臂并对齐起点")

    def check_fold(pose):
        current = [pose[j] for j in JOINTS]
        if abs(tip_position(current).real) > COMPACT_RADIUS+6.:
            raise RuntimeError("起点对齐时，从臂超出底座附近的复位区域。")

    return align_for_trial(robot, home, stopped, clock=clock, sleep=sleep, on_observation=check_fold)
