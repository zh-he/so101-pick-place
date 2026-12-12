"""Pen-holder exit for the calibrated SO-101 pick/place station."""
import cmath
import math
import time

import numpy as np

from so101_return import JOINTS, align_for_trial, positions

# Millimetres in the shoulder pitch plane. Real = forward from the shoulder
# axis, imaginary = height above base_link. Geometry from the SO-101
# so101_new_calib.urdf in TheRobotStudio/SO-ARM100, Simulation/SO101.
UPPER = complex(28., 112.57)
FOREARM = complex(134.9, 5.2)
SHOULDER = 116.6j
# Station-specific workspace: demonstration 30 ends at r=375, z=90.
# The highest final TCP in the 50 training recordings is z=116 mm.
CLEAR_HEIGHT = 145.
FOLD_RADIUS = 245.
RETRACT_RADIUS = 215.
POSITION_MARGIN = 6.


def tool_offset(roll):
    angle = math.radians(roll) - .0486795
    return complex(159.2274, -7.9 * math.cos(angle) + .218121 * math.sin(angle))


def tip_position(arm):
    shoulder, elbow, wrist = np.deg2rad(arm[1:4])
    return (SHOULDER + UPPER * cmath.rect(1., -shoulder)
            + FOREARM * cmath.rect(1., -shoulder-elbow)
            + tool_offset(arm[4]) * cmath.rect(1., -shoulder-elbow-wrist))


def fixed_pitch_segment(start, destination, *, pitch_end=None):
    """Plan a straight segment on the current elbow branch, optionally turning the wrist."""
    origin = tip_position(start)
    shoulder, elbow, wrist = np.deg2rad(start[1:4])
    pitch = shoulder + elbow + wrist
    final_pitch = pitch if pitch_end is None else math.radians(pitch_end)
    phase_difference = cmath.phase(FOREARM) - cmath.phase(UPPER)
    branch = math.copysign(1., math.sin(phase_difference - elbow))
    previous = start.copy()
    limits = np.maximum(np.abs(start[1:4]), [100., 96.8, 95.]) + .01
    steps = max(1, math.ceil(abs(destination-origin) / 1.0))
    path = []
    for i in range(1, steps + 1):
        fraction = i / steps
        sample_pitch = pitch + (final_pitch-pitch)*fraction
        tool = tool_offset(start[4]) * cmath.rect(1., -sample_pitch)
        center = origin + (destination-origin)*fraction - SHOULDER - tool
        cosine = (abs(center)**2 - abs(UPPER)**2 - abs(FOREARM)**2) / (2 * abs(UPPER) * abs(FOREARM))
        if abs(cosine) > 1.000001:
            raise RuntimeError("当前末端姿态无法保持朝向完成笔筒退出路径。")
        e = phase_difference - branch * math.acos(np.clip(cosine, -1., 1.))
        s = cmath.phase(UPPER + FOREARM * cmath.rect(1., -e)) - cmath.phase(center)
        point = start.copy()
        point[1:4] = np.rad2deg([s, e, sample_pitch-s-e])
        point[1:4] += 360 * np.round((previous[1:4] - point[1:4])/360)
        if np.any(np.abs(point[1:4]) > limits) or np.max(np.abs(point-previous)) > 8.:
            raise RuntimeError("笔筒退出路径超出关节行程或接近奇异位姿。")
        path.append(point)
        previous = point
    return path


def _inside_fold_area(start, finish):
    # align_for_trial interpolates the pitch and roll joints together before yaw.
    return all(abs(tip_position(p).real) <= FOLD_RADIUS
               for p in np.linspace(start, finish, 65))


def _track_exit(robot, start, path, grip, bias, stopped, check, motion, clock, sleep):
    """Advance only after observing the TCP at the commanded waypoint."""
    arm = JOINTS[:-1]
    previous = start
    for index, point in enumerate(path):
        steps = max(1, math.ceil(np.max(np.abs(point-previous)) / (10./30)))
        for step in range(1, steps+1):
            reference = previous + (point-previous)*(step/steps)
            expected_tip = tip_position(reference)
            final = index == len(path)-1 and step == steps
            deadline = clock()+2.5
            stable = None
            sent = False
            while not stopped():
                tick = clock()
                pose = positions(robot.get_observation())
                actual = np.array([pose[j] for j in arm])
                tip = tip_position(actual)
                check(pose)
                error = reference-actual
                worst = np.argmax(np.abs(error))
                if abs(error[worst]) > 6. or tick > deadline:
                    raise RuntimeError(f"{motion}未跟上：{arm[worst]} 实测 {actual[worst]:.1f}°，"
                                       f"目标 {reference[worst]:.1f}°，末端距本步目标 {abs(tip-expected_tip):.1f} mm。")
                reached = abs(tip-expected_tip) <= 2. and abs(error[worst]) <= .8
                if sent and reached:
                    stable = tick if stable is None else stable
                    if not final or tick-stable >= .25:
                        break
                else:
                    stable = None
                if sent and not reached:
                    # Bounded compensation for steady load on the three pitch joints.
                    bias[1:4] = np.clip(bias[1:4] + .12*error[1:4], -1.75, 1.75)
                goal = dict(zip(arm, actual + np.clip(error+bias, -2., 2.), strict=True))
                goal["gripper.pos"] = grip
                if stopped():
                    return False
                robot.send_action(goal)
                sent = True
                sleep(max(0., tick+1/30-clock()))
            if stopped():
                return False
        previous = point
    return True


def cup_return(robot, home, stopped, stage, *, hold=None, clock=time.monotonic, sleep=time.sleep):
    """Lift vertically, retreat at height, then use the station's original alignment."""
    if stopped():
        return False
    actual = positions(robot.get_observation())
    arm = JOINTS[:-1]
    start = np.array([actual[j] for j in arm])
    finish = np.array([home[j] for j in arm])
    grip = actual["gripper.pos"]
    origin = tip_position(start)
    bias = np.zeros(len(arm))
    if hold is not None:
        last = positions(hold)
        bias[1:4] = np.clip([last[j]-actual[j] for j in arm[1:4]], -1.75, 1.75)
    timing = dict(clock=clock, sleep=sleep)
    if not _inside_fold_area(start, finish):
        # Compute both segments and check the following fold before the first command.
        high = complex(origin.real, max(CLEAR_HEIGHT, origin.imag))
        lift = fixed_pitch_segment(start, high)
        endpoint = complex(min(origin.real, RETRACT_RADIUS), high.imag)
        retreat = fixed_pitch_segment(lift[-1], endpoint)
        if not _inside_fold_area(retreat[-1], finish):
            raise RuntimeError("后撤点到初始姿态的收臂路径仍经过笔筒工作区。")
        for name, previous, path, goal in (("竖直退出", start, lift, high),
                                           ("向底座后撤", lift[-1], retreat, endpoint)):
            stage(name)

            def check(pose):
                tip = tip_position([pose[j] for j in arm])
                if name == "竖直退出":
                    outside = abs(tip.real-origin.real) > POSITION_MARGIN or tip.imag < origin.imag-POSITION_MARGIN
                else:
                    outside = abs(tip.imag-high.imag) > POSITION_MARGIN or tip.real > high.real+POSITION_MARGIN
                if outside or abs(pose[arm[0]]-start[0]) > 1.5:
                    raise RuntimeError(f"{name}路径保护：前伸 {tip.real:.1f}、高度 {tip.imag:.1f} mm；"
                                       f"段起点 {tip_position(previous).real:.1f}、{tip_position(previous).imag:.1f} mm；"
                                       f"底座偏差 {pose[arm[0]]-start[0]:+.1f}°。")

            if not _track_exit(robot, previous, path, grip, bias, stopped, check, name, clock, sleep):
                return False
            pose = positions(robot.get_observation())
            check(pose)
            if abs(tip_position([pose[j] for j in arm])-goal) > POSITION_MARGIN:
                raise RuntimeError(f"{name}尚未确认到位。")
    stage("收臂并对齐起点")

    def check_fold(pose):
        if abs(tip_position([pose[j] for j in arm]).real) > FOLD_RADIUS + POSITION_MARGIN:
            raise RuntimeError("收臂时实测前伸超出笔筒内侧的复位区域。")

    return align_for_trial(robot, home, stopped, **timing, on_observation=check_fold)
