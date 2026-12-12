"""Offline regression checks for the collection page's reverse replay and the cup exit.
No serial or camera access. The policy page is covered by test_trial_reset.py."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "station"))
import so101_review_gui as gui
from so101_return import JOINTS, demonstration_home, reverse_return
from so101_cup_return import cup_return, tip_position, CLEAR_HEIGHT, RETRACT_RADIUS


class Clock:
    def __init__(self):
        self.t = 0.

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


class Arm:
    def __init__(self, pose):
        self.pose = dict(zip(JOINTS, pose, strict=True))
        self.commands = []
        self.frozen = False

    def get_observation(self):
        return self.pose.copy()

    def send_action(self, goal):
        self.commands.append(list(goal[j] for j in JOINTS))
        if not self.frozen:
            self.pose.update(goal)


def simulate(robot, trace, home, stopped=lambda: False):
    timer = Clock()
    return reverse_return(robot, trace, home, stopped, clock=timer, sleep=timer.sleep)


def run():
    # Forward order traverses two sides of a square. A direct return cuts the corner.
    trace = np.zeros((21, 5))
    trace[:11, 0] = np.arange(11) * 2
    trace[11:, 0] = 20
    trace[11:, 1] = np.arange(1, 11) * 2
    home = dict.fromkeys(JOINTS, 0.)
    robot = Arm([*trace[-1], 42])
    assert simulate(robot, trace, home)
    commands = np.array(robot.commands)
    assert np.all((np.abs(commands[:, 0]-20) < .01) | (np.abs(commands[:, 1]) < .01))
    assert np.all(commands[np.max(np.abs(commands[:,:5]),axis=1)>0.01,5] == 42)
    assert np.allclose(commands[-1], 0., atol=.01)

    for bad in ([], trace[[0,-1]], [[float("nan")]*5], trace[4:], trace[:-4]):
        robot = Arm([*trace[-1], 42])
        try:
            simulate(robot, bad, home)
        except RuntimeError:
            assert not robot.commands
        else:
            raise AssertionError("Invalid route accepted")
    robot = Arm([*trace[-1], 42])
    assert not simulate(robot, trace, home, lambda: len(robot.commands) >= 4)
    assert len(robot.commands) == 4
    robot = Arm([*trace[-1], 42])
    robot.frozen = True
    try:
        simulate(robot, trace, home)
    except RuntimeError:
        assert max(abs(20-p[1]) for p in robot.commands) <= 2.01
    else:
        raise AssertionError("Stalled feedback accepted")

    # A displaced base can align before the first trial even without episode history.
    timer = Clock()
    robot = Arm([-22, 18, 0, 0, 0, 12])
    assert gui.align_for_trial(robot, home, lambda: False, clock=timer, sleep=timer.sleep)
    path = np.array(robot.commands)
    pan_turn = np.flatnonzero(np.abs(path[:, 0] + 22) > 0.1)[0]
    assert abs(path[pan_turn, 1]) <= 2.5
    assert np.all(path[path[:, 0] < -2.5, 5] == 12)
    assert np.max(np.abs(np.diff(path[:, 0]))) <= 10/30 + .001
    assert np.allclose(path[-1], 0, atol=.01)

    print("PASS curved reverse path, measured joint order, held gripper, final home, bad data, stop, stall")


def test_cup_exit():
    # Final measured state of the 590-frame episode whose reverse replay failed.
    end = [-40., 44.9, -30.2, 6., -16.5, 44.2]
    home = demonstration_home()
    timer = Clock()
    opts = dict(clock=timer, sleep=timer.sleep)
    robot = Arm(end)
    stages = {}
    def stage(name):
        stages[name] = len(robot.commands)
    assert cup_return(robot, home, lambda: False, stage, **opts)
    lift, retract, fold = stages.values()
    goals = np.array(robot.commands)
    tips = np.array([tip_position(goal) for goal in goals])
    assert np.max(np.abs(tips[lift:retract].real-tip_position(end).real)) < .1
    assert np.all(np.diff(tips[lift:retract].imag) >= -.01)
    assert np.max(np.abs(tips[retract:fold].imag-CLEAR_HEIGHT)) < .1
    assert abs(tips[fold-1].real-RETRACT_RADIUS) < .1
    assert np.all(goals[:fold, [0, 4, 5]] == np.array(end)[[0, 4, 5]])
    assert np.allclose(goals[-1], [home[j] for j in JOINTS])
    for when in [retract//2, (retract+fold)//2, fold+5]:
        robot = Arm(end)
        assert not cup_return(robot, home, lambda: len(robot.commands) >= when, lambda _: None, **opts)
        assert len(robot.commands) == when
    robot = Arm(end)
    robot.frozen = True
    stages.clear()
    try:
        cup_return(robot, home, lambda: False, stage, **opts)
    except RuntimeError as error:
        assert list(stages) == ["竖直退出"] and ".pos" in str(error)
    else:
        raise AssertionError("Frozen arm accepted")
    # Near full extension at recording 1: the constant-pitch lift is unreachable.
    robot = Arm([-46.2, 45.5, -55., 39.6, -1.8, 35.7])
    try:
        cup_return(robot, home, lambda: False, stage, **opts)
    except RuntimeError:
        assert not robot.commands
    else:
        raise AssertionError("Unreachable path accepted")
    print("PASS actual failed ending, vertical lift, level retreat, no yaw/regrip, home, stop, stall and IK preflight")


def test_loaded_cup_exit():
    # Rollout 211102, frame 683. The static load and gains below are simulated.
    end = [-43.42857, 21.53846, 3.86813, -3.95604, -16.48352, 48.47458]
    hold = dict(zip(JOINTS, [-43.99, 21.21056, 1.94942, -4.07122, -16.19312, 49.25747]))
    origin = tip_position(end)
    timer = Clock()
    stage = []
    class LoadedArm(Arm):
        def send_action(self, goal):
            for j, gain, offset in zip(JOINTS, [.6,.5,.4,.7,.4,.5], [0,.33,1.83,.12,0,0], strict=True):
                assert abs(goal[j]-self.pose[j]) <= 2.00001
                self.pose[j] += gain*(goal[j]+offset-self.pose[j])
            tip = tip_position([self.pose[j] for j in JOINTS])
            if stage[-1] == "竖直退出":
                assert abs(tip.real-origin.real) < 6. and tip.imag >= origin.imag-6.
            elif stage[-1] == "向底座后撤":
                assert abs(tip.imag-CLEAR_HEIGHT) < 6.
    arm = LoadedArm(end)
    home = demonstration_home()
    assert cup_return(arm, home, lambda: False, stage.append, hold=hold, clock=timer, sleep=timer.sleep)
    assert np.allclose([arm.pose[j] for j in JOINTS], [home[j] for j in JOINTS], atol=2.5)
    print("PASS loaded handover and feedback-checked return from frame 683")


if __name__ == "__main__":
    run()
    test_cup_exit()
    test_loaded_cup_exit()
    # The policy page's start-up and scored reset are covered by test_trial_reset.py.
