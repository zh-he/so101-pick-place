"""Offline checks for the policy-page start and graded reset. No serial or camera access.

The simulated follower is deliberately imperfect: first-order lag, a speed limit, gravity sag
on the three pitch joints (2–3° when extended, as the action/state gap in the demonstrations
shows), the follower's 10° max_relative_target, 0.088° encoder steps, an optional table
and an optional object between the jaws. Start and end poses come from the 50 demonstrations.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "station"))
import so101_review_gui as gui
import so101_trial_reset as tr
from so101_cup_return import tip_position
from so101_policy_sr import run_scored_trials

JOINTS = tr.JOINTS
DATA = Path(os.environ.get("SO101_REAL_DATA", HERE / "station/so101_pick_place_top_wrist_clean50"))


class Sim:
    """Clock plus a follower whose physics advance when the controller sleeps."""

    def __init__(self, pose, *, sag=0.5, table=None, jaw_block=None, frozen=False, noise=0.):
        self.t = 0.
        self.q = np.asarray(pose, dtype=float).copy()
        self.goal = self.q.copy()
        self.sag = sag
        self.table = table
        self.jaw_block = jaw_block
        self.frozen = frozen
        self.commands = []
        self.rng = np.random.default_rng(0)
        self.noise = noise
        self.contact = 0
        self.trail = []  # (number of commands sent so far, measured pose)

    # robot interface
    def get_observation(self):
        q = np.round(self.q / .088) * .088
        if self.noise:
            q = q + self.rng.normal(0, self.noise, 6)
        self.trail.append((len(self.commands), q.copy()))
        return dict(zip(JOINTS, q.tolist()))

    def send_action(self, goal):
        g = np.array([float(goal[j]) for j in JOINTS])
        g = np.clip(g, self.q - 10., self.q + 10.)  # lerobot max_relative_target
        self.goal = g
        self.commands.append(g.copy())
        return dict(zip(JOINTS, g.tolist()))

    # clock interface
    def __call__(self):
        return self.t

    def sleep(self, seconds):
        steps = max(1, int(round(seconds / .005)))
        for _ in range(steps):
            self.step(seconds / steps)
        self.t += seconds

    def gravity(self, q):
        z0 = tip_position(q).imag
        grad = np.zeros(6)
        for j in (1, 2, 3):
            dq = q.copy()
            dq[j] += 1.
            grad[j] = tip_position(dq).imag - z0
        return self.sag * grad

    def step(self, dt):
        if self.frozen or dt <= 0:
            return
        target = self.goal - self.gravity(self.q)
        if self.jaw_block is not None:
            target[5] = max(target[5], self.jaw_block)
        rate = np.clip((target - self.q) / .08, -150., 150.)
        new = self.q + rate * dt
        if self.table is not None:
            depth = self.table - tip_position(new).imag
            if depth > 0:
                # Rigid, frictionless table: push the pitch joints back up along the height gradient.
                grad = self.gravity(new)[1:4] / max(self.sag, 1e-9)
                new[1:4] += depth * grad / float(grad @ grad)
                self.contact += 1
        self.q = new


def demonstrations():
    data = pd.read_parquet(next((DATA / "data").rglob("*.parquet")))
    for ep, group in data.groupby("episode_index"):
        yield ep, np.stack(group["observation.state"]).astype(float)


def as_pose(values):
    return dict(zip(JOINTS, np.asarray(values, dtype=float).tolist()))


def test_success_reset_from_demo_endings():
    done = 0
    worst_final = 0.
    durations = []
    lows = []
    for ep, states in demonstrations():
        start, end = states[0], states[-1]
        if tip_position(end).real <= tr.FOLDED_REACH:
            continue  # ended folded: not a release pose
        sim = Sim(end)
        stages = []
        tips = []
        hold = end.copy()
        hold[1:4] += 1.5  # the policy's last preload

        def stage(name):
            stages.append((name, len(sim.commands)))

        notes = {}
        assert tr.success_reset(sim, as_pose(start), lambda: False, stage, hold=as_pose(hold), notes=notes,
                                clock=sim, sleep=sim.sleep), ep
        names = [n for n, _ in stages]
        assert names[0] == "合拢夹爪" and names[-1] == "收臂回本轮起点", names
        commands = np.array(sim.commands)
        marks = dict(stages)
        first_arm_move = marks.get("竖直抬高", marks["高处后撤并转回"])
        # Jaw closed before the arm moves.
        assert commands[first_arm_move - 1, 5] <= max(start[5], 3.) + .5, (ep, commands[first_arm_move - 1, 5])
        # While pushing back above the box the commanded TCP stays high.
        slide = commands[marks["高处后撤并转回"]:marks["收臂回本轮起点"]]
        slide_tips = np.array([tip_position(q) for q in slide])
        assert slide_tips.imag.min() >= tr.LIFT_HEIGHT - 12., (ep, slide_tips.imag.min())
        measured = [q for n, q in sim.trail if marks["高处后撤并转回"] < n <= marks["收臂回本轮起点"]]
        low = min(tip_position(q).imag for q in measured)
        assert low >= tr.LIFT_HEIGHT - 25., (ep, low)  # measured, with gravity sag
        lows.append(low)
        fold = commands[marks["收臂回本轮起点"]:]
        fold_tips = np.array([tip_position(q) for q in fold])
        far = fold_tips.real > tr.FOLD_CLEAR_REACH
        assert not far.any() or fold_tips.imag[far].min() >= tr.FOLD_MIN_HEIGHT - 12., ep
        # Pan only turns at height.
        assert np.all(np.abs(commands[:marks["高处后撤并转回"], 0] - end[0]) < .5), ep
        final = np.abs(sim.q - start)[:5].max()
        worst_final = max(worst_final, final)
        assert final <= tr.SOFT_TOLERANCE, (ep, final)
        durations.append(sim.t)
        done += 1
    assert done >= 45
    print(f"PASS success reset from {done} demo endings with sag/lag: worst final error {worst_final:.1f}°, "
          f"lowest measured TCP while pushing back {min(lows):.0f} mm, "
          f"time median {np.median(durations):.1f} s, max {max(durations):.1f} s")


def test_failure_reverse_replay():
    done = 0
    contacts = 0
    worst_dev = 0.
    for ep, states in demonstrations():
        if ep % 3:
            continue
        start, end = states[0], states[-1]
        trace = states[:, :5]
        # A table 6 mm above the lowest recorded point: the replay presses on it and must not stop there.
        lowest = min(tip_position(q).imag for q in states)
        sim = Sim(end, table=lowest + 6.)
        stages = []
        notes = {}
        assert tr.failure_reset(sim, trace, as_pose(start), lambda: False, stages.append, notes=notes,
                                clock=sim, sleep=sim.sleep), ep
        assert stages == ["倒放本轮轨迹", "恢复夹爪"]
        commands = np.array(sim.commands)
        moved = np.flatnonzero(np.abs(commands[:, 5] - commands[0, 5]) > 1e-6)
        assert len(moved) and abs(commands[0, 5] - end[5]) < .1
        # The jaw changes only once the arm is back at the start (commands include the pitch bias).
        assert np.abs(commands[moved[0]:, :5] - start[:5]).max() <= tr.SOFT_TOLERANCE + tr.BIAS_LIMIT
        assert abs(sim.q[5] - start[5]) <= tr.GRIPPER_TOLERANCE + .5
        assert np.abs(sim.q - start)[:5].max() <= tr.SOFT_TOLERANCE
        # The commanded arm path stays near the recorded one (it is a replay, not a shortcut).
        sample = commands[::5, :5]
        dev = max(np.abs(trace - c).max(axis=1).min() for c in sample)
        worst_dev = max(worst_dev, dev)
        contacts += sim.contact > 0
        done += 1
    assert worst_dev < 12., worst_dev
    print(f"PASS failure reverse replay on {done} demos (table contact in {contacts}): "
          f"commands stay within {worst_dev:.1f}° of the recorded path")


def test_reverse_replay_rejects_bad_data():
    _, states = next(demonstrations())
    start, end = states[0], states[-1]
    for bad, why in (([], "empty"), (states[50:, :5], "first frame not the start"),
                     (np.r_[states[:10, :5], states[200:, :5]], "jump"),
                     (states[:len(states) // 2, :5], "arm left the last frame"),
                     ([[float("nan")] * 5], "nan")):
        sim = Sim(end)
        try:
            tr.failure_reset(sim, bad, as_pose(start), lambda: False, lambda _: None, clock=sim, sleep=sim.sleep)
        except RuntimeError:
            assert not sim.commands, why
        else:
            raise AssertionError(why)
    print("PASS reverse replay refuses empty, foreign, jumping, stale and NaN traces before moving")


def test_assisted_start_from_any_rest_pose():
    source, sample = tr.relative_start_path(tr.REST_POSE)
    deltas = sample - sample[0]
    starts = [states[0] for _, states in demonstrations()]
    starts.append(np.array([-25., -95., 96., 76., 12., 3.]))  # not in the training data
    for start in starts:
        sim = Sim(start)
        seen = []
        assert tr.assisted_start(sim, as_pose(start), lambda: False, seen.append, clock=sim, sleep=sim.sleep)
        expected = start + deltas[-1]
        assert np.abs(sim.q - expected)[:5].max() <= 3., (start, sim.q, expected)
        assert abs(sim.q[5] - start[5]) < 1., "jaw kept"
        assert len(seen) > 10
    print(f"PASS relative start-up from {len(starts)} rest poses, incl. one outside the training data "
          f"(Δpan {deltas[-1, 0]:+.1f}°, Δwrist_flex {deltas[-1, 3]:+.1f}°)")


def test_blocked_jaw_and_frozen_arm_and_stop():
    _, states = next(demonstrations())
    start, end = states[0], states[-1]
    # Graded success but the object is still between the jaws: note it, keep going.
    sim = Sim(end, jaw_block=28.)
    notes = {}
    assert tr.success_reset(sim, as_pose(start), lambda: False, lambda _: None, notes=notes,
                            clock=sim, sleep=sim.sleep)
    assert "gripper" in notes, notes
    # Frozen arm: stop with a clear message after the stall window, never beyond the lead limit.
    sim = Sim(end, frozen=True)
    stages = []
    try:
        tr.success_reset(sim, as_pose(start), lambda: False, stages.append, clock=sim, sleep=sim.sleep)
    except RuntimeError as error:
        assert "受阻" in str(error) and "竖直抬高" in str(error), error
        assert sim.t < 12.
        lead = np.abs(np.array(sim.commands)[:-1, :5] - end[:5]).max()
        assert lead <= tr.LEAD_LIMIT + .2, lead
    else:
        raise AssertionError("frozen arm accepted")
    # Esc in the middle of every motion: return at once and hold the measured pose.
    for motion in ("success", "failure", "boost"):
        sim = Sim(end if motion != "boost" else start)
        count = {"n": 0}

        def stopped():
            count["n"] += 1
            return count["n"] > 40
        if motion == "success":
            result = tr.success_reset(sim, as_pose(start), stopped, lambda _: None, clock=sim, sleep=sim.sleep)
        elif motion == "failure":
            result = tr.failure_reset(sim, states[:, :5], as_pose(start), stopped, lambda _: None,
                                      clock=sim, sleep=sim.sleep)
        else:
            result = tr.assisted_start(sim, as_pose(start), stopped, lambda _: None, clock=sim, sleep=sim.sleep)
        assert result is False
        assert np.abs(sim.commands[-1] - np.round(sim.q / .088) * .088).max() < .2
    print("PASS blocked jaw noted, frozen arm stopped with 受阻 message, Esc holds in place")


def test_plan_rejects_before_moving():
    # Fully stretched and low: the planner may refuse, but only before any command.
    sim = Sim([-46.2, 85., -95., 60., -1.8, 35.7])
    try:
        tr.success_reset(sim, tr.REST_POSE, lambda: False, lambda _: None, clock=sim, sleep=sim.sleep)
    except RuntimeError:
        assert not sim.commands
    print("PASS planning errors are raised before the first command")


class FakeData(SimpleNamespace):
    pass


def make_session(sim):
    s = gui.ReviewSession()
    s.listener = lambda: (None, s.events)
    s.robot = sim
    s.fps = 30
    s.assisted_start = True
    return s


def test_scored_flow():
    demos = dict(demonstrations())
    first, second = demos[29], demos[7]
    sim = Sim(first[0])
    s = make_session(sim)
    calls = []
    real_success, real_failure, real_rest = tr.success_reset, tr.failure_reset, tr.return_to_rest

    def success(robot, start, stopped, stage, **kw):
        calls.append(("success", start))
        return real_success(robot, start, stopped, stage, clock=sim, sleep=sim.sleep, **kw)

    def failure(robot, trace, start, stopped, stage, **kw):
        calls.append(("failure", start, len(trace)))
        return real_failure(robot, trace, start, stopped, stage, clock=sim, sleep=sim.sleep, **kw)

    def rest(robot, target, stopped, stage, **kw):
        calls.append(("rest", target))
        return real_rest(robot, target, stopped, stage, clock=sim, sleep=sim.sleep, **kw)

    def boost(robot, current, stopped, on_pose):
        calls.append(("boost", current))
        return tr.assisted_start(robot, current, stopped, on_pose, clock=sim, sleep=sim.sleep)

    data = FakeData(features={"observation.state": {"names": list(JOINTS)}}, num_episodes=0, pending=False)
    data.has_pending_frames = lambda: data.pending
    data.save_episode = lambda: (setattr(data, "num_episodes", data.num_episodes + 1), setattr(data, "pending", False))
    data.clear_episode_buffer = lambda: setattr(data, "pending", False)
    # Operator script: trial 1 → success, then the arm is pushed out and the start is refused,
    # 收回起始姿态, trial 2 → failure.
    script = iter(["start", "success", "push_out", "start_refused", "rest", "start", "failure"])
    grades = {}

    def next_wait(timeout):
        step = next(script)
        if step == "push_out":
            sim.q = demos[3][-1].copy()  # extended pose
            step = next(script)
        if step == "rest":
            s.return_only.set()
        grades["last"] = step
        return True
    s.next_trial.wait = next_wait

    def decision_wait(timeout):
        s.keep = next(script) == "success"
        s.decision.set()
        return True
    s.decision.wait = decision_wait
    takes = [first, second]

    def take():
        states = takes.pop(0).copy()
        states[:, :5] += sim.q[:5] - states[0, :5]  # the policy continues from where the start-up ended
        for q in states[::2]:
            sim.q = q.copy()
            frame = {"observation.state": q.tolist(),
                     **{f"observation.images.{c}": np.zeros((3, 3, 3)) for c in gui.VIEWS}}
            s.sample(frame)
        data.pending = True
        s.return_hold = as_pose(sim.q)

    import so101_policy_sr as sr
    originals = gui.success_reset, gui.failure_reset, gui.fold_to_rest, sr.assisted_start
    gui.success_reset, gui.failure_reset, gui.fold_to_rest, sr.assisted_start = success, failure, rest, boost
    try:
        with TemporaryDirectory() as tmp:
            run_scored_trials(s, SimpleNamespace(root=tmp, num_episodes=2), data, sim, {}, take)
            report = json.loads((Path(tmp) / "sr.json").read_text(encoding="utf-8"))
    finally:
        gui.success_reset, gui.failure_reset, gui.fold_to_rest, sr.assisted_start = originals
    kinds = [c[0] for c in calls]
    assert kinds == ["boost", "success", "rest", "boost", "failure"], kinds
    assert report["sr"] == .5 and report["scored"] == 2
    t1, t2 = report["trials"]
    assert (t1["outcome"], t1["return_mode"], t1["return_status"]) == ("success", "success", "reached"), t1
    assert (t2["outcome"], t2["return_mode"], t2["return_status"]) == ("failure", "failure", "reached"), t2
    assert report["service"]["start_mode"] == "current_folded_pose"
    assert report["service"]["startup_mode"] == "relative_success_boost"
    # Trial 1 started where the arm was; the success reset returned there.
    assert np.allclose(list(t1["start_pose"].values()), first[0], atol=.1)
    assert np.abs(np.array(list(t1["returned_pose"].values())) - first[0])[:5].max() <= tr.SOFT_TOLERANCE
    # Trial 2 started after 收回起始姿态, i.e. at the batch start, and its failure replay went back there.
    assert np.abs(np.array(list(t2["start_pose"].values())) - first[0])[:5].max() <= tr.SOFT_TOLERANCE
    assert calls[-1][2] == t2["return_trace_frames"] > t2["startup_trace_frames"] > 1
    assert data.num_episodes == 2
    print("PASS scored flow: start from current pose, boost, score, success→lift/fold, "
          "extended start refused, 收回起始姿态, failure→reverse replay, SR 50%")


def test_collection_page_unchanged():
    # The collection page still rewinds the take with the original reverse_return.
    s = gui.ReviewSession()
    assert s.evaluating is False
    import so101_return
    assert gui.reverse_return is so101_return.reverse_return and gui.align_for_trial is so101_return.align_for_trial
    print("PASS collection page keeps the original reverse replay")


if __name__ == "__main__":
    began = time.monotonic()
    test_success_reset_from_demo_endings()
    test_failure_reverse_replay()
    test_reverse_replay_rejects_bad_data()
    test_assisted_start_from_any_rest_pose()
    test_blocked_jaw_and_frozen_arm_and_stop()
    test_plan_rejects_before_moving()
    test_scored_flow()
    test_collection_page_unchanged()
    print(f"all passed in {time.monotonic() - began:.0f} s")
