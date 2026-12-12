"""Remote GPU policy trials using the installed LeRobot rollout engine."""
import json
import os
from datetime import datetime
from pathlib import Path

from so101_episode_control import positions
from so101_trial_reset import assisted_start, is_folded, relative_start_path


SEMANTICS = "so101_joint_position_deg_gripper_percent"


def evaluation_config(record_config, endpoint, deployment, semantics):
    from lerobot.inference.factory import RemoteInferenceConfig
    from lerobot.rollout.configs import EpisodicStrategyConfig, RolloutConfig

    return RolloutConfig(
        robot=record_config.robot, dataset=record_config.dataset,
        task=record_config.dataset.single_task, fps=record_config.dataset.fps,
        strategy=EpisodicStrategyConfig(),
        inference=RemoteInferenceConfig(endpoint=endpoint, deployment=deployment,
                                        semantics=semantics, encoding="jpeg"),
        return_to_initial_position=False, play_sounds=False, status_interval_s=0,
    )


def write_scores(root, service, trials):
    root = Path(root)
    success = sum(t["outcome"] == "success" for t in trials)
    failed = sum(t["outcome"] == "failure" for t in trials)
    scored = success + failed
    report = dict(service=service, successes=success, failures=failed, scored=scored,
                  interrupted=sum(t["outcome"] == "interrupted" for t in trials),
                  sr=success/scored if scored else None, trials=trials)
    temporary = root / "sr.tmp"
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(root / "sr.json")


def run_evaluation(session, cfg):
    from lerobot.rollout import build_rollout_context
    from lerobot.rollout.strategies.episodic import EpisodicStrategy
    from lerobot.utils.cycle_timer import CycleTimer

    session.evaluating = True
    ctx = build_rollout_context(cfg, session.shutdown)
    strategy = EpisodicStrategy(cfg.strategy)
    engine = ctx.policy.inference
    wrapper = ctx.hardware.robot_wrapper
    dataset = ctx.data.dataset
    service = dict(endpoint=cfg.inference.endpoint, deployment=cfg.inference.deployment,
                   semantics=cfg.inference.semantics, artifact=engine.client.artifact_identity,
                   instance=engine.client.instance_id)

    class TrialFrames:
        def add_frame(self, frame):
            dataset.add_frame(frame)
            session.sample(frame)

    def take():
        timer = CycleTimer(cfg.fps, 1)
        strategy._start_episode(wrapper, timer)
        try:
            strategy._policy_loop(ctx, wrapper, session.events, ctx.data.dataset_features, timer,
                                  cfg.dataset.episode_time_s, TrialFrames())
        finally:
            engine.pause()
            if wrapper.hardware_failure is None:
                strategy.hold_control_state(ctx.hardware)
        if engine.failed:
            raise RuntimeError(engine.failure_traceback or "远程推理服务中断")

    try:
        session.robot = wrapper.inner
        session.home = None  # set from the first trial's measured start pose
        session.fps = cfg.fps
        strategy._init_engine(ctx)
        run_scored_trials(session, cfg.dataset, dataset, wrapper, service, take)
    finally:
        try:
            if strategy._engine is None:
                engine.stop()
            strategy._teardown_hardware(ctx.hardware, return_to_initial_position=False)
        finally:
            dataset.finalize()


def run_scored_trials(session, config, dataset, robot, service, take):
    """Score trials that start from the arm's current folded pose, as during collection.

    Each trial is scored before the arm moves back. Success: close the jaw, lift, retract
    at height while turning back, fold to this trial's start. Failure: reverse replay of
    this trial's measured path, as on the collection page.
    """
    trials = []
    active = None
    graded = None
    listener = None
    save_started = False
    session.evaluating = True
    try:
        connected = positions(robot.get_observation())
        if session.home is None and is_folded(connected):
            session.home = connected  # the batch's start pose, as during collection
        service.update(start_mode="current_folded_pose",
                       startup_mode="relative_success_boost" if session.assisted_start else "policy_only",
                       episode_return="scored_then_reset",
                       return_modes=dict(success="close_lift_retract_fold_to_trial_start",
                                         failure="reverse_replay_to_trial_start"),
                       connected_pose=connected)
        if session.assisted_start:
            service["startup_reference"], _ = relative_start_path(connected)
        write_scores(config.root, service, trials)
        listener, _ = session.listener()
        for number in range(1, config.num_episodes + 1):
            if session.shutdown.is_set():
                break
            while not session.shutdown.is_set():
                session.next_trial.clear()
                session.phase = "await_trial"
                while not session.next_trial.wait(.1) and not session.shutdown.is_set():
                    pass
                if session.shutdown.is_set():
                    break
                if session.return_only.is_set():
                    session.return_only.clear()
                    session.return_to_rest(robot)
                    if session.home_error:
                        raise RuntimeError(session.home_error)
                    continue
                if is_folded(positions(robot.get_observation())):
                    session.notice = ""
                    break
                session.notice = "从臂没有收起，策略未启动。请先点「收回起始姿态」。"
            if session.shutdown.is_set():
                break
            session.attempt = number
            session.frame_count = 0
            save_started = False
            session.samples = []
            session.trial_metrics = {}
            session.events["exit_early"] = False
            active = dict(trial=number, episode_index=None, outcome="preparing",
                          started_at=datetime.now().astimezone().isoformat())
            trials.append(active)
            start = positions(robot.get_observation())
            active["start_pose"] = start
            if session.home is None:
                session.home = start  # the batch's own start pose, for the 收回起始姿态 button
            session.begin_trace(dataset)
            session.record_start_pose(start)
            write_scores(config.root, service, trials)
            actual = start
            if session.assisted_start:
                active["outcome"] = "assisting_start"
                write_scores(config.root, service, trials)
                session.phase = "assisting_start"
                try:
                    if not assisted_start(robot, start, session.shutdown.is_set, session.record_start_pose):
                        break
                except Exception as error:
                    active["startup_error"] = str(error)
                    raise
                actual = positions(robot.get_observation())
            if session.shutdown.is_set():
                break
            active.update(outcome="running", policy_start_pose=actual,
                          startup_trace_frames=len(session.return_trace))
            write_scores(config.root, service, trials)
            session.phase = "recording"
            take()
            if session.shutdown.is_set():
                break
            if not dataset.has_pending_frames():
                raise RuntimeError("本轮没有收到可记录的策略动作")
            active["frames"] = session.frame_count
            active.update(session.trial_metrics)
            session.phase = "saving"
            save_started = True
            dataset.save_episode()
            active.update(episode_index=dataset.num_episodes-1, outcome="unrated", return_status="waiting_for_score")
            write_scores(config.root, service, trials)
            if session.shutdown.is_set():
                break
            # Score first: the reset depends on the outcome. The arm holds its final pose meanwhile.
            session.decision.clear()
            session.phase = "review"
            while not session.decision.wait(.1) and not session.shutdown.is_set():
                pass
            if not session.decision.is_set():
                break
            success = bool(session.keep)
            active["outcome"] = "success" if success else "failure"
            session.successes += int(success)
            session.saved += 1
            graded, active = active, None
            graded.update(return_mode="success" if success else "failure", return_status="returning",
                          return_trace_frames=len(session.return_trace))
            write_scores(config.root, service, trials)
            reached, notes = session.reset_trial(robot, success, start)
            graded["return_status"] = "failed" if session.home_error else ("reached" if reached else "interrupted")
            if notes:
                graded["return_notes"] = notes
            if session.home_error:
                graded["return_error"] = session.home_error
                graded["return_stage"] = session.return_stage
            if reached:
                graded["returned_pose"] = positions(robot.get_observation())
            write_scores(config.root, service, trials)
            graded = None
            if session.home_error:
                raise RuntimeError(session.home_error)
    finally:
        if listener:
            listener.stop()
        if graded is not None:
            if graded.get("return_status") == "returning":
                graded["return_status"] = "interrupted"
            write_scores(config.root, service, trials)
        if active is not None:
            active.update(session.trial_metrics)
            active.setdefault("return_status", "not_started")
            active.update(outcome="interrupted", frames=session.frame_count)
            try:
                if not save_started and session.frame_count and dataset.has_pending_frames():
                    session.phase = "saving"
                    dataset.save_episode()
                    active["episode_index"] = dataset.num_episodes-1
            except Exception as error:
                active["save_error"] = str(error)
                raise
            finally:
                write_scores(config.root, service, trials)
        if dataset.has_pending_frames():
            dataset.clear_episode_buffer()
