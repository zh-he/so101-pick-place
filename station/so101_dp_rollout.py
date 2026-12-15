"""SO-101 scored trials for ACT, DP and remote pi0.5. Existing station safeguards apply."""
import json
import time
from pathlib import Path
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import numpy as np
from act_ensemble import ActEnsemble, DECAY, ensemble_window

from so101_dp60k import COTRAIN, COTRAIN_ENDPOINT, FAST, ORIGINAL, LOCAL8, TRIM, ACT_MODELS, LOCAL, LOCAL_ENDPOINT, JOINTS, SSH_ENDPOINT, PI05, PI05_TASK, connect_policy
from policy_options import default_path
from so101_dp60k import execution_limit
from so101_episode_control import positions
from so101_policy_sr import SEMANTICS, run_scored_trials
from camera_pair import verify_config, verify_indices


def run_dp_take(session, cfg, robot, dataset, pool, predict, fast):
    from lerobot.utils.feature_utils import build_dataset_frame

    period = 1 / session.fps
    deadline = time.monotonic() + cfg.dataset.episode_time_s
    last_goal = None
    previous = None
    future = None
    actions = deque()
    ensemble = ActEnsemble(session.chunk_steps) if getattr(session, "act_ensemble", False) else None
    stale_count = 0
    age_limit = 1.5 if fast else 6.0
    delays = []
    executed = 0
    rejected = 0
    overlap_steps = 0
    handoffs = 0
    prefix = []
    prefix_clipped = False
    requested = 0.0
    source = None
    issued_at = 0
    normal_exit = False
    session.return_hold = None

    def finished():
        return session.shutdown.is_set() or session.events["exit_early"] or time.monotonic() >= deadline

    try:
        while not finished():
            tick = time.monotonic()
            obs = robot.get_observation()
            if finished():
                break
            if last_goal is None:
                last_goal = robot.send_action(positions(obs))
            if future is not None and future.done() and (not actions or future.exception() is not None):
                chunk = future.result()
                future = None
                age = time.monotonic() - requested
                session.latency_ms = round(age * 1000)
                delays.append(session.latency_ms)
                skipped = executed - issued_at
                expected = last_goal if skipped else source
                drift = max(abs(obs[j] - expected[j]) for j in JOINTS)
                max_age = min(age_limit, len(chunk)*period) if skipped else age_limit
                if age <= max_age and drift <= 3 and not prefix_clipped and skipped == len(prefix):
                    if ensemble is not None:
                        actions.extend(ensemble.accept(executed, chunk))
                    else:
                        actions.extend(chunk[skipped:skipped+session.chunk_steps])
                    overlap_steps += skipped
                    handoffs += int(skipped > 0)
                    stale_count = 0
                else:
                    if ensemble is not None:
                        ensemble.clear()
                    rejected += 1
                    stale_count += 1
                    if stale_count >= 3:
                        raise RuntimeError("连续三次动作已过时或从臂位置偏离，已结束本批。")
            # Commit the remaining commands before requesting the continuation.
            # Reserve at least half of the eight-step prediction for fresh actions.
            lead = 0
            if session.rtc_enabled and delays and delays[-1] < max(8,session.chunk_steps)*1000*period:
                limit = session.chunk_steps // 2 if getattr(session, "rtc_mode", "") == "guided" else 4
                lead = min(limit, max(1, int(np.ceil(delays[-1]/(1000*period)))))
            if future is None and previous is not None and len(actions) <= lead:
                source = positions(obs)
                issued_at = executed
                prefix = [a.tolist() for a in actions]
                prefix_clipped = False
                requested = time.monotonic()
                if prefix:
                    future = pool.submit(predict, (previous, obs), 10, prefix)
                else:
                    future = pool.submit(predict, (previous, obs), 10)
            if actions:
                if finished():
                    break
                goal = dict(zip(JOINTS, actions.popleft().tolist(), strict=True))
                last_goal = robot.send_action(goal)
                if prefix and future is not None:
                    prefix_clipped |= any(abs(last_goal[j]-goal[j]) > 0.1 for j in JOINTS)
                executed += 1
            frame = {**build_dataset_frame(dataset.features, obs, "observation"),
                     **build_dataset_frame(dataset.features, last_goal, "action"),
                     "task": cfg.dataset.single_task}
            dataset.add_frame(frame)
            session.sample(frame)
            previous = obs
            session.shutdown.wait(max(0, tick + period - time.monotonic()))
        normal_exit = not session.shutdown.is_set()
    finally:
        session.trial_metrics = dict(policy_steps=executed, rejected_chunks=rejected,
                                     rtc_handoffs=handoffs, rtc_overlap_steps=overlap_steps,
                                     median_chunk_ms=float(np.median(delays)) if delays else None)
        if ensemble is not None:
            session.trial_metrics["ensemble_planned_steps"] = ensemble.merged_steps
        # Drop pending actions on every exit, including an early end during inference.
        if future is not None:
            future.cancel()
        if last_goal is not None and robot.is_connected:
            hold = positions(robot.get_observation())
            if normal_exit and not session.shutdown.is_set():
                # Keep the small pitch-axis preload during transfer to the return controller.
                for j in JOINTS[1:4]:
                    hold[j] += float(np.clip(last_goal[j]-hold[j], -2., 2.))
                session.return_hold = robot.send_action(hold)
            else:
                robot.send_action(hold)


def run_dp_evaluation(session, cfg, deployment, semantics, *, preview=None):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.robots.so_follower import SO101Follower
    from lerobot.utils.feature_utils import hw_to_dataset_features

    if deployment not in (FAST, ORIGINAL, LOCAL, LOCAL8, PI05, COTRAIN, *ACT_MODELS, TRIM) or semantics != SEMANTICS:
        raise ValueError("未知策略或动作单位。")
    pi05 = deployment in (PI05, COTRAIN)
    act = deployment in ACT_MODELS
    limit = execution_limit(act=act, pi05=pi05)
    if type(session.chunk_steps) is not int or not 1 <= session.chunk_steps <= limit:
        raise ValueError(f"每次执行步数须为 1–{limit}。")
    fast = deployment != ORIGINAL
    profile = getattr(session,"policy",None)
    local = profile.route is None if profile else act or deployment in (LOCAL, LOCAL8, TRIM)
    if profile and (profile.model != deployment or profile.options.checkpoint != session.checkpoint):
        raise ValueError("当前选中的策略与待加载模型不一致。")
    if act and session.rtc_enabled:
        raise ValueError("ACT 不使用 RTC。")
    ensemble = getattr(session, "act_ensemble", False)
    if ensemble and not act:
        raise ValueError("时间集成仅适用于 ACT。")
    samples = getattr(session, "inference_steps", None)
    task = getattr(session, "task_prompt", PI05_TASK)
    options = dict(local=local, act=act, route=profile.route if profile else None,
                   trim=deployment == TRIM, cotrain=deployment == COTRAIN,
                   pi05=pi05, rtc=session.rtc_enabled, ddim_steps=samples or (8 if deployment == LOCAL8 else 16),
                   checkpoint=getattr(session, "checkpoint", ""), flow_steps=samples if pi05 else None, task=task,
                   output_steps=session.chunk_steps if pi05 or act else max(8, session.chunk_steps))
    if act and not options["checkpoint"]:
        options["checkpoint"] = default_path(deployment)
    if ensemble:
        config = json.loads((Path(options["checkpoint"]) / "config.json").read_text(encoding="utf-8"))
        options["output_steps"] = ensemble_window(config["chunk_size"], session.chunk_steps)
    with ExitStack() as stack:
        predict, info = stack.enter_context(connect_policy(fast, session.shutdown.is_set, **options))
        session.rtc_mode = info.get("rtc_mode", "prefix_inpainting" if session.rtc_enabled else "off")
        warm = {**dict.fromkeys(JOINTS, 0.), **{c: np.zeros((480,640,3),np.uint8) for c in ("top","wrist")}}
        first = predict((warm, warm), 45)
        if session.rtc_mode == "guided" and session.chunk_steps > 1:
            overlap = min(4, session.chunk_steps // 2)
            predict((warm, warm), 45, first[-overlap:].tolist())
        if session.shutdown.is_set():
            return
        # Keep the UI camera-only feed alive throughout model loading and warmup.
        if preview is not None:
            preview.release_for_session()
        # Re-enumerate after closing the preview and before opening hardware.
        indices = verify_config(cfg.robot.cameras)
        if session.shutdown.is_set():
            return
        robot = SO101Follower(cfg.robot)
        try:
            robot.connect(calibrate=False)
        except BaseException:
            for cam in robot.cameras.values():
                if cam.is_connected:
                    cam.disconnect()
            if robot.bus.is_connected:
                robot.bus.disconnect()
            raise
        stack.callback(robot.disconnect)
        verify_indices(indices)
        if not robot.is_calibrated or tuple(robot.action_features) != JOINTS or not cfg.robot.use_degrees:
            raise RuntimeError(f"从臂标定、关节顺序或单位与 {deployment} 不匹配。")
        session.robot = robot
        session.home = None  # set from the first trial's measured start pose
        session.fps = cfg.dataset.fps
        features = {**hw_to_dataset_features(robot.action_features, "action"),
                    **hw_to_dataset_features(robot.observation_features, "observation")}
        ds = cfg.dataset
        dataset = LeRobotDataset.create(ds.repo_id, ds.fps, root=ds.root, robot_type=robot.robot_type,
                                        features=features, streaming_encoding=ds.streaming_encoding,
                                        rgb_encoder=ds.rgb_encoder, encoder_threads=ds.encoder_threads)
        stack.callback(dataset.finalize)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        service = dict(endpoint=LOCAL_ENDPOINT if local else SSH_ENDPOINT, deployment=deployment, semantics=semantics,
                       artifact=info["checkpoint"], sampler=info["sampler"],
                       gpu=info.get("gpu"), execution_steps=session.chunk_steps, model_horizon=info.get("horizon",16),
                       rtc=session.rtc_mode)
        service.update(n_obs_steps=1 if pi05 or act else 2, camera_indices=indices)
        if act:
            service["temporal_ensemble"] = ensemble
            if ensemble:
                service.update(ensemble_window=options["output_steps"], ensemble_decay=DECAY)
        if samples is not None:
            service["inference_steps"] = samples
        if deployment == COTRAIN:
            service["endpoint"] = COTRAIN_ENDPOINT
        if profile:
            service.update(endpoint=profile.endpoint, deployment=profile.name, policy_type=profile.kind)
        if pi05:
            service.update(task_prompt=task, n_obs_steps=1)
            ds.single_task = task
        run_scored_trials(session, ds, dataset, robot, service,
                          lambda: run_dp_take(session, cfg, robot, dataset, pool, predict, fast))
