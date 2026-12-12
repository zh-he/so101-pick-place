"""Operator controls for this Windows SO-101 station and its LeRobot recorder."""
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple


JOINTS = ("shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
          "wrist_flex.pos", "wrist_roll.pos", "gripper.pos")
SETUP_SECONDS = 20
QUICK_START_SECONDS = 5
ARM_START_TOLERANCE = 15.0
GRIPPER_START_TOLERANCE = 10.0
ALIGNMENT_HOLD_SECONDS = 0.6
START_TOLERANCES = {k: GRIPPER_START_TOLERANCE if k == "gripper.pos" else ARM_START_TOLERANCE for k in JOINTS}
CUE_NOTES = {"start": (740, 1175), "end": (1175, 587)}
# Keep fast back-to-back cues in order without blocking the 30 Hz recording loop.
_speaker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="so101-sound")


def banner(message):
    print(f"\n{'=' * 56}\n{message}\n{'=' * 56}", flush=True)


def play_cue(kind):
    import winsound

    first, second = CUE_NOTES[kind]
    try:
        winsound.Beep(first, 160)
        time.sleep(0.06)
        winsound.Beep(second, 240)
    except RuntimeError:
        try:
            winsound.MessageBeep(winsound.MB_ICONASTERISK if kind == "start" else winsound.MB_ICONEXCLAMATION)
        except RuntimeError:
            logging.warning("无法播放提示音，请查看终端状态并检查 Windows 声音输出。")


def start_signal(number):
    _speaker.submit(play_cue, "start")
    banner(f"● 【正在录制 第 {number} 条】  现在操作主臂。完成后轻按一次 →。")


def end_signal(number):
    _speaker.submit(play_cue, "end")
    banner(f"■ 【第 {number} 条采样结束】")


def positions(values):
    pose = {k: float(values[k]) for k in JOINTS}
    if not all(map(math.isfinite, pose.values())):
        raise ValueError("读取到无效的关节位置")
    return pose


class AlignmentReading(NamedTuple):
    leader: dict[str, float]
    follower: dict[str, float]
    worst: str
    within_limits: bool
    held_s: float
    sampled_at: float
    final_reset: bool


class EpisodeControl:
    def __init__(self, record_loop):
        self.record_loop = record_loop
        self.events = dict(exit_early=False, stop_recording=False, rerecord_episode=False)
        self.phase = "setup"
        self.reset_since = 0.0
        self.quick_requested = False
        self.has_next = False
        self.alignment = None

    def key(self, name):
        if self.events["stop_recording"]:
            return
        if name in ("esc", "q"):
            self.events.update(stop_recording=True, exit_early=True)
        elif self.phase == "recording" and name in ("right", "n", "left", "r"):
            self.phase = "finishing"
            self.events.update(rerecord_episode=name in ("left", "r"), exit_early=True)
        elif self.phase == "reset" and name in ("right", "n"):
            if time.monotonic() - self.reset_since >= QUICK_START_SECONDS:
                self.quick_requested = True

    def listener(self):
        from pynput import keyboard

        held = set()

        def press(key):
            if key not in held:
                held.add(key)
                self.key((getattr(key, "name", None) or getattr(key, "char", "") or "").lower())

        def release(key):
            held.discard(key)

        listener = keyboard.Listener(on_press=press, on_release=release)
        listener.start()
        listener.wait()
        return listener, self.events

    def follower_pose(self):
        return positions(self.robot.get_observation())

    def wait_for_alignment(self, leader, *, resetting=False, final=False, follow_during_reset=True):
        self.alignment = None
        if not resetting:
            self.phase = "setup"
        stable_since = None
        next_hint = 0
        shortcut_shown = False
        if resetting and self.display_mode:
            from lerobot.utils.visualization_utils import log_visualization_data

        while not self.events["stop_recording"]:
            tick = time.monotonic()
            observation = self.robot.get_observation()
            actual = positions(observation)
            master = positions(leader.get_action())
            if self.events["stop_recording"]:
                return None
            eligible = True
            if resetting:
                if follow_during_reset:
                    sent = self.robot.send_action(master)
                if follow_during_reset and self.display_mode:
                    log_visualization_data(self.display_mode, observation, sent, self.compress_images)
                elapsed = time.monotonic() - self.reset_since
                eligible = self.quick_requested or elapsed >= SETUP_SECONDS
                if not shortcut_shown and elapsed >= QUICK_START_SECONDS:
                    print("【可提前结束复位】轻按 → 收尾。" if final else "【可提前开录】摆好后轻按 →。", flush=True)
                    shortcut_shown = True
                if final and eligible:
                    return actual

            # Compare the gripper in percentage points and the other five joints in degrees.
            errors = {k: abs(actual[k] - master[k]) / START_TOLERANCES[k] for k in JOINTS}
            worst = max(errors, key=errors.get)
            aligned = errors[worst] <= 1
            if aligned:
                stable_since = tick if stable_since is None else stable_since
            else:
                stable_since = None
            held_s = tick - stable_since if stable_since is not None else 0.0
            self.alignment = AlignmentReading(master, actual, worst, aligned, held_s, tick, final)
            if aligned and eligible and held_s >= ALIGNMENT_HOLD_SECONDS and not final:
                return actual
            if not aligned and eligible and not final and tick >= next_hint:
                tolerance = START_TOLERANCES[worst]
                print(f"等待主臂对齐：{worst} 主臂 {master[worst]:.1f}，从臂 {actual[worst]:.1f}，"
                      f"允许相差 {tolerance:g}。", flush=True)
                next_hint = tick + 3
            period = 1 / self.fps if resetting else 0.05
            time.sleep(max(0, period - (time.monotonic() - tick)))
        return None

    def loop(self, *, robot, teleop, dataset=None, **options):
        # Native calls its reset loop before committing the episode. Defer teleoperation
        # to the save callback so the five-second clock begins after a successful save.
        if dataset is None:
            self.has_next = True
            return
        self.has_next = False
        self.robot = robot
        self.leader = teleop
        self.fps = options.get("fps", 30)
        self.display_mode = options.get("display_mode") if options.get("display_data") else None
        self.compress_images = options.get("display_compressed_images", False)
        if self.phase != "ready" and not self.events["stop_recording"]:
            banner("【准备】手动把主臂对到从臂，保持 0.6 秒。听到双音后开始操作。")
            self.wait_for_alignment(teleop)
        if self.events["stop_recording"]:
            self.events["rerecord_episode"] = True
            return
        self.events["exit_early"] = False
        self.phase = "recording"
        number = dataset.num_episodes + 1
        start_signal(number)
        self.record_loop(robot=robot, teleop=teleop, dataset=dataset, **options)
        self.phase = "finishing"
        end_signal(number)
        if not dataset.has_pending_frames():
            print("本条还没有采到帧，将跳过空条。", flush=True)
            self.events["rerecord_episode"] = True
            return
        if not self.events["stop_recording"]:
            try:
                self.robot.send_action(self.follower_pose())  # Hold only during the save.
            except Exception:
                logging.exception("无法让从臂保持当前位置，结束本批采集")
                self.events["stop_recording"] = True

    def manual_reset(self, *, final=False):
        if self.events["stop_recording"]:
            return
        self.quick_requested = False
        self.reset_since = time.monotonic()
        self.phase = "reset"
        if final:
            banner("【最后一条已保存，手动复位】从臂跟随主臂。5 秒后按 → 结束，或等 20 秒自动结束。Esc 可立即退出。")
        else:
            banner("【手动复位】从臂跟随主臂。5 秒后轻按 → 提前开录，或等 20 秒自动开录。Esc 结束本批。")
        try:
            if self.wait_for_alignment(self.leader, resetting=True, final=final) is not None:
                self.phase = "ready"
        except Exception:
            self.events["stop_recording"] = True
            logging.exception("手动复位中断，结束本批采集")


def run(session=None, config=None, on_frame=None):
    from lerobot.scripts import lerobot_record as native

    if session is None:
        session = EpisodeControl(native.record_loop)
    originals = native.record_loop, native.init_keyboard_listener, native.LeRobotDataset

    class LocalDataset(native.LeRobotDataset):
        if on_frame is not None:
            def add_frame(self, frame):
                super().add_frame(frame)
                on_frame(frame)

        def save_episode(self, *args, **kwargs):
            super().save_episode(*args, **kwargs)
            print(f"【第 {self.num_episodes} 条已保存】", flush=True)
            session.manual_reset(final=not session.has_next)

        def clear_episode_buffer(self, *args, **kwargs):
            super().clear_episode_buffer(*args, **kwargs)
            session.manual_reset()

    # This dedicated worker keeps upstream connection, recording, saving and cleanup.
    native.record_loop = session.loop
    native.init_keyboard_listener = session.listener
    native.LeRobotDataset = LocalDataset
    try:
        if config is None:
            return native.main()
        return native.record(config)
    finally:
        native.record_loop, native.init_keyboard_listener, native.LeRobotDataset = originals


if __name__ == "__main__":
    run()
