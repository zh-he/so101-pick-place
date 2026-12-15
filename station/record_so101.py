"""在当前已标定的 SO-101 主从臂上本地采集示范。"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import sysconfig
import time
from datetime import datetime

import psutil
from settings import value
from so101_episode_control import ARM_START_TOLERANCE, GRIPPER_START_TOLERANCE, QUICK_START_SECONDS, SETUP_SECONDS, play_cue
from so101_follow_trial import BASE, joint_limits, run_trial, selected_limit


TASK = "pick up the object and put it in the storage box"
DATASETS = Path(__file__).resolve().parent / "datasets"
EPISODES_PER_BATCH = 50


def record_args(root, shoulder=BASE, episodes=EPISODES_PER_BATCH, *, top_index=1, wrist_index=2):
    if top_index < 0 or wrist_index < 0 or top_index == wrist_index:
        raise ValueError("顶部和腕部相机须使用两个不同的非负设备编号。")
    # DirectShow device order matches the two USB views checked on this station.
    cameras = {
        name: {"type": "opencv", "index_or_path": index, "backend": 700, "fourcc": "MJPG",
               "width": 640, "height": 480, "fps": 30}
        for name, index in (("top", top_index), ("wrist", wrist_index))
    }
    return [
        "--robot.type=so101_follower", "--robot.port=" + value("follower_port", "COM5"), "--robot.id=" + value("follower_id", "follower_v4"),
        f"--robot.max_relative_target={json.dumps(joint_limits(shoulder))}",
        "--teleop.type=so101_leader", "--teleop.port=" + value("leader_port", "COM6"), "--teleop.id=" + value("leader_id", "leader_v2"),
        f"--robot.cameras={json.dumps(cameras)}",
        "--display_data=true", "--play_sounds=false",
        # Draccus reads YAML scalars. Quote literal paths so a space followed by # is not a comment.
        f"--dataset.repo_id=local/{root.name}", f"--dataset.root={json.dumps(str(root), ensure_ascii=False)}",
        f"--dataset.single_task={TASK}", f"--dataset.num_episodes={episodes}",
        "--dataset.episode_time_s=60", f"--dataset.reset_time_s={SETUP_SECONDS}", "--dataset.fps=30",
        "--dataset.streaming_encoding=true", "--dataset.rgb_encoder.vcodec=h264",
        "--dataset.encoder_threads=2", "--dataset.no_stamp=true", "--dataset.push_to_hub=false",
    ]


def close_standalone_preview():
    if sys.platform != "win32":
        return
    user32 = ctypes.windll.user32
    user32.FindWindowW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]
    user32.FindWindowW.restype = ctypes.c_void_p
    user32.PostMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t]
    user32.IsWindow.argtypes = [ctypes.c_void_p]
    for title in ("LeRobot | USB HD Camera 1 | Esc to close", "SO-101 | USB HD Camera | 手动对焦",
                  "SO-101 | 顶部和腕部相机实时预览"):
        hwnd = user32.FindWindowW(None, title)
        if not hwnd:
            continue
        user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE releases the camera in the preview's finally block.
        for _ in range(30):
            if not user32.IsWindow(hwnd):
                break
            time.sleep(0.1)


def conflicting_capture():
    ports = [value("follower_port","COM5").upper(),value("leader_port","COM6").upper()]
    entries = {"lerobot-teleoperate", "lerobot-record", "lerobot_teleoperate", "lerobot_record",
               "so101_episode_control"}
    for process in psutil.process_iter(["name", "cmdline"]):
        if (process.info["name"] or "").lower() not in {
            "python.exe", "pythonw.exe", "lerobot-teleoperate.exe", "lerobot-record.exe"
        }:
            continue
        args = process.info["cmdline"] or []
        if process.pid == os.getpid():
            continue
        if "--test-follow" in args and any(Path(arg).name.lower() == "record_so101.py" for arg in args[:5]):
            return process.pid, "/".join(ports)
        commands = {Path(arg).name.lower().removesuffix(".exe").removesuffix(".py").split(".")[-1]
                    for arg in args[:5]}
        if commands & entries:
            for port in re.findall(r"--(?:robot|teleop)\.port(?:=|\s+)(COM\d+)\b", " ".join(args), re.I):
                if port.upper() in ports:
                    return process.pid, port.upper()
    return None


def wait_for_operator():
    while True:
        choice = input("直接按 Enter 准备开录，输入 S 后按 Enter 试听，或按 Ctrl+C 退出：").strip().lower()
        if not choice:
            return
        if choice == "s":
            print("试听开录音（低 → 高）", flush=True)
            play_cue("start")
            time.sleep(0.5)
            print("试听结束音（高 → 低）", flush=True)
            play_cue("end")


def follow_recorder_log(stream, recorder):
    # The viewer can outlive the recorder and keep its output handle open.
    pending = bytearray()
    exited = False
    while True:
        line = stream.readline()
        if line:
            pending.extend(line)
            if pending.endswith(b"\n"):
                yield pending.decode("utf-8", errors="replace").replace("\r\n", "\n")
                pending.clear()
        elif exited:
            if pending:
                yield pending.decode("utf-8", errors="replace")
            return
        elif recorder.poll() is not None:
            exited = True  # Read once more after observing exit to drain the final write.
        else:
            time.sleep(0.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=EPISODES_PER_BATCH, help="本批要保存的示范条数")
    parser.add_argument("--top-index", type=int, default=1, help="顶部相机的 DirectShow 编号（默认 1）")
    parser.add_argument("--wrist-index", type=int, default=2, help="腕部相机的 DirectShow 编号（默认 2）")
    parser.add_argument("--test-follow", action="store_true", help="比较肩部两种跟随设置，不写入示范")
    options = parser.parse_args()
    if options.episodes < 1:
        parser.error("--episodes 必须是正整数")
    if options.test_follow:
        if conflict := conflicting_capture():
            print(f"请先退出占用 {conflict[1]} 的 LeRobot 进程（PID {conflict[0]}），再试跟随。")
            return 1
        run_trial()
        return 0
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetConsoleTitleW("SO-101 | 本地示范采集")
    root = DATASETS / datetime.now().strftime("so101_pick_place_top_wrist_%Y%m%d_%H%M%S_%f")
    shoulder = selected_limit()
    try:
        args = record_args(root, shoulder, options.episodes, top_index=options.top_index, wrist_index=options.wrist_index)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"任务：{TASK}\n主臂 {value('leader_port','COM6')} / {value('leader_id','leader_v2')}，"
          f"从臂 {value('follower_port','COM5')} / {value('follower_id','follower_v4')}。")
    print(f"顶部相机 top = {options.top_index}，腕部相机 wrist = {options.wrist_index}，两路均为 640×480、30 fps。")
    print(f"本批 {options.episodes} 条，每条最多 60 秒，只保存到本机。")
    print("每条开录响低→高两声。轻按键盘 → 结束本条时响高→低两声，保存成功会另行显示。")
    print(f"保存目录：{root}")
    print("如果另一个终端还在运行 lerobot-teleoperate，请先在那里按 Ctrl+C。")
    print(f"本次每步相对目标上限：肩部抬升 {shoulder:g}°，其余臂关节 10°，夹爪 10 个百分点。")
    print("完成示范后轻按 → 并松开。看到【手动复位】就可以移动主臂带从臂返回，复位动作不写入示范。")
    print(f"保存满 {QUICK_START_SECONDS} 秒，摆好物体后再按一次 → 可提前开录。未按键则在 {SETUP_SECONDS} 秒后对齐自动开录。")
    print(f"开录前五个臂关节各允许相差 {ARM_START_TOLERANCE:g}°，夹爪允许相差 {GRIPPER_START_TOLERANCE:g} 个百分点，"
          "保持对齐 0.6 秒。60 秒到时自动结束本条。Esc 结束本批。")
    # Optional desktop launch acknowledgement. Direct execution needs no environment variables.
    ready_file = os.environ.pop("SO101_DESKTOP_READY", None)
    if ready_file:
        Path(ready_file).write_text(str(root), encoding="utf-8")
    wait_for_operator()
    while conflict := conflicting_capture():
        print(f"采集尚未开始。已有 LeRobot 进程 PID {conflict[0]} 使用 {conflict[1]}。")
        input("请先在旧遥操作或录制终端按 Ctrl+C，等它退出，再回此处按 Enter 重试。")
    close_standalone_preview()
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    if os.name == "nt":
        # Rerun locates its viewer on PATH, even when Python was started by absolute path.
        env["PATH"] = sysconfig.get_path("scripts") + os.pathsep + env.get("PATH", "")
    # Keep stdin attached to the operator's terminal for interactive control.
    root.parent.mkdir(parents=True, exist_ok=True)
    log_path = root.with_suffix(".log")
    with log_path.open("xb") as log, subprocess.Popen(
        [sys.executable, "-u", str(Path(__file__).with_name("so101_episode_control.py")),
         *args],
        stdout=log, stderr=subprocess.STDOUT, env=env,
    ) as recorder, log_path.open("rb") as stream:
        hide_clamp_details = False
        clamp_notice_shown = False
        for line in follow_recorder_log(stream, recorder):
            if "Relative goal position magnitude had to be clamped" in line:
                hide_clamp_details = True
                if not clamp_notice_shown:
                    print("提示：部分关节目标触发了每步位置限制，详情见本次日志。", flush=True)
                    clamp_notice_shown = True
                continue
            if hide_clamp_details and line.lstrip().startswith(("{", "'", '"', "}")):
                continue
            hide_clamp_details = False
            # Stock phase logs precede alignment and saving. The worker announces actual transitions.
            if re.search(r"\bRecording episode \d+\s*$|Reset the environment\s*$", line):
                continue
            print(line, end="", flush=True)
            if "【正在录制 第" in line:
                clamp_notice_shown = False
        code = recorder.wait()
    info = root / "meta" / "info.json"
    if info.is_file():
        stats = json.loads(info.read_text(encoding="utf-8"))
        print(f"已保存 {stats.get('total_episodes', 0)} 条，{stats.get('total_frames', 0)} 帧。")
    if code:
        print(f"采集程序异常退出，退出码 {code}。完整日志：{log_path}")
    print(f"数据集位置：{root}")
    return code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n已退出。")
        raise SystemExit(130)
