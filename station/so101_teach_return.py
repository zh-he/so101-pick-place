"""Operator-led return demonstration. This mode never runs the policy or auto-home."""
import json
import os
import threading
import time
import tkinter as tk
from contextlib import ExitStack
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from queue import Empty, Full, Queue
from tempfile import TemporaryDirectory
from tkinter import ttk

from so101_episode_control import JOINTS, positions
from so101_return import policy_home
from so101_station_view import CameraPane, FONT, INK, MUTED, PAPER

ROUTES = Path(__file__).resolve().parent / "return_demonstrations"
CAMERAS = ("top", "wrist")


def encode_views(directory, frames, errors):
    """Write both camera views off the arm-control thread."""
    try:
        import av

        with ExitStack() as stack:
            clips = []
            for camera in CAMERAS:
                file = stack.enter_context(av.open(str(directory/f"{camera}.mp4"), "w"))
                stream = file.add_stream("libx264", rate=15, options={"preset": "ultrafast", "crf": "21"})
                stream.width, stream.height, stream.pix_fmt = 640, 480, "yuv420p"
                stream.codec_context.time_base = Fraction(1, 1000)
                clips.append((file, stream))
            for milliseconds, images in iter(frames.get, None):
                for (file, stream), image in zip(clips, images, strict=True):
                    frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                    frame.pts, frame.time_base = milliseconds, Fraction(1, 1000)
                    file.mux(stream.encode(frame))
            for file, stream in clips:
                file.mux(stream.encode())
    except Exception as error:
        errors.append(error)


def teach(robot, leader, home, source, commands, stop, publish, directory=ROUTES, *, video=False):
    phase = "align"
    rows = []
    stable = None
    started = None
    following = False
    return_start = None
    leader_rows = []
    fps = 0.
    previous_tick = None
    next_image = 0.
    dropped = 0
    frames = Queue(maxsize=30)
    encoder = None
    errors = []
    temporary = None
    try:
        while not stop.is_set():
            tick = time.monotonic()
            obs = robot.get_observation()
            pose = positions(obs)
            master = positions(leader.get_action())
            images = tuple(obs[c] for c in CAMERAS)
            if previous_tick is not None:
                fps = .9*fps + .1/max(.001,tick-previous_tick)
            previous_tick = tick
            try:
                command = commands.get_nowait()
            except Empty:
                command = None
            ready = False
            if phase == "align":
                limits = {j: (5. if j == "gripper.pos" else 3.) for j in JOINTS}
                worst = max(JOINTS, key=lambda j: abs(master[j]-pose[j])/limits[j])
                aligned = abs(master[worst]-pose[worst]) <= limits[worst]
                stable = (tick if stable is None else stable) if aligned else None
                ready = aligned and tick-stable >= .6
                tip = f"对齐主臂　{worst}　主臂 {master[worst]:.1f} / 从臂 {pose[worst]:.1f}"
                if ready and command == "align":
                    phase = "position"
                    following = True
            if phase == "position":
                tip = "从臂正在跟随。摆到抓取任务的起始姿态，再开始录制。"
                ready = True
                if command == "position":
                    phase = "record"
                    started = tick
                    directory.mkdir(parents=True, exist_ok=True)
                    temporary = TemporaryDirectory(prefix=".recording_",dir=directory)
                    if video:
                        encoder = threading.Thread(target=encode_views, args=(Path(temporary.name), frames, errors))
                        encoder.start()
            if phase == "record":
                rows.append([tick-started, *pose.values()])
                leader_rows.append(list(master.values()))
                if command == "mark" and return_start is None:
                    return_start = len(rows)-1
                if encoder is not None and tick >= next_image:
                    try:
                        frames.put_nowait((round((tick-started)*1000), images))
                    except Full:
                        dropped += 1
                    next_image = tick+1/16
                if errors:
                    raise RuntimeError(f"双相机录像失败：{errors[0]}")
                error = max(JOINTS[:-1], key=lambda j: abs(pose[j]-home[j]))
                part = "抓取与放置" if return_start is None else "复位"
                tip = (f"正在记录{part}　{tick-started:.1f} 秒　距第 30 条起点的最大臂关节差 "
                       f"{error} {abs(pose[error]-home[error]):.1f}°")
                ready = len(rows) >= 2
                if ready and command == "record" and not stop.is_set():
                    robot.send_action(pose)
                    following = False
                    publish("saving","正在保存示范与双相机录像…",False)
                    if encoder is not None:
                        while encoder.is_alive():
                            try:
                                frames.put(None,timeout=.1)
                                break
                            except Full:
                                pass
                        encoder.join()
                        if errors:
                            raise RuntimeError(f"双相机录像失败：{errors[0]}")
                    record = dict(joints=list(JOINTS), units=["deg"]*5+["percent"],
                                  columns=["elapsed_s", *JOINTS], follower="follower_v4", leader="leader_v2",
                                  home_source=source, home=home, observations=rows,
                                  leader_targets=leader_rows, return_start_frame=return_start,
                                  return_start_s=rows[return_start][0] if return_start is not None else None,
                                  video_frames_dropped=dropped)
                    folder = Path(temporary.name)
                    with (folder/"episode.json").open("x", encoding="utf-8") as f:
                        json.dump(record, f, ensure_ascii=False, allow_nan=False)
                    output = directory/datetime.now().strftime("episode_%Y%m%d_%H%M%S_%f")
                    folder.rename(output)
                    return output/"episode.json"
            if following and not stop.is_set():
                # Same command path as the original demonstration recorder. The
                # follower retains its configured max_relative_target protection.
                robot.send_action(master)
                gap = max(abs(master[j]-pose[j]) for j in JOINTS[:-1])
                tip += f"　跟随 {fps:.0f} Hz · 最大臂关节差 {gap:.1f}°"
            publish(phase, tip, ready, images)
            stop.wait(max(0., tick+1/30-time.monotonic()))
    finally:
        try:
            if following and robot.is_connected:
                robot.send_action(positions(robot.get_observation()))
        finally:
            if encoder is not None:
                while encoder.is_alive():
                    try:
                        frames.put(None,timeout=.1)
                        break
                    except Full:
                        pass
                encoder.join()
            if temporary is not None:
                temporary.cleanup()


def show_teaching(parent, station):
    window = tk.Toplevel(parent)
    window.title("SO-101 | 完整示范")
    window.geometry("940x590")
    window.configure(bg=PAPER, padx=18, pady=14)
    window.transient(parent)
    window.grab_set()
    tk.Label(window, text="完整示范 · 抓取到复位", font=(FONT,17,"bold"), fg=INK,bg=PAPER).pack(anchor="w")
    cameras = tk.Frame(window,bg=PAPER)
    cameras.pack(fill="both",expand=True,pady=12)
    views = []
    for i, name in enumerate(("顶部相机","腕部相机"),1):
        pane = CameraPane(cameras,name,"—")
        pane.pack(side="left",fill="both",expand=True,padx=3)
        views.append(pane)
    status = tk.Label(window, anchor="w", wraplength=880, justify="left", bg=PAPER,fg=MUTED,font=(FONT,11))
    status.pack(fill="x",pady=8)
    bar = tk.Frame(window,bg=PAPER)
    bar.pack(fill="x")
    stop = threading.Event()
    commands = Queue()
    state = ("connect","正在连接主从臂与双相机…",False,None)
    def publish(phase, tip, enabled, frames=None):
        nonlocal state
        state = (phase,tip,enabled,frames)
    def worker():
        try:
            import draccus
            from lerobot.scripts.lerobot_record import RecordConfig
            from lerobot.robots.so_follower import SO101Follower
            from lerobot.teleoperators.so_leader import SO101Leader
            from camera_pair import camera_indices, verify_config
            indices = camera_indices()
            cfg = draccus.parse(RecordConfig, args=station.record_args(
                ROUTES, station.selected_limit(), 1, top_index=indices["top"], wrist_index=indices["wrist"]))
            verify_config(cfg.robot.cameras)
            home, source = policy_home()
            with ExitStack() as stack:
                leader, robot = SO101Leader(cfg.teleop), SO101Follower(cfg.robot)
                for device in (leader,robot):
                    if stop.is_set():
                        return
                    device.connect(calibrate=False)
                    stack.callback(device.disconnect)
                    if not device.is_calibrated or not device.config.use_degrees:
                        raise RuntimeError("请核对主从臂的角度模式与现有标定。")
                output = teach(robot,leader,home,source,commands,stop,publish,video=True)
            if output:
                publish("saved","已保存完整示范　"+output.parent.name,True)
            else:
                publish("done","示教已取消",False)
        except Exception as error:
            publish("done",f"示教停止　{error}",False)
    job = threading.Thread(target=worker,name="SO101-return-teacher")
    def close(*_):
        stop.set()
        if job.is_alive():
            status.configure(text="正在停止跟随并释放设备…")
        else:
            window.destroy()
    window.protocol("WM_DELETE_WINDOW",close)
    window.bind("<Escape>",close)
    ttk.Button(bar,text="结束示教",command=close).pack(side="left")
    action = ttk.Button(bar,style="Primary.TButton")
    action.pack(side="right")
    marker_sent = False
    def mark(_=None):
        nonlocal marker_sent
        if state[0] == "record" and not marker_sent and not stop.is_set():
            marker_sent = True
            commands.put("mark")
            marker.state(["disabled"])
        return "break"
    marker = ttk.Button(bar,text="标记复位开始 (M)",command=mark)
    window.bind("<KeyPress-m>",mark)
    window.bind("<KeyPress-M>",mark)
    def refresh():
        if stop.is_set() and not job.is_alive():
            window.destroy()
            return
        phase,tip,enabled,frames = state
        window.title("SO-101 | 完整示范 · "+{"align":"等待对齐","position":"跟随","record":"录制","saving":"保存中","saved":"已保存","done":"已停止"}.get(phase,"连接中"))
        status.configure(text=tip)
        if frames is not None:
            for view,frame in zip(views,frames):
                view.display("live",frame)
        labels = {"align":"开始跟随","position":"开始录制","record":"结束并保存","saved":"打开示教目录"}
        action.configure(text=labels.get(phase,"等待连接"),state="normal" if enabled and not stop.is_set() else "disabled",
                         command=(lambda:os.startfile(ROUTES)) if phase=="saved" else lambda:commands.put(phase))
        if phase == "record":
            if not marker.winfo_manager():
                marker.pack(side="right",padx=8)
            marker.configure(text="已标记复位" if marker_sent else "标记复位开始 (M)",
                             state="disabled" if marker_sent or stop.is_set() else "normal")
        elif marker.winfo_manager():
            marker.pack_forget()
        window.after(90,refresh)
    job.start()
    refresh()
    return window
