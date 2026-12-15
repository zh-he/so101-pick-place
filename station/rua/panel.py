"""Attended Robot-Use Agent handoff. No command file is executed automatically."""

import json
import math
import os
import queue
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from camera_pair import KEYS, camera_indices
from joint_files import check_joint_file, device_file
from PIL import Image
from settings import HERE, save_values, value
from so101_station_view import CameraPane
from studio_i18n import Button, FlatButton, current_language, tr
from studio_theme import ACCENT, FONT, INK, MUTED, PAPER, WHITE
from workbench import DEFAULTS, label

from .kinematics import HZ, cal, eef, require
from .preview import history, historical_preview, preview, read_plan
from .session import Session, serial_for

ROOT = HERE / "rua_sessions"
CALIBRATION = HERE.parent / "real2sim2real" / "stats" / "calibration.json"


def plan_notice(folder, observation):
    """Read only the file envelope. A match is not motion approval or an IK check."""
    try:
        cmd = json.loads(read_plan(folder / "plan.json"))
    except FileNotFoundError:
        return "等待计划"
    except (ValueError, RecursionError):
        return "计划格式有误"
    except (OSError, RuntimeError):
        return "计划暂不可读"
    if (not isinstance(cmd, dict) or set(cmd) != {"obs", "token", "rate", "eef"}
            or type(cmd["obs"]) is not int or not isinstance(cmd["token"], str)
            or not cmd["token"] or type(cmd["rate"]) not in (int, float)
            or not isinstance(cmd["eef"], list) or not cmd["eef"]
            or not all(isinstance(row, list) and len(row) == 6 for row in cmd["eef"])):
        return "计划格式有误"
    if (cmd["obs"], cmd["token"]) != (observation["obs"], observation["token"]):
        return "等待本次计划"
    return "可预览"


def calibration(path, name):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    require(
        data["mount_link"] == "gripper_frame_link" and data.get("robot_id", "follower_v4") == name,
        "外参与从臂 ID 或末端坐标系不匹配，请重新选择标定文件",
    )
    missing = False
    for key, role in (("T_base_topcam", "top"), ("T_mount_wristcam", "wrist")):
        if data[role].get("camera_key"):
            require(cal.matches_camera(role, data[role]["camera_key"]), "标定与当前相机绑定不一致")
        else:
            missing = True
        for matrix, shape in ((data[key], (4, 4)), (data[role]["K"], (3, 3))):
            a = np.asarray(matrix, float)
            require(a.shape == shape and np.isfinite(a).all(), "相机参数不完整")
        require(len(data[role]["D"]) > 0, "缺少畸变参数")
    return data, missing


class Panel:
    def __init__(self, parent, root):
        self.root = root
        self.busy = False
        self.run = None
        self.ready = None
        self.out = None
        self.dialog = None
        self.plan_text = None
        self.job = None
        self.cal_file = Path(value("rua_calibration") or CALIBRATION)
        self.escape = root.bind("<Escape>", self.stop, add="+")
        page = tk.Frame(parent, bg=PAPER, padx=26, pady=16)
        page.grid(sticky="nsew")
        page.columnconfigure(0, weight=1)
        page.rowconfigure(2, weight=1)
        title = tk.Frame(page, bg=PAPER)
        title.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        label(title, "RUA  末端控制", 18, INK, True).pack(side="left")
        self.badge = label(title, "未连接", 10, MUTED)
        self.badge.pack(side="left", padx=16)
        self.frames = {}
        self.pick = ttk.Combobox(title, state="readonly", width=10, font=(FONT, 10))
        self.pick.bind("<<ComboboxSelected>>", self.select_frame)
        self.open_btn = Button(title, text="打开记录", style="Link.TButton", command=self.open_dir)
        self.open_btn.pack(side="right")
        self.history_btn = Button(title, text="回看观测", style="Nav.TButton", command=self.replay)
        self.history_btn.pack(side="right", padx=(6, 8))
        self.cal_btn = Button(title, text="选择外参", style="Nav.TButton", command=self.choose_cal)
        self.cal_btn.pack(side="right")
        row = tk.Frame(page, bg=PAPER)
        row.grid(row=1, column=0, sticky="ew", pady=(0, 13))
        label(row, "任务指令", 10, INK, True).pack(side="left", padx=(0, 12))
        self.task = tk.StringVar(root, value=tr("把紫色方块放进黑色收纳杯"))
        self.task_edited = False
        self.task.trace_add("write", lambda *_: setattr(self, "task_edited", True))
        self.entry = ttk.Entry(row, textvariable=self.task, font=(FONT, 11))
        self.entry.pack(side="left", fill="x", expand=True)
        self.start_btn = Button(row, text="连接并观察", command=self.start, style="Primary.TButton")
        self.start_btn.pack(side="right", padx=(12, 0))
        cameras = tk.Frame(page, bg=PAPER)
        cameras.grid(row=2, column=0, sticky="nsew")
        cameras.rowconfigure(0, weight=1)
        self.views = []
        for i, name in enumerate(("顶部相机", "腕部相机")):
            cameras.columnconfigure(i, weight=1, uniform="view")
            view = CameraPane(cameras, name, "—")
            view.grid(row=0, column=i, padx=(0, 8) if i == 0 else (8, 0), sticky="nsew")
            self.views.append(view)
        bar = tk.Frame(page, bg=WHITE, padx=17, pady=12)
        bar.grid(row=3, column=0, sticky="ew", pady=(12, 0))
        header = tk.Frame(bar, bg=WHITE)
        header.pack(fill="x")
        self.plan_status = label(header, "", 10, ACCENT, True)
        self.plan_status.pack(side="right", padx=(10, 0))
        self.next_check = 0
        self.expiry = None
        self.execute_btn = None
        self.pose = label(header, "末端位姿", 11, INK, True)
        self.pose.pack(side="left", fill="x", expand=True)
        self.pose.bind("<Configure>", lambda e: self.pose.configure(wraplength=max(150, e.width-5)))
        self.tip = label(
            bar, "连接后只读取双相机和从臂状态。将观测交给 Codex，预览目标后再确认执行。", 10, MUTED
        )
        self.tip.pack(fill="x", pady=(5, 0))
        self.tip.bind("<Configure>", lambda e: self.tip.configure(wraplength=max(230, e.width - 5)))
        buttons = tk.Frame(page, bg=PAPER)
        buttons.grid(row=4, column=0, sticky="ew", pady=(12, 0))

        def button(title, command, primary=False, side="left"):
            b = Button(
                buttons, text=title, command=command, style="Primary.TButton" if primary else "TButton"
            )
            b.pack(side=side, padx=(0, 8) if side == "left" else (8, 0))
            return b

        self.copy_btn = button("复制给 Codex", self.copy)
        self.refresh_btn = button("重新观察", lambda: self.send("observe"))
        self.plan_btn = button("预览 EEF", self.preview, True)
        self.stop_btn = FlatButton(
            buttons,
            text="停止发送  Esc",
            bg="#B8424B",
            activebackground="#953441",
            fg=WHITE,
            activeforeground=WHITE,
            bd=0,
            padx=14,
            pady=7,
            font=(FONT, 10, "bold"),
            command=self.stop,
        )
        self.stop_btn.pack(side="right")
        self.finish_btn = button("结束录像", self.finish, side="right")
        self.controls()

    def controls(self):
        def switch(w, on):
            w.configure(state="normal" if on else "disabled")

        waiting = self.busy and self.ready is not None and not self.run.pause.is_set()
        for w in (self.history_btn, self.entry, self.cal_btn, self.start_btn):
            switch(w, not self.busy)
        for w in (self.copy_btn, self.refresh_btn, self.finish_btn):
            switch(w, waiting)
        switch(self.plan_btn, waiting or (not self.busy and self.plan_text is not None))
        self.stop_btn.configure(bg="#B8424B" if self.busy else "#E6EAF3", disabledforeground="#8390A7")
        switch(self.stop_btn, self.busy)
        switch(self.open_btn, self.out is not None)
        replay = not self.busy and bool(self.frames)
        self.start_btn.configure(text="退出回看并连接" if replay else "连接并观察",
                                 style="Nav.TButton" if replay else "Primary.TButton")
        self.next_check = 0
        self.update_plan_state()

    def update_plan_state(self):
        # The indicator checks only the file envelope. IK and approval stay in preview().
        if not self.busy or self.ready is None or self.run.pause.is_set():
            self.plan_status.configure(text="")
            return
        now = time.monotonic()
        left = max(0, math.ceil(75 - (now - self.run.seen)))
        if now < self.next_check and left:
            return
        if self.next_check == float("inf") and not left:
            return
        self.next_check = now + .24 if left else float("inf")
        color = "#A45212" if left <= 15 else ACCENT
        if not left:
            state = "观测已过期 · 请重新观察"
            color = "#AF263B"
            for btn in (self.plan_btn, self.copy_btn):
                btn.configure(state="disabled")
        else:
            state = plan_notice(self.out, self.ready)
            if state in ("计划格式有误", "计划暂不可读"):
                color = "#A45212"
            state = f"{state}   ·   {left} s"
        self.plan_status.configure(text=state, fg=color)
        if self.dialog is not None and self.dialog.winfo_exists() and self.expiry is not None:
            self.expiry.configure(text=f"{left} s" if left else "观测已过期", fg=color)
            if not left and self.execute_btn:
                self.execute_btn.configure(state="disabled")

    def relabel(self):
        if not self.busy and not self.frames and not self.task_edited:
            self.task.set(tr("把紫色方块放进黑色收纳杯"))
            self.task_edited = False
        for view in self.views:
            view.draw()
        if self.dialog is not None and self.dialog.winfo_exists():
            self.dialog.title(tr("RUA · 末端轨迹预览"))
            for column in self.table["columns"]:
                self.table.heading(column, text=tr(column))
            self.table.set(self.table.get_children()[0], "目标", tr("起点"))
            for index, name in enumerate(("俯视   X / Y", "侧视   X / Z")):
                self.graph.itemconfigure(f"axis{index}", text=tr(name))

    def detach(self):
        self.root.unbind("<Escape>", self.escape)
        self.dismiss()
        if self.job:
            self.root.after_cancel(self.job)

    def open_dir(self):
        if self.out and self.out.is_dir():
            os.startfile(self.out)

    def choose_cal(self):
        path = filedialog.askopenfilename(
            parent=self.root,
            title=tr("选择相机外参 calibration.json"),
            initialdir=str(self.cal_file.parent),
            filetypes=[("相机标定", "*.json")],
        )
        if not path:
            return
        try:
            calibration(Path(path), value("follower_id", DEFAULTS["follower_id"]))
            save_values(rua_calibration=path)
            self.cal_file = Path(path)
            self.tip.configure(text=f"已选择外参   {path}")
        except Exception as exc:
            self.tip.configure(text="无法使用这份外参 · " + str(exc))

    def start(self):
        if self.busy:
            return
        try:
            from record_so101 import conflicting_capture

            task = self.task.get().strip()
            require(task, "请填写任务指令")
            require(not conflicting_capture(), "请先退出占用设备的录制进程")
            port = value("follower_port", DEFAULTS["follower_port"])
            name = value("follower_id", DEFAULTS["follower_id"])
            check_joint_file(device_file("follower", name), "follower")
            cfg, legacy = calibration(self.cal_file, name)
            indices = camera_indices()
            serial = serial_for(port)
            bindings = dict(value("rua_devices", {}))
            device = dict(serial=serial, cameras=dict(KEYS))
            require(bindings.get(name, device) == device, "从臂或相机与上次绑定不同，请先核对设备和标定")
            note = (
                "这份外参未记录相机设备标识，请确认两台相机和底座安装位置与标定时一致。\n" if legacy else ""
            )
            if name not in bindings:
                note += "首次使用将记住从臂序列号及两台相机的绑定。\n"
            if not messagebox.askokcancel(
                tr("连接并录像"),
                tr(f"从臂 {name}  ·  {port}  ·  {serial}\n顶部 USB {indices['top']}   /   腕部 USB {indices['wrist']}\n"
                f"外参   {self.cal_file}\n{note}\n请确认设备、工作区及现场断电条件。此步只观察和录像，不使能。"),
                parent=self.root,
                default="cancel",
            ):
                return
            if name not in bindings:
                bindings[name] = device
                save_values(rua_devices=bindings)
            out = ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            out.mkdir(parents=True, exist_ok=False)
            (out / "calibration.json").write_text(
                json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf8"
            )
            run = Session(out, task, (port, name, serial))
            self.dismiss()
            self.out = out
            self.run = run
            self.ready = self.plan_text = None
            self.pick.pack_forget()
            self.frames = {}
            self.busy = True
            for view, role in zip(self.views, ("top", "wrist")):
                view.index = indices[role]
                view.display("waiting")
            self.pose.configure(text="等待末端位姿")
            self.badge.configure(text="连接中")
            self.tip.configure(text="正在核对设备。")
            self.controls()
            threading.Thread(target=run.worker, name="RUA-session").start()
            self.job = self.root.after(70, self.poll)
        except Exception as exc:
            self.busy = False
            self.controls()
            self.tip.configure(text="未连接 · " + str(exc))

    def replay(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(
            parent=self.root,
            title=tr("选择 RUA 会话 actions.jsonl 或观测 obsNN.json"),
            initialdir=str(ROOT if ROOT.is_dir() else HERE),
            filetypes=[(tr("RUA 会话与观测"), "actions.jsonl obs*.json instruction_image_state_eef.jsonl")],
        )
        if not path:
            return
        try:
            frames = history(path)
            self.frames = frames
            self.out = Path(path).parent
            self.pick.configure(values=tuple(frames))
            self.pick.set(next((key for key, (_, act) in frames.items() if act), next(iter(frames))))
            self.pick.pack(side="left")
            self.select_frame()
        except Exception as exc:
            self.tip.configure(text="读取会话失败 · " + str(exc))

    def select_frame(self, event=None):
        if self.busy:
            return
        self.dismiss()
        self.run = None
        self.ready = self.plan_text = None
        try:
            obs, raw = self.frames[self.pick.get()]
            self.task.set(obs["instruction"])
            self.display(obs)
            self.plan_text = raw
            self.badge.configure(text="历史回看 · 仅预览")
            self.tip.configure(
                text="历史记录不会发送到机械臂。" + ("可预览当时的末端轨迹。" if raw else "此帧未记录动作。")
            )
        except Exception as exc:
            self.tip.configure(text="读取观测失败 · " + str(exc))
        self.controls()

    def display(self, obs):
        self.ready = obs
        for view, role in zip(self.views, ("top", "wrist")):
            filename = obs["observation"] + "_" + role + ".png"
            path = self.out / filename
            if not self.busy and not path.is_file():
                path = self.out / "images" / filename
            with Image.open(path) as frame:
                view.display("still", np.array(frame.convert("RGB")))
            view.source.configure(text="观测 " + str(obs["obs"]))
        x, y, z, p, r, g = obs["state"]["eef_mm_deg_pct"]
        self.pose.configure(
            text=f"末端   X {x:.1f}   Y {y:.1f}   Z {z:.1f} mm      俯仰 {p:.1f}°      翻腕 {r:.1f}°      夹爪 {g:.1f}%"
        )

    def copy(self):
        if not self.busy or not self.ready:
            return
        request = self.out / "request.json"
        text = (
            f"请作为 RUA 读取 {request}、同目录本次两张图片和 calibration.json。"
            "仅根据任务、当前图像和状态规划下一段，不使用历史轨迹。"
            "把含本次 obs、token、rate（1–18）、eef 的 JSON 保存为同目录的 plan.json。"
            "eef 为 1–5 行 [基座 x mm,y mm,z mm,俯仰角°,翻腕角°,夹爪开度%]。闭爪与释放单独成段。"
            "只生成计划，等待我在工作台预览和确认，不操作硬件。"
        )
        if current_language() == "en":
            text = (
                f"Act as the Robot-Use Agent. Read {request}, the current two images and calibration.json "
                "from its folder. Plan one segment using the instruction, current images and state only. "
                "Do not use past trajectories. Save plan.json with the current obs, token, rate (1–18) "
                "and eef (1–5 rows of [base x mm, y mm, z mm, pitch deg, roll deg, gripper open %]). "
                "Separate closing and releasing into individual segments. Plan only. Wait for preview "
                "and confirmation in the workbench. Do not operate hardware."
            )
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.tip.configure(
            text="请粘贴到 Codex 会话。生成 plan.json 后点「预览 EEF」。观测超过 75 秒需重新观察。"
        )

    def dismiss(self):
        self.execute_btn = self.expiry = None
        if self.dialog is not None and self.dialog.winfo_exists():
            self.dialog.destroy()
        self.dialog = None

    def send(self, raw):
        if not self.busy or self.ready is None or self.run.pause.is_set():
            return
        self.dismiss()
        self.ready = None
        self.tip.configure(
            text="等待设备响应…" if raw in ("observe", "end", "rest") else "正在核对本段计划，Esc 停止发送。"
        )
        self.run.input.put(raw)
        self.controls()

    def finish(self):
        if self.busy and self.ready:
            if self.run.armed and not messagebox.askokcancel(
                tr("结束录像"),
                tr("仅当已回到起点且夹爪空载时才会关闭扭矩。请确认机械臂已稳定支撑。"),
                parent=self.root,
                default="cancel",
            ):
                return
            self.send("rest" if self.run.armed else "end")

    def stop(self, event=None):
        if self.busy:
            self.run.pause.set()
            self.dismiss()
            self.ready = None
            self.badge.configure(text="正在停止")
            self.tip.configure(text="停止发送指令。电机可能仍在保持姿态，异常请现场断电。")
            self.controls()

    def poll(self):
        self.job = None
        try:
            while True:
                item = self.run.ui.get_nowait()
                if item is None:
                    self.dismiss()
                    self.busy = False
                    self.ready = None
                    self.badge.configure(text="已停止" if self.run.armed else "会话结束")
                    if self.run.armed:
                        self.tip.configure(text="已停止发送，电机可能仍有扭矩。请确保现场安全并检查供电。")
                    elif not self.tip.source_text.startswith("停止"):
                        self.tip.configure(text="已结束，可打开记录查看录像和观测。")
                    for view in self.views:
                        if view.mode == "live":
                            view.display("still")
                        elif view.mode == "waiting":
                            view.display("offline")
                    self.controls()
                    return
                if isinstance(item, tuple):
                    if self.run.pause.is_set():
                        continue
                    try:
                        self.display(item[1])
                        self.controls()
                    except Exception as exc:
                        self.stop()
                        self.tip.configure(text="观测读取失败 · " + str(exc))
                elif item.startswith(("拒绝", "停止", "请先")):
                    self.tip.configure(text=item)
                else:
                    self.badge.configure(text=item)
                    if "等待 EEF" in item and not self.tip.source_text.startswith(("拒绝", "请先")):
                        self.tip.configure(
                            text="将最新观测复制给 Codex，生成 plan.json 后预览。超过 75 秒请重新观察。"
                        )
        except queue.Empty:
            self.update_plan_state()
            self.job = self.root.after(70, self.poll)
            pair = self.run.video.pair
            if self.ready is None and self.run.video.record_motion.is_set() and pair:
                if time.monotonic() - pair[0] < 0.36:
                    for view, frame in zip(self.views, pair[1:]):
                        view.display("live", frame[:, :, ::-1].copy())
                    self.pose.configure(text="正在执行本段 · 完成后更新末端位姿")
                    self.tip.configure(text="Esc 停止发送。电机可能仍有扭矩。")

    def preview(self):
        if not self.ready:
            return
        try:
            if self.busy:
                require(time.monotonic() - self.run.seen < 75, "请先重新观察，再根据新观测生成计划")
                raw = read_plan(self.out / "plan.json")
            else:
                raw = self.plan_text
            targets, rate, path = (preview if self.busy else historical_preview)(self.ready, raw)
            self.show_path(raw, targets, rate, path)
        except FileNotFoundError:
            self.tip.configure(text="尚未找到 plan.json。请先复制给 Codex，等待生成本次计划。")
        except Exception as exc:
            self.tip.configure(text="无法预览 · " + str(exc))

    def show_path(self, raw, targets, rate, path):
        self.dismiss()
        win = self.dialog = tk.Toplevel(self.root, bg=WHITE, padx=20, pady=16)
        win.transient(self.root)
        win.title(tr("RUA · 末端轨迹预览"))
        win.bind("<Escape>", self.stop if self.busy else lambda _: self.dismiss())
        label(
            win,
            f"观测 {self.ready['obs']}    ·    {len(targets)} 个目标    ·    约 {(len(path)-1)/HZ:.1f} 秒    ·    限速 {rate:g}",
            14,
            INK,
            True,
        ).pack(anchor="w")
        label(win, "基座坐标系    ·    位置 mm    /    角度 °    /    开度 %", 10, MUTED).pack(
            anchor="w", pady=(4, 8)
        )
        table = self.table = ttk.Treeview(
            win,
            show="headings",
            columns=("目标", "X", "Y", "Z", "俯仰", "翻腕", "开度"),
            height=len(targets) + 1,
        )
        for column in table["columns"]:
            table.heading(column, text=tr(column))
            table.column(column, width=77, anchor="center")
        for i, row in enumerate(np.vstack((eef(path[0]), targets))):
            table.insert("", "end", values=[tr("起点") if not i else i, *[f"{x:.2f}" for x in row]])
        table.pack(fill="x")
        graph = self.graph = tk.Canvas(win, width=540, height=135, bg=PAPER, highlightthickness=0)
        graph.pack(fill="x", pady=10)
        xyz = np.array([eef(q)[:3] for q in np.vstack((path[:: max(1, len(path) // 120)], path[-1]))])
        for i, axis in enumerate((1, 2)):
            xy = xyz[:, [0, axis]]
            center = (xy.min(axis=0) + xy.max(axis=0)) / 2
            scale = np.min([220, 88] / np.maximum(1, np.ptp(xy, axis=0)))
            xy = (xy - center) * [scale, -scale] + [135 + i * 270, 76]
            graph.create_text(
                135 + i * 270, 14, tags=(f"axis{i}",), text=tr(("俯视   X / Y", "侧视   X / Z")[i]), fill=MUTED, font=(FONT, 9)
            )
            graph.create_line(*xy.ravel().tolist(), fill=ACCENT, width=2, arrow="last")
            for (x, y), c in zip((xy[0], xy[-1]), (MUTED, ACCENT)):
                graph.create_oval(x - 4, y - 4, x + 4, y + 4, fill=c, outline=WHITE)
        label(
            win,
            "已验证逆运动学和关节限制。请对照现场检查障碍物及夹爪位置。"
            if self.busy
            else "历史回看，不连接设备。",
            10,
            MUTED,
        ).pack(anchor="w")
        buttons = tk.Frame(win, bg=WHITE)
        buttons.pack(fill="x", pady=(12, 0))
        Button(buttons, text="关闭预览", command=self.dismiss).pack(side="left")
        if self.busy:
            token = self.ready["token"]

            def execute():
                if not self.busy or not self.ready or self.ready["token"] != token:
                    return
                if time.monotonic() - self.run.seen >= 75:
                    self.dismiss()
                    self.tip.configure(text="观测已过期，请重新观察。")
                    return
                if messagebox.askyesno(
                    tr("确认执行本段"),
                    tr("即将使能从臂并执行预览中的动作。请确认现场无人、路径无障碍且可随时断电。只执行这一段吗？"),
                    parent=win,
                    default="no",
                ):
                    if self.ready and self.ready["token"] == token:
                        self.send(raw)

            self.execute_btn = Button(buttons, text="确认执行本段", style="Primary.TButton", command=execute)
            self.execute_btn.pack(side="right")
            self.expiry = label(buttons, "", 10, ACCENT, True)
            self.expiry.pack(side="right", padx=15)
            self.next_check = 0
            self.update_plan_state()
        win.update_idletasks()
        win.geometry(
            f"+{max(0,self.root.winfo_rootx()+(self.root.winfo_width()-win.winfo_width())//2)}+{max(0,self.root.winfo_rooty()+85)}"
        )
