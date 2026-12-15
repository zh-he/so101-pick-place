"""双相机 SO-101 示范采集与逐条审核。"""
import ctypes
import logging
import os
import sys
import threading
import time
import tkinter as tk
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from tkinter import messagebox, ttk  # noqa: F401 - exported for station integrations


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "calibration"))
from workbench import Workspace, MODES
from review_player import FrameCache, ReviewPlayer, STRIDE as REVIEW_STRIDE
from studio_i18n import Button, FlatButton, Label, Choice, TITLES, current_language, policy_caption, set_language, tr
import record_so101 as station
from so101_episode_control import (
    ALIGNMENT_HOLD_SECONDS, JOINTS, QUICK_START_SECONDS, SETUP_SECONDS, EpisodeControl, positions, run,
)
from so101_alignment_view import AlignmentPanel
from dataclasses import replace
from so101_station_view import CameraPane
from policy_dialog import edit_settings
from studio_theme import ACCENT, FONT, INK, MUTED, PAPER, WHITE, icon, set_theme
from policy_options import NEW_POLICY, load_policies, update_policy
from policy_options import Options, default_path, LANGUAGE, remember_directory
from act_ensemble import DEFAULT_INTERVAL
from so101_return import align_for_trial, reverse_return
from so101_trial_reset import REST_POSE, failure_reset, return_to_rest as fold_to_rest, success_reset
from so101_policy_sr import SEMANTICS, evaluation_config, run_evaluation
from so101_dp60k import TRIM, COTRAIN, FAST, ACT, ACT60, ACT_MODELS, WORKER_ENDPOINTS, LOCAL, LOCAL_ENDPOINT, PI05
from settings import save_values, value as station_value
from camera_pair import LivePreview, camera_indices, verify_config

TITLE = TITLES["zh"]
VIEWS = ("top", "wrist")
TARGET = station.EPISODES_PER_BATCH


def collection_directory(path):
    """Check the specific parent before connecting any hardware. Only create the built-in default."""
    if not str(path).strip():
        raise ValueError("请选择示范保存目录。")
    base = Path(path).expanduser()
    if not base.is_absolute():
        raise ValueError("请填写完整的保存路径。")
    if base == station.DATASETS:
        base.mkdir(parents=True, exist_ok=True)
    if not base.is_dir():
        raise ValueError(f"保存目录不可用，请重新选择文件夹。{base}")
    try:
        with NamedTemporaryFile(dir=base, prefix=".so101-write-") as test:
            test.write(b"ok")
            test.flush()
    except OSError as error:
        raise ValueError(f"无法写入保存目录，请选择其他文件夹。{error}") from error
    return base


class ReviewSession(EpisodeControl):
    def __init__(self):
        super().__init__(None)
        self.phase = "idle"
        self.saved = 0
        self.attempt = 0
        self.frame_count = 0
        self.samples = []
        self.cache = None
        self.dataset = None
        self.decision = threading.Event()
        self.keep = False
        self.home = None
        self.assisted_start = False
        self.home_error = ""
        self.return_trace = []
        self.trace_indices = ()
        self.rewinding = False
        self.return_stage = ""
        self.reset_mode = ""
        self.notice = ""
        self.return_hold = None
        self.shutdown = threading.Event()
        self.next_trial = threading.Event()
        self.return_only = threading.Event()
        self.successes = 0
        self.evaluating = False
        self.chunk_steps = 8
        self.rtc_enabled = True
        self.act_ensemble = False

    def key(self, name):
        if name in ("esc", "q"):
            self.shutdown.set()
        if self.phase == "await_trial" and name == "enter":
            self.next_trial.set()
            return
        # Both end-of-take shortcuts lead to the same explicit review.
        if self.phase == "recording" and name in ("left", "r"):
            name = "right"
        super().key(name)

    def clear_cache(self):
        cache, self.cache = self.cache, None
        if cache is not None:
            cache.close()

    def begin_trace(self, dataset):
        self.clear_cache()
        self.cache = FrameCache()
        names = list(dataset.features["observation.state"]["names"])
        self.trace_indices = tuple(names.index(j) for j in JOINTS[:-1])
        self.return_trace = []

    def record_start_pose(self, pose):
        self.return_trace.append(tuple(pose[j] for j in JOINTS[:-1]))

    def sample(self, frame):
        state = frame["observation.state"]
        self.return_trace.append(tuple(float(state[i]) for i in self.trace_indices))
        cache = self.cache
        if cache is not None:
            cache.append(tuple(frame[f"observation.images.{key}"] for key in VIEWS))
        if self.frame_count % REVIEW_STRIDE == 0:
            self.samples.append(tuple(frame[f"observation.images.{key}"][::3, ::3].copy() for key in VIEWS))
        self.frame_count += 1

    def home_after_take(self, robot, *, reverse=False):
        """Collection page: rewind this take, or align to the session start."""
        if self.events["stop_recording"] or self.shutdown.is_set():
            return
        self.phase = "homing"
        self.rewinding = reverse
        self.return_stage = ""
        try:
            if reverse:
                return reverse_return(robot, self.return_trace, self.home, self.shutdown.is_set)
            return align_for_trial(robot, self.home, self.shutdown.is_set)
        except Exception as error:
            self.home_error = str(error)
            self.key("esc")
        finally:
            self.rewinding = False

    def _policy_reset(self, mode, motion):
        """Policy page: run one reset, publish its stage to the window, keep any error."""
        if self.events["stop_recording"] or self.shutdown.is_set():
            return False, {}
        self.phase = "homing"
        self.reset_mode = mode
        self.return_stage = ""
        notes = {}

        def stage(name):
            self.return_stage = name
        try:
            return bool(motion(stage, notes)), notes
        except Exception as error:
            self.home_error = str(error)
            return False, notes

    def reset_trial(self, robot, success, start):
        """After scoring. Success: close, lift, retract at height, fold. Failure: reverse replay."""
        hold, self.return_hold = self.return_hold, None
        if success:
            return self._policy_reset("success", lambda stage, notes: success_reset(
                robot, start, self.shutdown.is_set, stage, hold=hold, notes=notes))
        trace = list(self.return_trace)
        return self._policy_reset("failure", lambda stage, notes: failure_reset(
            robot, trace, start, self.shutdown.is_set, stage, hold=hold, notes=notes))

    def return_to_rest(self, robot):
        """The 收回起始姿态 button: back to this batch's first start pose."""
        target = self.home if self.home is not None else REST_POSE
        reached, _ = self._policy_reset("rest", lambda stage, notes: fold_to_rest(
            robot, target, self.shutdown.is_set, stage, notes=notes))
        return reached

    def loop(self, *, robot, teleop, dataset=None, **options):
        if dataset is None:
            return super().loop(robot=robot, teleop=teleop, **options)
        self.dataset = dataset
        self.attempt += 1
        if self.home is None:
            self.home = positions(robot.get_observation())
        self.frame_count = 0
        self.samples = []
        self.begin_trace(dataset)
        super().loop(robot=robot, teleop=teleop, dataset=dataset, **options)
        if not dataset.has_pending_frames():
            self.events["rerecord_episode"] = True
            return
        self.home_after_take(robot, reverse=True)
        self.decision.clear()
        self.phase = "review"
        self.decision.wait()
        self.events["rerecord_episode"] = not self.keep

    def decide(self, attempt, keep):
        if self.phase != "review" or attempt != self.attempt:
            return
        self.clear_cache()
        self.keep = keep
        self.phase = "grading" if self.evaluating else ("saving" if keep else "discarding")
        self.decision.set()

    def manual_reset(self, *, final=False):
        # The station invokes this after LeRobot has committed or cleared the take.
        self.saved = self.dataset.num_episodes
        if self.home_error:
            raise RuntimeError(self.home_error)
        if self.events["stop_recording"] or final:
            return
        self.quick_requested = False
        self.reset_since = time.monotonic()
        self.phase = "reset"
        if self.wait_for_alignment(self.leader, resetting=True, follow_during_reset=False) is not None:
            self.phase = "ready"


class RecorderWindow:
    def __init__(self, root):
        self.root = root
        self.session = ReviewSession()
        self.worker = None
        self.camera_map = {}
        self.preview_pending = False
        self.preview = None
        self.preview_rate = 0
        self.preview_error = ""
        self.closing = False
        self.error = ""
        self.folder = None
        self.collection_dir = Path(station_value("collection_dir") or station.DATASETS)
        self.is_eval = False
        self.target = TARGET
        self.target_var = tk.StringVar(value=str(TARGET))
        initial = COTRAIN if station_value("default_policy") == "cotrain" else ACT
        self.endpoint = tk.StringVar(value=next(host for host,model in MODES.values() if model == initial))
        self.deployment = tk.StringVar(value=initial)
        self.profiles = {}
        self.policies = load_policies()
        self.active_policy = None
        self.dp_steps = 15
        self.dp_rtc = initial not in ACT_MODELS
        self.assisted_start = False
        self.semantics = tk.StringVar(value=SEMANTICS)
        self.shown_attempt = 0
        set_language(station_value("language", "zh"))
        root.title(TITLES[current_language()])
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.saved_targets = {False: TARGET, True: 10}
        self.last_controls = None
        self.stale_since = None
        self.output_link = None
        self.settings_window = None
        self._refresh_job = None
        root.bind("<Destroy>", self._cancel_refresh, add="+")
        set_theme(root)
        root.configure(bg=PAPER)
        screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
        width, height = min(1190, screen_w - 44), min(825, screen_h - 82)
        root.geometry(f"{width}x{height}")
        root.minsize(min(990, width), min(664, height))
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        self.workspace = Workspace(self)
        nav = self.workspace.actions
        self.preview_btn = Button(nav, text="实时预览", style="Soft.TButton", command=self.preview_cameras)
        body = self.body = tk.Frame(root, bg=PAPER, padx=26, pady=15)
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.rowconfigure(1, weight=1)
        summary = tk.Frame(body, bg=PAPER)
        summary.grid(row=0, column=0, sticky="ew", pady=(0,14))
        summary.columnconfigure(0, weight=1)
        self.heading = Label(summary, font=(FONT,18,"bold"), fg=INK, bg=PAPER, anchor="w")
        self.heading.grid(row=0,column=0,sticky="w")
        self.new_policy_btn = Button(summary, text="＋ 新建策略", style="Soft.TButton",
                                         command=lambda: self.settings(create=True))
        self.new_policy_btn.grid(row=0, column=2, sticky="e", padx=(0, 7))
        self.selector = Choice(summary, state="readonly", values=self.policy_choices(), font=(FONT,10),
                               width=28, formatter=lambda key: policy_caption(key, self.policies))
        self.selector.grid(row=0,column=1,sticky="e",padx=(4,9))
        self.selector.bind("<<ComboboxSelected>>", self.pick_model, add="+")
        self.settings_btn = Button(summary, text="批次设置", style="Nav.TButton", image=icon(summary,"settings",ACCENT,17),
                                       compound="left", command=self.settings)
        self.settings_btn.grid(row=0,column=3,sticky="e",padx=(0,18))
        self.detail = Label(summary, font=(FONT,10), fg=MUTED, bg=PAPER, anchor="w")
        self.detail.grid(row=1,column=0,columnspan=4,sticky="ew",pady=(3,0))
        self.detail.configure(justify="left")
        self.detail.bind("<Configure>",lambda event:self.detail.configure(wraplength=max(130,event.width-4)))
        self.count = Label(summary, font=("Segoe UI",19,"bold"), fg=ACCENT, bg=PAPER, anchor="e")
        self.count.grid(row=0,column=4,sticky="e")
        self.metric_label = Label(summary, font=(FONT,9), fg=MUTED, bg=PAPER, anchor="e")
        self.metric_label.grid(row=1,column=4,sticky="e")

        cameras = tk.Frame(body, bg=PAPER)
        cameras.grid(row=1, column=0, sticky="nsew")
        cameras.rowconfigure(0, weight=1)
        self.views = []
        for i, title in enumerate(("顶部相机", "腕部相机")):
            cameras.columnconfigure(i, weight=1, uniform="view")
            pane = CameraPane(cameras, title, "—")
            pane.grid(row=0,column=i,padx=(0,9) if i==0 else (9,0),sticky="nsew")
            self.views.append(pane)
        self.alignment_panel = AlignmentPanel(body)
        self.alignment_panel.grid(row=2,column=0,sticky="ew",pady=(9,0))
        self.alignment_panel.grid_remove()

        foot = self.foot = tk.Frame(root, bg=WHITE, padx=22, pady=11)
        foot.grid(row=2,column=0,sticky="ew")
        foot.columnconfigure(0,weight=1)

        lead = tk.Frame(foot,bg=WHITE)
        lead.grid(row=0,column=0,sticky="w")
        self.dot = tk.Canvas(lead,width=11,height=11,highlightthickness=0,bg=WHITE)
        self.dot_mark = self.dot.create_oval(2,2,9,9,fill=MUTED,outline="")
        self.dot.pack(side="left",padx=(0,4))
        self.phase_badge = Label(lead,font=(FONT,11,"bold"),bg=WHITE,fg=INK)
        self.phase_badge.pack(side="left")
        self.open_folder = FlatButton(lead,text="打开目录",font=(FONT,9),bg=WHITE,fg=MUTED,
                                     activeforeground=INK,activebackground=WHITE,
                                     relief="flat",bd=0,cursor="hand2",command=self.open_output)
        self.status = Label(foot,font=(FONT,10),anchor="w",justify="left",bg=WHITE,fg=MUTED,wraplength=420)
        self.status.grid(row=1,column=0,sticky="ew",pady=(2,0))
        self.actions = tk.Frame(foot,bg=WHITE)
        self.actions.grid(row=0,column=1,rowspan=2,sticky="e",padx=(12,0))
        self.primary = Button(self.actions,command=self.advance,style="Primary.TButton")
        self.keep_btn = Button(self.actions,command=lambda:self.choose(True),style="Primary.TButton")
        self.drop_btn = Button(self.actions,command=lambda:self.choose(False))
        self.stop_btn = Button(self.actions,text="结束本批",command=self.stop,style="Quiet.TButton")
        self.home_btn = Button(self.actions,text="收回起始姿态",command=self.request_home)
        self.status.bind("<Configure>", lambda e:self.status.configure(wraplength=max(150,e.width-4)))
        self.player = ReviewPlayer(body, self)
        self.player.grid(row=3, column=0, sticky="ew", pady=(9, 0))
        self.player.grid_remove()
        self.refresh()

    def _cancel_refresh(self, event):
        if event.widget is self.root and self._refresh_job is not None:
            self.root.after_cancel(self._refresh_job)
            self._refresh_job = None
            self.session.clear_cache()

    def can_edit(self):
        return self.session.phase == "idle" or (self.is_eval and self.session.phase in ("done","failed")
                                                 and not (self.worker and self.worker.is_alive()))

    def policy_choices(self):
        return (*self.policies,*MODES)

    def uses_worker(self):
        return self.active_policy is not None or self.endpoint.get() in WORKER_ENDPOINTS

    def pick_model(self, event=None):
        label = self.selector.raw.get()
        if not self.can_edit() or (label not in self.policy_choices() and label != NEW_POLICY):
            return
        if label == NEW_POLICY:
            self.refresh()
            self.settings(create=True)
            return
        if self.session.phase != "idle":
            self.switch_mode(True)
        profile = self.active_policy = self.policies.get(label)
        endpoint, model = (profile.endpoint,profile.model) if profile else MODES[label]
        self.endpoint.set(endpoint)
        self.deployment.set(model)
        opt = profile.options if profile else self.profiles.get(model,Options.defaults(model))
        self.dp_steps, self.dp_rtc, self.assisted_start = opt.steps, opt.rtc, opt.assisted
        self.semantics.set(SEMANTICS)
        self.refresh()

    def open_output(self):
        if self.output_link and self.output_link.exists():
            os.startfile(self.output_link)

    def teach_return(self):
        if self.preview or self.preview_pending:
            messagebox.showinfo(tr("示教抓取与复位"),tr("请先停止实时预览，等待相机释放。"),parent=self.root)
            return
        if self.session.phase in ("idle", "done", "failed") and not (self.worker and self.worker.is_alive()):
            from so101_teach_return import show_teaching
            show_teaching(self.root, station)

    def inference_options(self):
        model = self.deployment.get()
        if self.active_policy:
            return self.active_policy.options
        if self.endpoint.get() not in WORKER_ENDPOINTS:
            return Options(assisted=self.assisted_start)
        opt = self.profiles.get(model,Options.defaults(model))
        return replace(opt,steps=self.dp_steps,rtc=self.dp_rtc,assisted=self.assisted_start)

    def settings(self,edit_path=False,*,create=False):
        if not self.can_edit():
            return
        if self.settings_window is not None and self.settings_window.winfo_exists():
            self.settings_window.lift()
            return
        options = (self.endpoint, self.deployment, self.semantics)
        def apply(target, values, opt, remember=False, *, profile=None, old_profile=None):
            if not self.can_edit():
                raise RuntimeError("当前批次正在运行，无法更改设置。")
            if self.is_eval:
                if old_profile or profile:
                    self.policies = update_policy(old_profile,profile)
                    self.selector.configure(values=self.policy_choices())
                    if profile is None:
                        if old_profile == self.active_policy:
                            self.selector.set(next(iter(self.policies or MODES)))
                            self.pick_model()
                        return
                elif values[0] in WORKER_ENDPOINTS:
                    remember_directory(values[1], opt.checkpoint if remember else "")
                self.active_policy = profile
                self.dp_steps, self.dp_rtc, self.assisted_start = opt.steps, opt.rtc, opt.assisted
                for var, value in zip(options, values):
                    var.set(value)
                if not profile and values[0] in WORKER_ENDPOINTS:
                    self.profiles[values[1]] = opt
            else:
                directory = collection_directory(values[0])
                if directory != self.collection_dir:
                    save_values(collection_dir=str(directory) if directory != station.DATASETS else "")
                    self.collection_dir = directory
            self.target = self.saved_targets[self.is_eval] = target
            self.target_var.set(str(target))
            if self.session.phase != "idle":
                self.switch_mode(True)
            self.refresh()
        self.settings_window = edit_settings(self.root, self.is_eval, self.target_var.get(),
                                             [x.get() for x in options], apply, self.profiles, self.inference_options(),
                                             edit_path=edit_path, collection_dir=self.collection_dir,
                                             policies=self.policies,active=self.active_policy,create=create)

    def switch_mode(self, evaluation):
        if self.session.phase not in ("idle", "done", "failed"):
            return
        if self.session.phase == "idle" and evaluation == self.is_eval:
            return
        self.is_eval = evaluation
        self.target = self.saved_targets[evaluation]
        self.target_var.set(str(self.target))
        self.session = ReviewSession()
        self.folder, self.error, self.shown_attempt = None, "", 0
        self.last_controls = None
        for pane in self.views:
            pane.display("offline")

    def show_mapping(self, indices):
        self.camera_map = indices.copy()
        for role, pane in zip(VIEWS, self.views):
            pane.index = indices.get(role, "—")
            pane.source.configure(text=f"USB {pane.index}")

    def preview_cameras(self):
        if self.session.phase != "idle" or self.closing:
            return
        if self.preview is not None:
            self.preview.stopping.set()
            self.preview_pending = True
            self.primary.configure(state="disabled")
            self.preview_btn.configure(state="disabled", text="正在关闭…")
            return
        self.preview_error = ""
        self.preview_pending = True
        self.primary.configure(state="disabled")
        self.preview_btn.configure(state="normal", text="停止预览")
        for pane in self.views:
            pane.display("waiting")
        stream = self.preview = LivePreview()
        self.preview_rate = 0
        self._previous_pair = None
        self._frame_count = 0
        self._rate_since = time.monotonic()
        stream.start()
        self.root.after(35, self.update_preview, stream)

    def update_preview(self, stream):
        if self.preview is not stream:
            return
        phase = self.session.phase
        if not stream.is_alive():
            self.preview = None
            self.preview_pending = False
            self._previous_pair = None
            if self.closing:
                self.root.destroy()
                return
            self.preview_btn.configure(state="normal", text="实时预览")
            if phase == "idle":
                self.primary.configure(state="normal")
                for pane in self.views:
                    pane.display("offline")
                if stream.error is not None:
                    self.show_mapping({})
                    self.preview_error = str(stream.error)
            self.last_controls = None
            return
        self.root.after(35, self.update_preview, stream)
        if phase not in ("idle","connecting") or self.closing or stream.stopping.is_set():
            return
        packet = stream.latest
        now = time.monotonic()
        if packet is None or now - packet[0] > .4:
            for pane in self.views:
                pane.display("waiting")
            self.preview_pending = True
            if phase == "idle":
                self.primary.configure(state="disabled")
            return
        if self.preview_pending:
            self.preview_pending = False
            self.show_mapping(stream.indices)
            if phase == "idle":
                self.primary.configure(state="normal")
        if packet is self._previous_pair:
            return
        self._previous_pair = packet
        for role, pane in zip(VIEWS, self.views):
            pane.display("live", packet[1][role])
        self._frame_count += 1
        if now-self._rate_since>=1:
            self.preview_rate = round(self._frame_count/(now-self._rate_since))
            self._rate_since, self._frame_count = now, 0

    def start(self):
        if self.workspace.page not in ("collect", "test") or self.preview_pending or self.closing:
            return
        if self.preview is not None:
            packet = self.preview.latest
            if self.preview.stopping.is_set() or packet is None or time.monotonic()-packet[0] > .4:
                return
        try:
            self.target = int(self.target_var.get())
            if self.target < 1:
                raise ValueError
        except ValueError:
            messagebox.showwarning(tr("目标条数"), tr("请输入正整数。"), parent=self.root)
            return
        self.session.policy = None
        if self.is_eval and self.uses_worker():
            opt = self.inference_options()
            model = self.deployment.get()
            try:
                opt = (self.active_policy.checked().options if self.active_policy else
                       replace(opt,checkpoint=opt.checkpoint or default_path(model)).checked(model))
            except (OSError,ValueError,RuntimeError) as error:
                messagebox.showwarning(tr("请核对推理设置"),tr(str(error)),parent=self.root)
                return
            self.session.checkpoint = opt.checkpoint
            self.session.act_ensemble = opt.ensemble
            self.session.inference_steps = opt.samples
            self.session.task_prompt = opt.task
            self.session.policy = self.active_policy
        if self.is_eval and self.endpoint.get() != LOCAL_ENDPOINT:
            server = self.endpoint.get()
            if not messagebox.askokcancel(tr("远程推理"), tr(f"将向 {server} 发送双路画面和关节状态。请确认远端及工作区，预热后将连接并使能从臂。"), parent=self.root):
                return
        self.remote_options = tuple(var.get().strip() for var in (self.endpoint, self.deployment, self.semantics))
        if self.is_eval and not all(self.remote_options):
            messagebox.showwarning(tr("远程服务"), tr("请填写 GPU 服务地址、部署名和动作语义。"), parent=self.root)
            return
        try:
            base = HERE / "rollouts" if self.is_eval else collection_directory(self.collection_dir)
        except (OSError, ValueError, RuntimeError) as error:
            messagebox.showwarning(tr("请核对示范保存目录"), tr(str(error)), parent=self.root)
            return
        if conflict := station.conflicting_capture():
            messagebox.showwarning(tr("设备正在使用"), tr(f"请先退出使用 {conflict[1]} 的采集进程（PID {conflict[0]}）。"),
                                   parent=self.root)
            return
        try:
            indices = camera_indices()
            if self.preview is not None and indices != self.preview.indices:
                self.preview.stopping.set()
                raise RuntimeError("相机编号已变更，请重新打开实时预览。")
            if indices != self.camera_map:
                self.show_mapping(indices)
        except Exception as error:
            self.show_mapping({})
            messagebox.showwarning(tr("相机核对失败"), tr(str(error)), parent=self.root)
            return
        prefix = "rollout_so101_" if self.is_eval else "so101_pick_place_top_wrist_"
        self.folder = base / (prefix + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        self.saved_targets[self.is_eval] = self.target
        self.session.phase = "connecting"
        self.session.chunk_steps = self.dp_steps
        self.session.rtc_enabled = self.dp_rtc
        self.session.assisted_start = self.is_eval and self.assisted_start
        self.worker = threading.Thread(target=self.record, args=(self.preview,), name="SO101-recorder")
        self.worker.start()

    def record(self, preview=None):
        session = self.session
        try:
            if self.is_eval:
                self.folder.parent.mkdir(parents=True, exist_ok=True)
            with self.folder.with_suffix(".log").open("x", encoding="utf-8", buffering=1) as log:
                with redirect_stdout(log), redirect_stderr(log):
                    # A previous LeRobot batch may have installed its temporary stderr as a handler.
                    for handler in logging.getLogger().handlers:
                        if type(handler) is logging.StreamHandler and getattr(handler.stream, "closed", False):
                            handler.stream = log
                    try:
                        import draccus
                        from lerobot.scripts import lerobot_record as native

                        args = station.record_args(self.folder, station.selected_limit(), self.target,
                                                   top_index=self.camera_map["top"], wrist_index=self.camera_map["wrist"])
                        cfg = draccus.parse(native.RecordConfig, args=args)
                        if Path(cfg.dataset.root) != self.folder:
                            raise ValueError("采集路径解析有误，请核对保存目录。")
                        print("Calibrated USB cameras", verify_config(cfg.robot.cameras), flush=True)
                        cfg.display_data = False  # This window displays both native capture streams.
                        if session.events["stop_recording"]:
                            return
                        station.close_standalone_preview()
                        if session.events["stop_recording"]:
                            return
                        if self.is_eval:
                            endpoint, deployment, semantics = self.remote_options
                            if getattr(session,"policy",None) or endpoint in WORKER_ENDPOINTS:
                                from so101_dp_rollout import run_dp_evaluation
                                run_dp_evaluation(session, cfg, deployment, semantics, preview=preview)
                            else:
                                if preview is not None:
                                    preview.release_for_session()
                                run_evaluation(session, evaluation_config(cfg, *self.remote_options))
                        else:
                            if preview is not None:
                                preview.release_for_session()
                            from joint_files import verify_for_collection
                            verify_for_collection(cfg)
                            session.record_loop = native.record_loop
                            run(session=session, config=cfg, on_frame=session.sample)
                    except Exception:
                        traceback.print_exc()
                        raise
        except InterruptedError as error:
            if not session.shutdown.is_set():
                self.error = str(error)
        except BaseException as error:
            self.error = f"{type(error).__name__}：{error}"
        finally:
            if preview is not None:
                preview.stopping.set()
            session.phase = "failed" if self.error else "done"
            session.clear_cache()

    def advance(self):
        phase = self.session.phase
        if phase == "idle":
            self.start()
        elif phase in ("recording", "reset"):
            self.session.key("right")
        elif phase == "await_trial":
            self.session.next_trial.set()
        elif phase in ("done", "failed"):
            self.switch_mode(self.is_eval)

    def choose(self, keep):
        self.session.decide(self.shown_attempt, keep)

    def request_home(self):
        if self.session.phase == "await_trial":
            self.session.phase = "homing"
            self.session.return_only.set()
            self.session.next_trial.set()

    def stop(self):
        self.session.key("esc")

    def close(self):
        if not self.workspace.prepare_close():
            return
        if self.session.phase in ("idle", "done", "failed"):
            if self.preview is not None:
                self.closing = True
                self.preview.stopping.set()
                self.root.withdraw()
            else:
                self.root.destroy()
        else:
            self.stop()

    def images(self, phase):
        session = self.session
        if phase == "review":
            self.shown_attempt = session.attempt
            return self.player.frames(session)
        self.player.hide()
        if phase in ("setup", "recording", "reset", "ready", "homing", "assisting_start", "await_trial") and hasattr(session, "robot"):
            try:
                return [session.robot.cameras[key].read_latest() for key in VIEWS]
            except (RuntimeError, TimeoutError, ConnectionError):
                return None
        return None

    def refresh(self):
        if self._refresh_job is not None:
            self.root.after_cancel(self._refresh_job)
        s = self.session
        phase = s.phase
        stopped = s.events["stop_recording"]
        quick = phase == "reset" and time.monotonic() - s.reset_since >= QUICK_START_SECONDS
        controls = (phase, self.is_eval, stopped, quick, self.can_edit())
        if controls != self.last_controls:
            self.last_controls = controls
            self.update_controls(phase, stopped, quick)
        if not self.is_eval and phase in ("setup","reset","ready"):
            self.alignment_panel.show_reading(s.alignment,phase)
        goal = self.target_var.get() if phase == "idle" else self.target
        if self.is_eval:
            model = self.deployment.get()
            opt = None
            value = f"{s.successes/s.saved:.1%}" if s.saved else "—"
            metric = "辅助起步 SR" if self.assisted_start else "成功率"
            legend = f"{metric} · {s.successes} 成功 / {s.saved} 已评分　·　目标 {goal}"
            detail = model
            if self.uses_worker():
                opt = self.inference_options()
                kind = "本机" if self.endpoint.get() == LOCAL_ENDPOINT else "远程"
                if self.active_policy:
                    kind = self.active_policy.kind + "   ·   " + (self.active_policy.route.host if self.active_policy.route else kind)
                else:
                    kind += "推理"
                detail = f"{kind}  ·  每次执行 {opt.steps} 步"
                if opt.ensemble:
                    detail = f"{kind}    ·    时间集成    ·    每 {opt.steps} 步重算"
                if opt.samples:
                    detail += "    ·    " + ("Flow" if model in LANGUAGE else "DDIM") + f" {opt.samples}"
                if opt.rtc:
                    detail += "    ·    RTC"
                if opt.assisted:
                    detail += "    ·    辅助起步"
                if opt.checkpoint and (self.active_policy or opt.checkpoint != default_path(model)):
                    # Expose the actual step when the last folder is always named pretrained_model.
                    parts = opt.checkpoint.replace("\\", "/").rstrip("/").split("/")
                    leaf = parts[-2] if parts[-1] == "pretrained_model" and len(parts) > 1 else parts[-1]
                    detail += "  ·  " + (leaf[-21:] if len(leaf) <= 21 else "…" + leaf[-20:])
            if getattr(s, "latency_ms", None) is not None:
                detail += f"　·　最近动作 {s.latency_ms} ms"
        else:
            value = f"{s.saved} / {goal}"
            legend = "已保留示范"
            detail = "主从臂遥操作　 /　 双相机 · 30 fps"
        self.count.configure(text=value)
        self.metric_label.configure(text=legend)
        self.detail.configure(text=detail)
        self.workspace.sync(phase)
        self.heading.configure(text="方块入杯" if self.is_eval else "双相机示范采集")
        if self.is_eval:
            self.selector.grid()
            self.selector.configure(state="readonly" if self.can_edit() else "disabled")
            label = next((k for k,v in MODES.items() if v == (self.endpoint.get(),self.deployment.get())), "自定义远程服务")
            if self.active_policy:
                label = self.active_policy.label
            elif label in MODES and opt and opt.checkpoint and opt.checkpoint != default_path(model):
                label = label.split("  /  ")[0] + "  /  自定义目录"
            if self.selector.raw.get() != label:
                self.selector.set(label)
        else:
            self.selector.grid_remove()
        link = self.folder
        if phase == "failed" and link and link.with_suffix(".log").is_file():
            link = link.with_suffix(".log")
        if link and (link != self.output_link or not self.open_folder.winfo_manager()) and link.exists():
            self.output_link = link
            self.open_folder.configure(text="查看日志" if link.suffix == ".log" else "打开目录")
            self.open_folder.pack(side="left",padx=(9,0))
        elif link is None and self.output_link is not None:
            self.output_link = None
            self.open_folder.pack_forget()
        home_label = "本批起始姿态"
        start_tip = "从当前收起姿态开始（和采集一样）" + (
            "，先叠加一段辅助起步动作，再启动策略。" if self.assisted_start else "，直接启动策略。")
        review_seconds = s.frame_count / (getattr(s, "fps", 30) or 30)
        labels = {
            "idle": ("准备就绪", "先选模型。连接会使能从臂，开始本轮测试后才运行策略。评分后会自动复位。" if self.is_eval else
                     "先将从臂摆到初始位置，每条结束后会自动返回。"),
            "connecting": ("正在连接", "正在连接 GPU 服务和从臂…" if self.is_eval else "正在连接主从臂和双相机…"),
            "setup": ("等待对齐", f"六个关节对齐并保持 {ALIGNMENT_HOLD_SECONDS:g} 秒，听到提示音后开始。"),
            "ready": ("已对齐", "准备开录。"),
            "await_trial": ("准备测试", "摆好物体，点击开始或按 Enter。"),
            "assisting_start": ("辅助起步", "从当前姿态叠加成功录像的起步动作，完成后运行策略。Esc 可立即停止。"),
            "recording": (f"正在录制 · 第 {s.saved+1} 条", "完成后按 → 或点击结束本条。"),
            "finishing": ("采样结束", "正在收尾…"),
            "review": ("等待评分" if self.is_eval else "等待审核",
                       f"回放 {review_seconds:.1f} 秒   ·   " + ("物体成功放入收纳盒了吗？" if self.is_eval else "保留这条示范吗？")),
            "saving": ("正在保存", "写入双相机视频和关节数据。"),
            "grading": ("正在保存评分", "正在更新本批成功率。"),
            "discarding": ("正在丢弃", "正在清除本条缓存。"),
            "homing": (s.return_stage or ("沿原路回位" if s.rewinding else "对齐起点"),
                       "正在倒放本轮实测轨迹，Esc 可立即停止。" if s.rewinding else f"正在对齐{home_label}，Esc 可停止。"),
            "reset": ("准备下一条", f"摆好物体并对齐主臂。{QUICK_START_SECONDS} 秒后可提前开录，或等 {SETUP_SECONDS} 秒。"),
            "done": ("本批已结束", "可以打开保存目录，或开始新的一批。"),
            "failed": ("测试中断" if self.is_eval else "采集中断", " ".join(self.error.split())[:160] or "请检查设备连接后重试。"),
        }
        title, tip = labels[phase]
        if phase == "idle" and self.preview is not None:
            if self.preview.stopping.is_set():
                title, tip = "正在关闭预览", "正在释放相机。"
            elif self.preview_pending:
                title, tip = "打开相机", "正在核对顶部和腕部 USB 相机。"
            else:
                title = "实时预览" + (f" · {self.preview_rate} 帧/秒" if self.preview_rate else "")
                tip = "仅相机预览，机械臂未连接。"
        elif phase == "idle" and self.preview_error:
            title,tip = "预览已停止", self.preview_error[:120]
        if phase == "connecting" and self.preview is not None and not self.preview.stopping.is_set() and self.is_eval:
            title, tip = "模型加载中", "预热后将自动连接并使能从臂，请勿进入工作区。"
        if self.is_eval and phase == "homing":
            title = s.return_stage or "复位"
            tip = {"success": "成功复位：合爪、竖直抬高，在高处一边后撤一边转回，再收臂回本轮起点。Esc 可立即停止。",
                   "failure": "失败复位：沿本轮实测轨迹倒放回本轮起点，再恢复夹爪。Esc 可立即停止。",
                   "rest": "收回起始姿态：抬高，在高处后撤并转回，再收臂。Esc 可立即停止。"}.get(
                       s.reset_mode, "正在复位，Esc 可立即停止。")
        if self.is_eval and phase == "await_trial":
            tip = s.notice or start_tip
        if self.is_eval and phase == "recording":
            tip = "确认物体已释放，再点结束本轮（或按 →）。Esc 可立即停止。"
        if self.is_eval and phase == "review":
            tip = (f"回放 {review_seconds:.1f} 秒   ·   物体成功放入收纳盒了吗？"
                   "评分后自动复位：成功→合爪抬起收回，失败→倒放本轮轨迹。")
        if stopped and phase not in ("failed","done"):
            if phase == "review":
                tip = f"{s.home_error}　完成审核后结束本批。" if s.home_error else "完成本条审核后结束本批。"
            else:
                tip = "正在结束本批…"
        self.phase_badge.configure(text=title)
        self.dot.itemconfigure(self.dot_mark, fill="#9D541C" if phase in ("assisting_start","homing","failed") else ACCENT)
        self.status.configure(text=tip)
        self.update_views(phase)
        delay = 16 if phase == "review" and not self.player.paused else 100
        self._refresh_job = self.root.after(delay, self.refresh)

    def update_controls(self, phase, stopped, quick):
        idle = phase == "idle"
        if idle:
            self.preview_btn.pack(side="right", padx=3)
        else:
            self.preview_btn.pack_forget()
        finished = phase in ("done","failed")
        if self.is_eval and self.can_edit():
            self.new_policy_btn.grid()
        else:
            self.new_policy_btn.grid_remove()
        if self.can_edit():
            self.settings_btn.configure(text="  推理设置" if self.is_eval else "  批次设置")
            self.settings_btn.grid()
        else:
            self.settings_btn.grid_remove()
        if not self.is_eval and phase in ("setup","reset","ready"):
            self.alignment_panel.grid()
        else:
            self.alignment_panel.grid_remove()
        primary = {"idle":"加载模型并使能从臂" if self.is_eval else "开始采集", "await_trial":"开始本轮测试",
                   "done":"新建一批", "failed":"重新准备", "reset":"提前开录", "recording":"结束本条"}
        if self.is_eval:
            primary["recording"] = "结束本轮"
        self.stop_btn.configure(style="Danger.TButton",text="立即停止" if self.is_eval and phase in ("recording","finishing","homing","assisting_start") else "结束本批")
        for button in (self.primary,self.keep_btn,self.drop_btn,self.stop_btn,self.home_btn):
            button.pack_forget()
        if not idle and not finished and not stopped:
            self.stop_btn.pack(side="left",padx=(0,5))
        if self.is_eval and phase == "await_trial" and not stopped:
            self.home_btn.pack(side="left",padx=(0,5))
        if phase == "review":
            self.drop_btn.configure(text="失败并原路返回" if self.is_eval else "不保留")
            self.keep_btn.configure(text="成功并收臂" if self.is_eval else "保留本条")
            self.drop_btn.pack(side="left",padx=(0,6))
            self.keep_btn.pack(side="left")
        elif phase in primary and (idle or finished or not stopped):
            self.primary.configure(text=primary[phase], state="disabled" if self.preview_pending or (phase == "reset" and not quick) else "normal")
            self.primary.pack(side="left")

    def update_views(self, phase):
        if self.preview is not None and phase in ("idle","connecting"):
            return
        frames = self.images(phase)
        live_phase = phase in ("setup","recording","reset","ready","homing","assisting_start","await_trial")
        if frames is not None:
            self.stale_since = None
            for pane,frame in zip(self.views,frames):
                if phase != "review" or pane.frame is not frame or pane.mode != "review":
                    pane.display("review" if phase=="review" else "live", frame)
        elif live_phase:
            now = time.monotonic()
            if self.stale_since is None:
                self.stale_since = now
            if now - self.stale_since > 0.6 or any(v.mode not in ("live","waiting") for v in self.views):
                for pane in self.views:
                    pane.display("waiting")
        else:
            self.stale_since = None
            for pane in self.views:
                pane.display("waiting" if phase=="connecting" else ("still" if pane.frame is not None else "offline"))


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    user32 = ctypes.windll.user32
    user32.FindWindowW.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p)
    user32.FindWindowW.restype = ctypes.c_void_p
    existing = next((handle for title in TITLES.values() if (handle := user32.FindWindowW(None, title))), None)
    if existing:
        user32.ShowWindow(ctypes.c_void_p(existing), 9)
        user32.SetForegroundWindow(ctypes.c_void_p(existing))
        return
    root = tk.Tk()
    app = RecorderWindow(root)
    if "--policy-test" in sys.argv:
        app.workspace.select("test")
        for flag,model in (("--pi05",PI05),("--dp",TRIM),("--cotrain",COTRAIN),
                           ("--remote-4090",FAST),("--legacy-dp",LOCAL),("--act",ACT),("--act-60k",ACT60)):
            if flag in sys.argv:
                app.selector.set(next(k for k,v in MODES.items() if v[1] == model))
                if model in ACT_MODELS and ("--act-steps" in sys.argv or "--act-ensemble" in sys.argv):
                    raw = sys.argv[sys.argv.index("--act-steps")+1] if "--act-steps" in sys.argv else DEFAULT_INTERVAL
                    opt = Options.defaults(model)
                    app.profiles[model] = replace(opt, steps=raw, ensemble="--act-ensemble" in sys.argv,
                        checkpoint=opt.checkpoint or default_path(model)).checked(model)
                app.pick_model()
                if model == FAST:
                    app.dp_rtc = False
                break
        app.refresh()
        if "--teach-return" in sys.argv:
            root.after_idle(app.teach_return)
        elif "--check-cameras" in sys.argv:
            root.after_idle(app.preview_cameras)
        elif "--browse-model" in sys.argv:
            root.after_idle(lambda: app.settings(edit_path=True))
    else:
        app.workspace.select("rua" if "--rua" in sys.argv else "collect" if "--collect" in sys.argv else "devices")
    root.mainloop()


if __name__ == "__main__":
    main()
