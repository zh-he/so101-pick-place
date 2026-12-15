"""One Tk event loop, one owner of the SO-101 hardware at a time."""
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

from camera_pair import KEYS, device_rows
from joint_files import calibration_dir, check_joint_file, device_file
from joint_profiles import JointFileDialog, aliases
from settings import HERE, value, save_values
from so101_dp60k import ACT, ACT60, TRIM, LOCAL, FAST, SSH_ENDPOINT, LOCAL_ENDPOINT, PI05, COTRAIN, COTRAIN_ENDPOINT
from studio_i18n import Button, Label, LANGUAGES, TITLES, current_language, set_language, refresh_text, tr
from studio_theme import FONT, PAPER, WHITE, INK, MUTED, LINE, ACCENT, icon, panel, heading

MODES = {
    "本机    ACT  /  Trim 100k": (LOCAL_ENDPOINT, ACT),
    "本机    ACT  /  Trim 60k": (LOCAL_ENDPOINT, ACT60),
    "本机    DP  /  Trim 100k": (LOCAL_ENDPOINT, TRIM),
    "远程    π₀.₅  /  真机 10k": (SSH_ENDPOINT, PI05),
    value("cotrain_label","远程")+"    π₀.₅  /  联合训练 20k": (COTRAIN_ENDPOINT, COTRAIN),
    "本机    DP  /  原版 100k": (LOCAL_ENDPOINT, LOCAL),
    "远程    DP  /  原版 60k": (SSH_ENDPOINT, FAST),
}
PAGES = {"devices": "设备校准", "collect": "示范采集", "camera": "相机标定", "test": "策略测试","rua":"RUA"}
ROLES = {"leader": "主臂", "follower": "从臂"}
DEFAULTS = {"leader_port": "COM6", "leader_id": "leader_v2",
            "follower_port": "COM5", "follower_id": "follower_v4"}


def label(parent, text, size=10, color=INK, bold=False, **kw):
    return Label(parent, text=text, bg=parent.cget("bg"), fg=color, anchor="w",
                    justify="left", font=(FONT, size, "bold" if bold else "normal"), **kw)


def validate_ports(fields):
    for role in ROLES:
        if not re.fullmatch(r"COM[1-9]\d*", fields[role+"_port"], re.I):
            raise ValueError("请输入有效的串口，例如 COM5。")
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", fields[role+"_id"]):
            raise ValueError("设备 ID 只能含字母、数字、下划线和短横线。")
    if fields["leader_port"].upper() == fields["follower_port"].upper():
        raise ValueError("主臂与从臂需要不同的串口。")


class Workspace:
    def __init__(self, app):
        self.app, self.root = app, app.root
        self.page = None
        self.pair_dialog = None
        self.rua = None
        self.camera = self.process = self.device_view = None
        self.joint_choices = {}  # Preview only. Never passed to the calibration worker.
        self.joint_alias = {}
        self.inspecting = False
        self.log_queue = queue.Queue()
        self.nav = tk.Frame(self.root, bg=WHITE, padx=18, pady=12)
        self.nav.grid(row=0, column=0, sticky="ew")
        Label(self.nav,image=icon(self.nav,"brand",WHITE,36),bd=0,bg=WHITE).pack(side="left")
        self.brand = Label(self.nav, text=TITLES["zh"], font=(FONT,14,"bold"), fg=INK, bg=WHITE)
        self.brand.pack(side="left",padx=(8,13))
        self.language = ttk.Combobox(self.nav, state="readonly", values=tuple(LANGUAGES.values()),
                                     width=7, font=("Segoe UI", 10))
        self.language.set(LANGUAGES[current_language()])
        self.language.pack(side="right", padx=(10, 0))
        self.language.bind("<<ComboboxSelected>>", self.change_language)
        self.links = {}
        for key, text in PAGES.items():
            b = Button(self.nav, text="  "+text, style="Tab.TButton", cursor="hand2", compound="left",
                           image=icon(self.nav,key,MUTED),command=lambda page=key:self.select(page))
            b.pack(side="left",padx=2)
            self.links[key] = b
        self.actions = tk.Frame(self.nav, bg=WHITE)
        self.actions.pack(side="right")
        self.state = label(self.nav, "", 10, MUTED)
        self.state.pack(side="right", padx=4)
        self._last_nav = None
        self.nav.bind("<Configure>", self.fit_header)
        self.extra = tk.Frame(self.root, bg=PAPER)
        self.extra.grid(row=1, column=0, rowspan=2, sticky="nsew")
        self.extra.rowconfigure(0, weight=1)
        self.extra.columnconfigure(0, weight=1)

    def fit_header(self, event=None):
        compact = self.nav.winfo_width() < 1090
        for b in self.links.values():
            b.configure(padding=(6, 8) if compact else (11, 9))
        self.brand.configure(font=(FONT,12 if compact else 14,"bold"))
        if compact and not self.process:
            self.state.pack_forget()
        elif not self.state.winfo_manager():
            self.state.pack(side="right", padx=4)

    def change_language(self, event=None):
        code = next((key for key, name in LANGUAGES.items() if name == self.language.get()), None)
        if not code or code == current_language():
            return
        try:
            save_values(language=code)
        except (ValueError, OSError) as exc:
            self.language.set(LANGUAGES[current_language()])
            messagebox.showwarning(tr("语言设置"), tr(str(exc)), parent=self.root)
            return
        set_language(code)
        self.root.title(TITLES[code])
        refresh_text(self.root)
        if self.page == "devices":
            for role in ROLES:
                self.refresh_joint_box(role)
            for role,box in self.cam_boxes.items():
                if box.get() not in self.candidates:
                    box.set(tr("未检测到所选相机" if self.camera_paths.get(role) else "选择 USB 相机"))
            self.transcript.configure(state="normal")
            self.transcript.delete("1.0", "end")
            self.transcript.insert("end", "".join(tr(line) for line in self.log_lines))
            self.transcript.configure(state="disabled")
            self.transcript.see("end")
        if self.camera:
            self.camera.relabel()
        if self.rua:
            self.rua.relabel()
        for pane in self.app.views:
            pane.draw()
        self.fit_header()
        self.app.refresh()

    def sync(self, phase):
        locked = self.process is not None or phase not in ("idle","done","failed") or bool(self.rua and self.rua.busy)
        state = (self.page, locked, bool(self.process))
        if state != self._last_nav:
            self._last_nav = state
            for key, b in self.links.items():
                active = key == self.page
                b.configure(style="Active.TButton" if active else "Tab.TButton",
                            image=icon(self.nav,key,ACCENT if active else MUTED),
                            state="disabled" if locked else "normal")
        if self.page in ("devices","camera"):
            busy = "  正在核对" if self.inspecting else "  正在校准"
            self.state.configure(text=busy if self.process else "  双相机工作站",
                                 image=icon(self.nav,"dot",ACCENT if self.process else "#91A1BE",14), compound="left")
        elif self.app.preview is None or not self.app.preview.stopping.is_set():
            self.state.configure(text="",image="")

    def prepare_close(self):
        if self.pair_dialog:
            self.pair_dialog.close()
            return False
        if self.rua and self.rua.busy:
            self.rua.stop()
            return False
        if self.process:
            messagebox.showinfo(tr("设备校准"), tr("请先完成或中止当前校准，等待释放串口。"), parent=self.root)
            return False
        if self.camera:
            if self.camera.busy:
                return False
            self.camera.stop()
        return self.leave_devices()

    def select(self, key):
        app = self.app
        if self.rua and self.rua.busy:
            return
        if self.pair_dialog or key not in PAGES or self.process or app.session.phase not in ("idle", "done", "failed"):
            return
        if app.worker and app.worker.is_alive():
            return
        if key == self.page == "devices" or not self.leave_devices():
            return
        if self.camera:
            if self.camera.busy:
                return
            self.camera.stop()
        if app.preview and key in ("devices","camera","rua"):
            app.preview.stopping.set()
            self.state.configure(text="正在释放相机")
            before = self.page
            self.root.after(80, lambda: self.select(key) if self.page == before else None)
            return
        if app.settings_window and app.settings_window.winfo_exists():
            app.settings_window.destroy()
        if self.rua:
            self.rua.detach()
            self.rua = None
        self.page = key
        for child in self.extra.winfo_children():
            child.destroy()
        self.camera = None
        if key in ("collect","test"):
            self.extra.grid_remove()
            app.body.grid()
            app.foot.grid()
            self.actions.pack(side="right")
            app.switch_mode(key == "test")
        else:
            self.actions.pack_forget()
            app.body.grid_remove()
            app.foot.grid_remove()
            self.extra.grid()
            if key == "devices":
                self.devices()
            elif key == "rua":
                from rua.panel import Panel
                self.rua = Panel(self.extra, self.root)
            else:
                self.calibration()
        app.last_controls = None
        app.refresh()

    def devices(self):
        content = tk.Frame(self.extra, bg=PAPER, padx=28, pady=20)
        content.grid(sticky="nsew")
        content.columnconfigure(0, weight=1, uniform="panel")
        content.columnconfigure(1, weight=1, uniform="panel")
        content.rowconfigure(2, weight=1)
        label(content, "设备与关节校准", 19, INK, True).grid(row=0,column=0,columnspan=2,sticky="w")
        label(content, "核对主从臂和两路相机。已有校准仍有效时，可以直接采集或测试。",10,MUTED).grid(
            row=1,column=0,columnspan=2,sticky="w",pady=(3,17))
        left_card,left=panel(content)
        left_card.grid(row=2,column=0,sticky="nsew",padx=(0,9))
        top=heading(left,"plug","设备连接")
        self.scan_btn=Button(top,text="  刷新设备",image=icon(top,"reload",ACCENT,16),
                                 compound="left",style="Link.TButton",command=self.scan)
        self.scan_btn.pack(side="right")
        ports=tk.Frame(left,bg=WHITE)
        ports.pack(fill="x",pady=(17,16))
        ports.columnconfigure(2,weight=1)
        for col,title in enumerate(("机械臂","串口","设备 ID")):
            label(ports,title,9,MUTED).grid(row=0,column=col,sticky="w")
        self.fields={}
        self.arm_fields=[]
        for n,(role,caption) in enumerate(ROLES.items(),1):
            label(ports,caption,10,INK,True).grid(row=n,column=0,sticky="w",padx=(0,30),pady=(7,2))
            for col,(suffix,w) in enumerate((("_port",10),("_id",15)),1):
                k=role+suffix
                var=self.fields[k]=tk.StringVar(value=value(k,DEFAULTS[k]))
                entry=ttk.Entry(ports,textvariable=var,width=w,font=("Segoe UI",10))
                entry.grid(row=n,column=col,sticky="ew",padx=(0,12 if col==1 else 0),pady=(8,2))
                self.arm_fields.append(entry)
        tk.Frame(left,bg=LINE,height=1).pack(fill="x",pady=(0,13))
        self.cam_boxes={}
        for role,name in (("top","顶部相机"),("wrist","腕部相机")):
            label(left,name,10,INK).pack(fill="x")
            box=self.cam_boxes[role]=ttk.Combobox(left,state="readonly",font=(FONT,10))
            box.pack(fill="x",pady=(4,11))
        actions = tk.Frame(left, bg=WHITE)
        actions.pack(side="bottom", fill="x", pady=(8, 0))
        self.preview_pair_btn = Button(actions, text="预览与互换", style="Soft.TButton",
                                          command=self.preview_pair)
        self.preview_pair_btn.pack(side="left")
        self.save_btn=Button(actions,text="保存配置",style="Primary.TButton", command=self.persist)
        self.save_btn.pack(side="right")
        self.summary=label(left,"",9,MUTED,wraplength=390)
        self.summary.pack(fill="x",pady=(2,0))
        self.summary.bind("<Configure>",lambda e:self.summary.configure(wraplength=max(160,e.width-6)))

        right_card,right=panel(content)
        right_card.grid(row=2,column=1,sticky="nsew",padx=(9,0))
        joint_header=heading(right,"arm","关节校准")
        self.cal_buttons=[self.preview_pair_btn]
        inspect=Button(joint_header,text="核对实机",style="Nav.TButton",command=self.inspect_devices)
        inspect.pack(side="right")
        self.cal_buttons.append(inspect)
        note = label(right, "所选文件只用于核对。采集和测试仍按设备 ID 读取。", 10, MUTED, wraplength=394)
        note.pack(fill="x", pady=(6, 8))
        note.bind("<Configure>", lambda e: note.configure(wraplength=max(160, e.width-4)))
        files=tk.Frame(right,bg=WHITE)
        files.pack(fill="x")
        files.columnconfigure(1,weight=1)
        self.joint_boxes={}
        self.joint_options={}
        self.joint_local={}
        self.joint_status={}
        for row,(role,title) in enumerate(ROLES.items()):
            label(files,title,10,INK,True).grid(row=row,column=0,sticky="w",padx=(0,10))
            box=self.joint_boxes[role]=ttk.Combobox(files,state="readonly",width=12,font=(FONT,10))
            box.grid(row=row,column=1,sticky="ew",pady=3)
            box.bind("<<ComboboxSelected>>",lambda _,r=role:self.pick_joint_file(r))
            try:
                self.joint_local[role]=sorted(calibration_dir(role).glob("*.json"))
            except OSError:
                self.joint_local[role]=[]
            status=self.joint_status[role]=label(files,"",9,MUTED)
            status.grid(row=row,column=2,sticky="e",padx=(9,4))
            choose=Button(files,text="管理",style="Link.TButton",
                              command=lambda r=role:self.choose_joint_file(r))
            choose.grid(row=row,column=3,sticky="e")
            self.cal_buttons.append(choose)
            self.fields[role+"_id"].trace_add("write",lambda *args,r=role:self.check_joint_choice(r))
            self.fields[role+"_port"].trace_add("write",lambda *args,r=role:self.check_joint_choice(r))
        tk.Frame(right,bg=LINE,height=1).pack(fill="x",pady=(10,10))
        controls=tk.Frame(right,bg=WHITE)
        controls.pack(fill="x")
        for i,(role,title) in enumerate(ROLES.items()):
            controls.columnconfigure(i,weight=1,uniform="arm")
            b=Button(controls,text="校准"+title,style="Soft.TButton",command=lambda role=role:self.begin(role))
            b.grid(row=0,column=i,sticky="ew",padx=(0,5) if not i else (5,0))
            self.cal_buttons.append(b)
        steps=tk.Frame(right,bg=WHITE)
        steps.pack(fill="x",pady=(12,7))
        self.stages=[]
        for i,title in enumerate(("核对文件","记录中位","测量范围")):
            if i:
                tk.Frame(steps,bg=LINE,height=1).pack(side="left",fill="x",expand=True,padx=10)
            chip=label(steps,"0"+str(i+1),10,ACCENT,True)
            chip.pack(side="left")
            label(steps,title,10,INK).pack(side="left",padx=(3,0))
            self.stages.append(chip)
        self.hint=label(right,"核对实机只读取串口。重新校准前请支撑好机械臂。",10,MUTED,wraplength=420)
        self.hint.pack(fill="x",pady=(0,3))
        self.hint.bind("<Configure>",lambda e:self.hint.configure(wraplength=max(140,e.width-6)))
        self.responses=tk.Frame(right,bg=WHITE)
        self.responses.pack(fill="x",pady=4)
        tk.Frame(right,bg=LINE,height=1).pack(fill="x",pady=(6,15))
        heading(right,"log","操作记录")
        outer,console=panel(right,style="Inset.TFrame",x=14,y=12)
        outer.pack(fill="both",expand=True,pady=(11,0))
        self.transcript=tk.Text(console,height=3,width=28,wrap="word",bd=0,highlightthickness=0,
                                bg=PAPER,fg=MUTED,font=(FONT,10),state="disabled",spacing3=3)
        self.transcript.pack(expand=True,fill="both")
        self.log_lines = []
        self.log("在「管理」中选择校准文件，可为常用文件设置别名。\n更换或拆装机械臂后，请使用新的设备 ID 重新校准。\n")
        for role in ROLES:
            self.check_joint_choice(role)
        self.candidates = {}
        self.camera_paths = dict(KEYS)
        self.scan()

    def preview_pair(self):
        if self.process or self.pair_dialog or self.page != "devices":
            return
        names = {role: box.get() for role, box in self.cam_boxes.items()}
        paths = {role: self.candidates.get(name) for role, name in names.items()}
        if not all(paths.values()) or paths["top"] == paths["wrist"]:
            self.summary.configure(text="请先选择两台不同的 USB 相机。", fg="#A2611E")
            return

        def closed(swapped):
            self.pair_dialog = None
            if swapped is None:
                return
            if swapped:
                self.cam_boxes["top"].set(names["wrist"])
                self.cam_boxes["wrist"].set(names["top"])
            self.summary.configure(text="已核对画面。请保存配置。" if self.device_changes()
                                   else "已核对画面，当前顺序与已保存的绑定一致。", fg=ACCENT)

        from device_preview import DevicePreview
        self.pair_dialog = DevicePreview(self.root, paths, closed)

    def selected_paths(self):
        # A disconnected camera keeps its identity across refreshes, even if
        # Windows assigns its old USB index to a different camera.
        return {role: self.candidates.get(box.get(), self.camera_paths.get(role))
                for role, box in self.cam_boxes.items()}

    def device_changes(self):
        changes = []
        for role, title in ROLES.items():
            for suffix, name in (("_port", "串口"), ("_id", "设备 ID")):
                key = role + suffix
                before = value(key, DEFAULTS[key])
                after = self.fields[key].get().strip()
                if before != after:
                    changes.append(f"{title}{name}　{before} → {after or '空'}")
        cameras = self.selected_paths()
        labels = {path: name.split("    ", 1)[0] for name, path in self.candidates.items()}
        for role, title in (("top", "顶部相机"), ("wrist", "腕部相机")):
            before, after = KEYS.get(role), cameras[role]
            if before != after:
                old = labels.get(before, "未检测到" if before else "未选择")
                new = labels.get(after, "未检测到")
                changes.append(f"{title}　{old} → {new}")
        return changes

    def leave_devices(self):
        if self.page != "devices":
            return True
        changes = self.device_changes()
        if not changes:
            return True
        choice = self.ask_device_changes(changes)
        return choice == "discard" or (choice == "save" and self.persist())

    def ask_device_changes(self, changes):
        dialog = tk.Toplevel(self.root)
        dialog.withdraw()
        dialog.transient(self.root)
        dialog.title(tr("设备配置"))
        dialog.resizable(False, False)
        body = tk.Frame(dialog, bg=WHITE, padx=22, pady=18)
        body.pack()
        label(body, "保存设备配置的更改？", 14, INK, True).pack(anchor="w")
        label(body, "\n".join(changes), 10, INK, wraplength=420).pack(anchor="w", pady=(12, 8))
        label(body, "放弃后，采集和测试将继续使用上次保存的配置。", 10, MUTED).pack(anchor="w")
        bar = tk.Frame(body, bg=WHITE)
        bar.pack(fill="x", pady=(18, 0))
        choice = "cancel"

        def finish(action):
            nonlocal choice
            choice = action
            dialog.destroy()

        Button(bar, text="放弃", style="Danger.TButton",
                   command=lambda: finish("discard")).pack(side="left")
        Button(bar, text="保存", style="Primary.TButton",
                   command=lambda: finish("save")).pack(side="right")
        cancel = Button(bar, text="取消", command=dialog.destroy)
        cancel.pack(side="right", padx=8)
        dialog.bind("<Escape>", lambda _: dialog.destroy())
        dialog.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - dialog.winfo_reqwidth()) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - dialog.winfo_reqheight()) // 2
        dialog.geometry(f"+{max(0, x)}+{max(0, y)}")
        dialog.deiconify()
        dialog.grab_set()
        cancel.focus_set()
        self.root.wait_window(dialog)
        return choice

    def choose_joint_file(self,role):
        if self.process:
            return
        self.joint_dialog=JointFileDialog(
            self.root,role,ROLES[role],self.joint_path(role),self.joint_alias.get(role,""),
            lambda path,alias:self.select_joint_file(role,path,alias))

    def joint_path(self,role):
        if role in self.joint_choices:
            return self.joint_choices[role]
        try:
            return device_file(role,self.fields[role+"_id"].get().strip())
        except ValueError:
            return None

    def pick_joint_file(self,role):
        index=self.joint_boxes[role].current()
        if index>=0 and not self.process:
            self.select_joint_file(role,*self.joint_options[role][index])

    def select_joint_file(self,role,path,alias):
        if self.process:
            return
        if path is None:
            self.joint_choices.pop(role,None)
        else:
            self.joint_choices[role]=path
        self.joint_alias[role]=alias
        self.check_joint_choice(role,report=True)

    def refresh_joint_box(self,role):
        name=self.fields[role+"_id"].get().strip()
        try:
            default=device_file(role,name)
        except ValueError:
            default=None
        labels=[tr("设备默认")+" · "+(default.name if default else tr("ID 无效"))]
        items=[(None,"")]
        saved=aliases(role)
        for alias,path in saved.items():
            labels.append(alias+" · "+path.name)
            items.append((path,alias))
        for path in self.joint_local[role]:
            if path!=default and path not in saved.values():
                items.append((path,""))
                labels.append(path.name)
        chosen=(self.joint_choices.get(role),self.joint_alias.get(role,""))
        if chosen not in items:
            items.append(chosen)
            labels.append(tr("临时")+" · "+chosen[0].name)
        box=self.joint_boxes[role]
        self.joint_options[role]=items
        box.configure(values=labels)
        box.current(items.index(chosen))

    def check_joint_choice(self,role,report=False):
        self.refresh_joint_box(role)
        path=self.joint_path(role)
        try:
            if path is None:
                raise ValueError("设备 ID 无效")
            data=check_joint_file(path,role)
            status,color="文件有效 · 未核对",MUTED
            valid = True
            detail=f"{len(data)} 个舵机的文件格式有效，尚未核对实机。"
        except (OSError,ValueError,RuntimeError) as error:
            valid = False
            status="未找到" if str(error)=="找不到文件" else "检查失败"
            detail=str(error)
            color="#B62A3C"
        self.joint_status[role].configure(text=status,fg=color)
        if report:
            self.log(f"{ROLES[role]}　{path or '未指定文件'}\n{detail}\n")
        return path if valid else None

    def log(self,text):
        self.transcript.configure(state="normal")
        self.log_lines.append(text)
        self.transcript.insert("end", tr(text))
        self.transcript.see("end")
        self.transcript.configure(state="disabled")

    def scan(self):
        self.camera_paths = self.selected_paths()
        self.candidates={}
        try:
            rows=[(n,p.lower()) for n,kind,p in device_rows() if kind!="audio"]
            for i,(name,path) in enumerate(rows):
                if "vid_" in path:
                    self.candidates[f"USB {i}    {name}"] = path
            for k,b in self.cam_boxes.items():
                b.configure(values=list(self.candidates))
                b.set(next((name for name,p in self.candidates.items() if p==self.camera_paths.get(k)),""))
            missing = [name for k,name in (("top","顶部"), ("wrist","腕部"))
                       if self.camera_paths.get(k) and not self.cam_boxes[k].get()]
            for role,box in self.cam_boxes.items():
                if not box.get():
                    box.set(tr("未检测到所选相机" if self.camera_paths.get(role) else "选择 USB 相机"))
            if missing:
                self.summary.configure(text="未找到所选的" + "、".join(missing) +
                                       "相机。请接回原 USB 接口并刷新。",fg="#A2611E")
            else:
                self.summary.configure(text="同名相机可用「预览与互换」核对。左侧应为顶部，右侧应为腕部。",fg=MUTED)
        except Exception as error:
            for box in self.cam_boxes.values():
                box.configure(values=())
                box.set(tr("设备读取失败"))
            self.summary.configure(text=str(error),fg="#A2611E")

    def device_fields(self):
        fields = {key: field.get().strip() for key, field in self.fields.items()}
        validate_ports(fields)
        for key, text in fields.items():
            override = "SO101_" + key.upper()
            if override in os.environ and os.environ[override] != text:
                raise ValueError(f"{override} 已指定该项，请先修改环境变量并重启工作台。")
        return fields

    def persist(self,ports_only=False):
        try:
            fields = self.device_fields()
            if not ports_only:
                cams={role:self.candidates.get(box.get()) for role,box in self.cam_boxes.items()}
                if not all(cams.values()) or len(set(cams.values()))!=2:
                    raise ValueError("请绑定两台不同的 USB 相机。")
                fields["cameras"]=cams
            save_values(**fields)
            if not ports_only:
                KEYS.clear()
                KEYS.update(cams)
                self.summary.configure(text="配置已保存到本机。", fg=ACCENT)
            return True
        except Exception as error:
            messagebox.showwarning(tr("请核对设备"),tr(str(error)),parent=self.root)
            return False

    def inspect_devices(self):
        if self.process:
            return
        fields={k:v.get().strip() for k,v in self.fields.items()}
        try:
            validate_ports(fields)
        except ValueError as error:
            messagebox.showwarning(tr("请核对设备"),tr(str(error)),parent=self.root)
            return
        paths={role:self.check_joint_choice(role,report=True) for role in ROLES}
        if not all(paths.values()):
            self.hint.configure(text="请先检查两臂的文件选择。未连接串口。")
            return
        details="\n\n".join(f"{title}  {fields[role+'_port']}\n{paths[role]}"
                             for role,title in ROLES.items())
        if not messagebox.askokcancel(tr("只读核对实机"),
                tr(f"{details}\n\n读取上述串口，比较六个舵机的 ID、零位和行程。请先退出其他控制程序。"
                "核对不会使能舵机、写入参数或改变采集配置。"),parent=self.root):
            return
        self.log("正在只读比对所选文件与实机参数。\n")
        args=["--inspect"]
        for role in ROLES:
            args.extend([fields[role+"_port"],fields[role+"_id"],str(paths[role])])
        self.start_joint_worker(args)

    def begin(self,role):
        if self.process:
            return
        try:
            fields = self.device_fields()
        except ValueError as error:
            messagebox.showwarning(tr("请核对设备"), tr(str(error)), parent=self.root)
            return
        target = fields[role+"_id"] + ".json"
        if not messagebox.askokcancel(tr("校准"+ROLES[role]),
                tr(f"将保存两臂的串口和设备 ID，并按设备 ID 使用 {target}。核对列表中的其他文件不会生效。\n"
                f"连接 {fields[role+'_port']}，可能改变扭矩和舵机校准。请支撑机械臂，确认设备及周围空间。"),
                parent=self.root):
            return
        if self.persist(ports_only=True):
            self.start_joint_worker([role])

    def start_joint_worker(self,args):
        self.inspecting=args[0]=="--inspect"
        exe=Path(sys.executable)
        if exe.name.lower()=="pythonw.exe":
            exe=exe.with_name("python.exe")
        try:
            proc=subprocess.Popen([str(exe),"-B","-u",str(HERE/"joint_worker.py"),*args],stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",
                                  errors="replace",creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),
                                  env={**os.environ,"PYTHONUTF8":"1"})
        except OSError as error:
            messagebox.showerror(tr("校准启动失败"),tr(str(error)),parent=self.root)
            return
        self.process=proc
        for b in [*self.cal_buttons,*self.joint_boxes.values(),*self.arm_fields,self.save_btn,self.scan_btn]:
            b.configure(state="disabled")
        self.prompt("wait")
        if self.inspecting:
            self.hint.configure(text="正在读取实机参数，不使能舵机。")
        def pump():
            with proc.stdout:
                for line in proc.stdout:
                    self.log_queue.put(line)
            self.log_queue.put(proc.wait())
        threading.Thread(target=pump,daemon=True).start()
        self.root.after(100,self.read_log)

    def prompt(self,stage):
        for b in self.responses.winfo_children():
            b.destroy()
        text, options={
            "wait":("正在处理，请勿移动机械臂。",[]),
            "existing":("找到已有校准。选择写回旧参数，或按向导重新校准。",[("写回已有校准","keep"),("重新校准","new")]),
            "middle":("按下方示意将各关节移到行程中位，再确认。",[("确认中位","ready")]),
            "range":("按日志依次移动各关节至可动范围，完成后再保存。",[("完成并保存","finish")]),
        }[stage]
        for i,chip in enumerate(self.stages):
            chip.configure(fg=ACCENT if stage==("existing","middle","range")[i] else MUTED)
        self.hint.configure(text=text)
        for title,cmd in options:
            Button(self.responses,text=title,style="Primary.TButton",command=lambda c=cmd:self.answer(stage+"/"+c)).pack(side="left",padx=(0,5))
        if options:
            Button(self.responses,text="中止",command=lambda:self.answer("abort")).pack(side="right")

    def answer(self,text):
        self.prompt("wait")
        try:
            self.process.stdin.write(text+"\n")
            self.process.stdin.flush()
        except (OSError,ValueError):
            self.log("校准进程已断开。\n")

    def read_log(self):
        while not self.log_queue.empty():
            item=self.log_queue.get_nowait()
            if isinstance(item,int):
                self.process.stdin.close()
                self.process=None
                self.prompt("wait")
                self.hint.configure(text="校准完成，已释放串口。" if item==0 else "校准未完成。请检查日志及校准状态后再使用。")
                if self.inspecting:
                    self.hint.configure(text="核对结束，未写入参数。请查看两臂结果。" if item==0 else "读取失败，请检查串口和日志。")
                else:
                    for role in ROLES:
                        self.check_joint_choice(role)
                for b in [*self.cal_buttons,*self.arm_fields,self.save_btn,self.scan_btn]:
                    b.configure(state="normal")
                for box in self.joint_boxes.values():
                    box.configure(state="readonly")
                return
            if item.startswith("@device "):
                _,role,state=item.split()
                caption={"match":"实机匹配","mismatch":"参数不符","error":"读取失败"}[state]
                self.joint_status[role].configure(text=caption,fg="#21725D" if state=="match" else "#B62A3C")
            elif item.startswith("@prompt "):
                self.prompt(item.split()[1])
            else:
                self.log(item)
        self.root.after(100,self.read_log)

    def calibration(self):
        import so101_calibrate as cal
        cal.PORT,cal.ROBOT_ID=value("follower_port","COM5"),value("follower_id","follower_v4")
        outer=tk.Frame(self.extra,bg=PAPER)
        outer.grid(sticky="nsew")
        outer.columnconfigure(0,weight=1)
        outer.rowconfigure(1,weight=1)
        top=tk.Frame(outer,bg=PAPER,padx=26,pady=11)
        top.grid(row=0,column=0,sticky="ew")
        label(top,"相机标定",17,INK,True).pack(side="left",padx=(0,10))
        sessions=ttk.Combobox(top,state="readonly",width=25)
        sessions.pack(side="left",padx=(0,10))
        parent=HERE/"camera_sessions"
        def open_session(path):
            if self.camera:
                if self.camera.busy:
                    return
                self.camera.stop()
                self.camera.win.destroy()
            frame = tk.Frame(outer, bg=PAPER)
            frame.grid(row=1, column=0, sticky="nsew", padx=18, pady=(0, 6))
            self.camera = cal.Studio(frame, path, start=False)
            sessions.configure(values=[p.name for p in sorted(parent.iterdir(),reverse=True) if p.is_dir()])
            sessions.set(path.name)
        def import_copy():
            src=filedialog.askdirectory(parent=self.root,title=tr("导入历史标定批次（创建独立副本）"))
            if not src:
                return
            try:
                path=cal.import_session(Path(src),parent)
                open_session(path)
                self.camera.history.set(True)
                self.camera.toggle_history()
            except Exception as err:
                messagebox.showerror(tr("导入失败"),tr(str(err)),parent=self.root)
        sessions.bind("<<ComboboxSelected>>",lambda e:open_session(parent/sessions.get()))
        Button(top,text="新建批次",command=lambda:open_session(parent/cal.stamp())).pack(side="left")
        Button(top,text="导入历史批次",command=import_copy).pack(side="left",padx=6)
        label(top,"换板位先拍顶部验收，随后拍腕部。",9,MUTED).pack(side="right")
        paths=sorted(p for p in parent.glob("*") if p.is_dir())
        open_session(paths[-1] if paths else parent/cal.stamp())
