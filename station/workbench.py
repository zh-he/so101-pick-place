"""One Tk event loop, one owner of the SO-101 hardware at a time."""
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk, messagebox

from camera_pair import KEYS, device_rows
from settings import HERE, value, save_values
from so101_dp60k import ACT, TRIM, LOCAL, FAST, SSH_ENDPOINT, LOCAL_ENDPOINT, PI05, COTRAIN
from so101_station_view import FONT, PAPER, WHITE, INK, MUTED, LINE, ACCENT

MODES = {
    "本机    ACT  /  Trim 100k": (LOCAL_ENDPOINT, ACT),
    "本机    DP  /  Trim 100k": (LOCAL_ENDPOINT, TRIM),
    "远程    π₀.₅  /  真机 10k": (SSH_ENDPOINT, PI05),
    "远程    π₀.₅  /  联合训练 20k": (SSH_ENDPOINT, COTRAIN),
    "本机    DP  /  原版 100k": (LOCAL_ENDPOINT, LOCAL),
    "远程    DP  /  原版 60k": (SSH_ENDPOINT, FAST),
}
PAGES = {"devices": "设备校准", "collect": "示范采集", "camera": "相机标定", "test": "策略测试"}
NAVY = "#102D3C"
MINT = "#97E6D6"
ROLES = {"leader": "主臂", "follower": "从臂"}
DEFAULTS = {"leader_port": "COM6", "leader_id": "leader_v2",
            "follower_port": "COM5", "follower_id": "follower_v4"}


def label(parent, text, size=10, color=INK, bold=False, **kw):
    return tk.Label(parent, text=text, bg=parent.cget("bg"), fg=color, anchor="w",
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
        self.camera = self.process = self.device_view = None
        self.log_queue = queue.Queue()
        self.nav = tk.Frame(self.root, bg=NAVY, padx=20)
        self.nav.grid(row=0, column=0, sticky="ew")
        label(self.nav, "SO-101", 16, WHITE, True).pack(side="left", padx=(0, 19), pady=11)
        self.links = {}
        for key, text in PAGES.items():
            b = tk.Button(self.nav, text=text, font=(FONT, 10, "bold"), fg="#D4E3E7",
                          bg=NAVY, activebackground="#214754", activeforeground=WHITE,
                          bd=0, relief="flat", padx=12, pady=8, cursor="hand2",
                          command=lambda page=key: self.select(page))
            b.pack(side="left", fill="y")
            self.links[key] = b
        self.actions = tk.Frame(self.nav, bg=NAVY)
        self.actions.pack(side="right")
        self.state = label(self.nav, "待机", 10, MINT, True)
        self.state.pack(side="right", padx=8)
        self.extra = tk.Frame(self.root, bg=PAPER)
        self.extra.grid(row=1, column=0, rowspan=2, sticky="nsew")
        self.extra.rowconfigure(0, weight=1)
        self.extra.columnconfigure(0, weight=1)

    def sync(self, phase):
        locked = self.process is not None or phase not in ("idle","done","failed")
        for key, b in self.links.items():
            active = key == self.page
            fg = MINT if active else "#CCDBE2"
            b.configure(bg="#214755" if active else NAVY, fg=fg,
                        disabledforeground=fg if active else "#829EAB",
                        state="disabled" if locked else "normal")
        if self.page in ("devices","camera"):
            self.state.configure(text="正在校准" if self.process else "双相机工作站")
        else:
            self.state.configure(text="")

    def prepare_close(self):
        if self.process:
            messagebox.showinfo("设备校准", "请先完成或中止当前校准，等待释放串口。", parent=self.root)
            return False
        if self.camera:
            if self.camera.busy:
                return False
            self.camera.stop()
        return True

    def select(self, key):
        app = self.app
        if key not in PAGES or self.process or app.session.phase not in ("idle", "done", "failed"):
            return
        if app.worker and app.worker.is_alive():
            return
        if self.camera:
            if self.camera.busy:
                return
            self.camera.stop()
        if app.preview and key in ("devices","camera"):
            app.preview.stopping.set()
            self.state.configure(text="正在释放相机")
            before = self.page
            self.root.after(80, lambda: self.select(key) if self.page == before else None)
            return
        if app.settings_window and app.settings_window.winfo_exists():
            app.settings_window.destroy()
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
            else:
                self.calibration()
        app.last_controls = None
        app.refresh()

    def devices(self):
        content = tk.Frame(self.extra, bg=PAPER, padx=24, pady=20)
        content.grid(sticky="nsew")
        content.columnconfigure(0, weight=5, uniform="panel")
        content.columnconfigure(1, weight=6, uniform="panel")
        content.rowconfigure(2, weight=1)
        label(content, "设备与关节校准", 19, INK, True).grid(row=0,column=0,columnspan=2,sticky="w")
        label(content, "核对主从臂和相机角色。只有手动开始校准时才会连接对应串口。",10,MUTED).grid(
            row=1,column=0,columnspan=2,sticky="w",pady=(3,17))
        def card(col,title):
            frame=tk.Frame(content,bg=WHITE,padx=18,pady=16,highlightbackground="#DDE6E9",highlightthickness=1)
            frame.grid(row=2,column=col,sticky="nsew",padx=(0,7) if col==0 else (7,0))
            label(frame,title,13,INK,True).pack(fill="x",pady=(0,10))
            return frame
        left=card(0,"连接配置")
        self.fields={}
        for role,caption in ROLES.items():
            label(left,caption+"串口与设备 ID",10,MUTED).pack(fill="x")
            row=tk.Frame(left,bg=WHITE)
            row.pack(fill="x",pady=(3,10))
            for suffix,w in (("_port",8),("_id",18)):
                k=role+suffix
                var=self.fields[k]=tk.StringVar(value=value(k,DEFAULTS[k]))
                ttk.Entry(row,textvariable=var,width=w).pack(side="left",fill="x",expand=suffix=="_id",padx=(0,6))
        self.cam_boxes={}
        for role,name in (("top","顶部相机"),("wrist","腕部相机")):
            label(left,name,10,MUTED).pack(fill="x")
            box=self.cam_boxes[role]=ttk.Combobox(left,state="readonly")
            box.pack(fill="x",pady=(3,8))
        bottom=tk.Frame(left,bg=WHITE)
        bottom.pack(fill="x",pady=5)
        self.scan_btn=ttk.Button(bottom,text="刷新设备",command=self.scan)
        self.scan_btn.pack(side="left")
        self.save_btn=ttk.Button(bottom,text="保存配置",command=self.persist)
        self.save_btn.pack(side="right")
        self.summary=label(left,"",9,MUTED,wraplength=365)
        self.summary.pack(fill="x",pady=(5,0))
        right=card(1,"关节校准")
        label(right,"01    选择设备并确认校准文件",11,INK,True).pack(fill="x")
        controls=tk.Frame(right,bg=WHITE)
        controls.pack(fill="x",pady=(8,13))
        self.cal_buttons=[]
        for role,title in ROLES.items():
            b=ttk.Button(controls,text="校准"+title,style="Primary.TButton",command=lambda role=role:self.begin(role))
            b.pack(side="left",padx=(0,8))
            self.cal_buttons.append(b)
        label(right,"02    按提示记录中位和关节范围",11,INK,True).pack(fill="x")
        self.hint=label(right,"已有校准仍有效时可直接切换到其他页。校准时请支撑机械臂，按当前步骤操作。",10,MUTED,wraplength=440)
        self.hint.pack(fill="x",pady=(4,9))
        self.responses=tk.Frame(right,bg=WHITE)
        self.responses.pack(fill="x",pady=4)
        self.transcript=tk.Text(right,height=6,width=28,wrap="word",bd=0,padx=12,pady=9,
                                bg="#EEF4F5",fg="#334F5C",font=(FONT,9),state="disabled")
        self.transcript.pack(expand=True,fill="both",pady=(6,0))
        self.log("就绪。校准文件由 LeRobot 按设备 ID 管理。\n")
        self.scan()

    def log(self,text):
        self.transcript.configure(state="normal")
        self.transcript.insert("end", text)
        self.transcript.see("end")
        self.transcript.configure(state="disabled")

    def scan(self):
        self.candidates={}
        try:
            rows=[(n,p.lower()) for n,kind,p in device_rows() if kind!="audio"]
            for i,(name,path) in enumerate(rows):
                if "vid_" in path:
                    self.candidates[f"USB {i}    {name}"] = path
            for k,b in self.cam_boxes.items():
                b.configure(values=list(self.candidates))
                b.set(next((name for name,p in self.candidates.items() if p==KEYS.get(k)),""))
            missing = [name for k,name in (("top","顶部"), ("wrist","腕部"))
                       if KEYS.get(k) and not self.cam_boxes[k].get()]
            if missing:
                self.summary.configure(text="未找到已绑定的" + "、".join(missing) +
                                       "相机。请接回原 USB 接口并刷新，系统不会切换到内置摄像头。",fg="#9D541C")
            else:
                self.summary.configure(text="按设备标识绑定。请在预览中核实左右视角，勿选笔记本内置相机。",fg=MUTED)
        except Exception as error:
            self.summary.configure(text=str(error))

    def persist(self,ports_only=False):
        fields={k:v.get().strip() for k,v in self.fields.items()}
        try:
            validate_ports(fields)
            if not ports_only:
                cams={role:self.candidates.get(box.get()) for role,box in self.cam_boxes.items()}
                if not all(cams.values()) or len(set(cams.values()))!=2:
                    raise ValueError("请绑定两台不同的 USB 相机。")
                fields["cameras"]=cams
            save_values(**fields)
            if not ports_only:
                KEYS.clear()
                KEYS.update(cams)
            self.summary.configure(text="已保存到本机。切换到采集或测试页可打开预览。")
            return True
        except Exception as error:
            messagebox.showwarning("请核对设备",str(error),parent=self.root)
            return False

    def begin(self,role):
        if self.process or not self.persist(ports_only=True):
            return
        if not messagebox.askokcancel("校准"+ROLES[role],f"连接 {value(role+'_port')}，可能改变扭矩和舵机校准。请支撑机械臂，确认设备及周围空间。",parent=self.root):
            return
        exe=Path(sys.executable)
        if exe.name.lower()=="pythonw.exe":
            exe=exe.with_name("python.exe")
        try:
            proc=subprocess.Popen([str(exe),"-B","-u",str(HERE/"joint_worker.py"),role],stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",
                                  errors="replace",creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),
                                  env={**os.environ,"PYTHONUTF8":"1"})
        except OSError as error:
            messagebox.showerror("校准启动失败",str(error),parent=self.root)
            return
        self.process=proc
        for b in [*self.cal_buttons,self.save_btn,self.scan_btn]:
            b.configure(state="disabled")
        self.prompt("wait")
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
        self.hint.configure(text=text)
        for title,cmd in options:
            ttk.Button(self.responses,text=title,style="Primary.TButton",command=lambda c=cmd:self.answer(stage+"/"+c)).pack(side="left",padx=(0,5))
        if options:
            ttk.Button(self.responses,text="中止",command=lambda:self.answer("abort")).pack(side="right")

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
                for b in [*self.cal_buttons,self.save_btn,self.scan_btn]:
                    b.configure(state="normal")
                return
            if item.startswith("@prompt "):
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
        top=tk.Frame(outer,bg=WHITE,padx=14,pady=6)
        top.grid(row=0,column=0,sticky="ew")
        label(top,"标定批次",10,INK,True).pack(side="left",padx=(0,10))
        sessions=ttk.Combobox(top,state="readonly",width=27)
        sessions.pack(side="left",padx=(0,10))
        canvas=tk.Canvas(outer,bg=PAPER,highlightthickness=0)
        canvas.grid(row=1,column=0,sticky="nsew")
        for orient,options in (("vertical",dict(row=1,column=1,sticky="ns")),("horizontal",dict(row=2,column=0,sticky="ew"))):
            scrollbar=ttk.Scrollbar(outer,orient=orient,command=canvas.yview if orient=="vertical" else canvas.xview)
            scrollbar.grid(**options)
            canvas.configure(**{("yscrollcommand" if orient=="vertical" else "xscrollcommand"):scrollbar.set})
        parent=HERE/"camera_sessions"
        def open_session(path):
            if self.camera:
                if self.camera.busy:
                    return
                self.camera.stop()
                self.camera.win.destroy()
            canvas.delete("all")
            frame=tk.Frame(canvas,bg=PAPER)
            win=canvas.create_window(0,0,anchor="nw",window=frame)
            self.camera=cal.Studio(frame,path,start=False)
            def resized(event=None):
                canvas.coords(win,max(0,(canvas.winfo_width()-frame.winfo_reqwidth())//2),0)
                canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.bind("<Configure>",resized)
            frame.bind("<Configure>",resized)
            sessions.configure(values=[p.name for p in sorted(parent.iterdir(),reverse=True) if p.is_dir()])
            sessions.set(path.name)
        sessions.bind("<<ComboboxSelected>>",lambda e:open_session(parent/sessions.get()))
        ttk.Button(top,text="新建批次",command=lambda:open_session(parent/cal.stamp())).pack(side="left")
        label(top,"换板位先拍顶部验收，随后拍腕部。",9,MUTED).pack(side="right")
        paths=sorted(p for p in parent.glob("*") if p.is_dir())
        open_session(paths[-1] if paths else parent/cal.stamp())
