"""Read-only SSH checkpoint picker. Only the Tk thread touches widgets."""
import base64
import json
from pathlib import Path, PurePosixPath
import queue
import subprocess
import threading
import tkinter as tk
from studio_i18n import Button, Label, tr
from tkinter import ttk

from policy_options import ACT_MODELS, COTRAIN, LANGUAGE, remote_directory
from so101_dp60k import remote_host, remote_command
from settings import value
from studio_theme import FONT, WHITE, INK, MUTED, ACCENT, LINE, icon


def list_remote(model, path, *, route=None):
    kind = "pi05" if model in LANGUAGE else "act" if model in ACT_MODELS else "diffusion"
    script = base64.b64encode(Path(__file__).with_name("remote_listing.py").read_bytes()).decode("ascii")
    code = f"import base64;exec(base64.b64decode('{script}'))"
    args = remote_command(model == COTRAIN, ["-B", "-c", code, remote_directory(path), kind],route=route)
    try:
        run = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=25,
                             creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("SSH 连接超时。请检查网络或手动填写远程目录。") from exc
    if run.returncode:
        if "timed out" in run.stderr.lower():
            raise RuntimeError("SSH 连接超时。请检查网络和跳板机，或取消后手动填写目录。")
        detail = run.stderr.strip().splitlines()
        raise RuntimeError("远程浏览失败，" + (detail[-1][:125] if detail else "请检查 SSH 连接和远程 Python。"))
    for line in reversed(run.stdout.splitlines()):
        if line.startswith("SO101_DIR "):
            data = json.loads(line[len("SO101_DIR "):])
            if data.get("error") == "denied":
                raise ValueError("没有权限读取此目录。请选择其他目录。")
            if data.get("error") == "path":
                raise ValueError("找不到该目录。请检查路径或返回主目录。")
            return data
    raise RuntimeError("服务器没有返回目录列表。仍可手动填写远程目录。")


class RemoteBrowser(tk.Toplevel):
    def __init__(self, owner, model, start, on_select, *, route=None):
        super().__init__(owner, bg=WHITE)
        self.withdraw()
        self.transient(owner)
        self.title(tr("浏览远程目录"))
        self.model = model
        self.route = route
        self.on_select = on_select
        self.busy = False
        self.checkpoint = ""
        self.parent_path = ""
        self.folder = ""
        self.path = tk.StringVar(self, value=start.strip() or "~/")
        pane = tk.Frame(self,bg=WHITE,padx=20,pady=16)
        pane.pack(fill="both",expand=True)
        top = tk.Frame(pane,bg=WHITE)
        top.pack(fill="x")
        host = route.host if route else remote_host(model == COTRAIN)
        if route is None and model == COTRAIN and value("cotrain_label"):
            host = value("cotrain_label") + "  ·  " + host
        Label(top,text=host,font=(FONT,12,"bold"),fg=INK,bg=WHITE,
                 anchor="w").pack(side="left",fill="x",expand=True)
        self.home = Button(top,text="主目录",style="Link.TButton",command=lambda:self.load("~/"))
        self.home.pack(side="right")
        self.up = Button(top,text="上一级",style="Link.TButton",command=lambda:self.load(self.parent_path))
        self.up.pack(side="right")
        bar = tk.Frame(pane,bg=WHITE)
        bar.pack(fill="x",pady=(8,12))
        self.entry = ttk.Entry(bar,textvariable=self.path,font=("Segoe UI",10))
        self.entry.pack(side="left",fill="x",expand=True)
        self.entry.bind("<Return>",lambda _:self.load(self.path.get()))
        self.go = Button(bar,text="前往",command=lambda:self.load(self.path.get()))
        self.go.pack(side="right",padx=(8,0))
        self.path.trace_add("write",self.edited)
        box = tk.Frame(pane,bg=WHITE,highlightthickness=1,highlightbackground=LINE)
        box.pack(fill="both",expand=True)
        style=ttk.Style(self)
        style.configure("Folder.Treeview",fieldbackground=WHITE,background=WHITE,foreground=INK,
                        font=(FONT,10),rowheight=30,borderwidth=0)
        style.map("Folder.Treeview",background=[("selected","#E9EDFF")],foreground=[("selected",ACCENT)])
        self.listing = ttk.Treeview(box,show="tree",style="Folder.Treeview",selectmode="browse",height=8)
        self.listing.tag_configure("file",foreground=MUTED)
        scroll = ttk.Scrollbar(box,orient="vertical",command=self.listing.yview)
        self.listing.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right",fill="y")
        self.listing.pack(fill="both",expand=True)
        self.listing.bind("<Double-Button-1>",self.open_child)
        self.listing.bind("<Return>",self.open_child)
        self.note = Label(pane,bg=WHITE,fg=MUTED,font=(FONT,9),anchor="w",justify="left",
                             wraplength=535,height=2)
        self.note.pack(fill="x",pady=8)
        foot = tk.Frame(pane,bg=WHITE)
        foot.pack(fill="x")
        self.choose = Button(foot,text="选择当前模型",style="Primary.TButton",command=self.select)
        self.choose.pack(side="right")
        Button(foot,text="取消",command=self.close).pack(side="right",padx=8)
        self.owner = owner
        self.protocol("WM_DELETE_WINDOW",self.close)
        self.bind("<Escape>",lambda _:self.close())
        self.minsize(480,360)
        self.geometry(f"606x480+{max(0,owner.winfo_rootx()-16)}+{max(0,owner.winfo_rooty())}")
        self.deiconify()
        self.grab_set()
        self.load(self.path.get())

    def edited(self,*_):
        self.checkpoint = ""
        self.choose.configure(state="disabled")
        if not self.busy:
            self.listing.delete(*self.listing.get_children())
            self.up.configure(state="disabled")
            self.note.configure(text="按 Enter 打开输入的目录。",fg=MUTED)

    def open_child(self,event):
        if self.busy:
            return
        item = self.listing.identify_row(event.y) if event.keysym != "Return" else self.listing.focus()
        if item and not self.listing.tag_has("file",item):
            self.load(str(PurePosixPath(self.folder) / self.listing.item(item,"text")))

    def load(self,path):
        if self.busy:
            return
        self.busy = True
        self.path.set(path)
        self.listing.delete(*self.listing.get_children())
        for widget in (self.entry,self.go,self.up,self.home):
            widget.configure(state="disabled")
        self.note.configure(text="正在通过 SSH 读取目录…",fg=MUTED)
        self.entry.xview_moveto(1)
        replies = queue.Queue()
        model = self.model
        def worker():
            try:
                replies.put(list_remote(model,path,route=self.route))
            except Exception as error:
                replies.put(str(error))
        threading.Thread(target=worker,daemon=True).start()
        self.after(60,self.poll,replies)

    def poll(self,replies):
        try:
            data = replies.get_nowait()
        except queue.Empty:
            self.after(60,self.poll,replies)
            return
        for widget in (self.entry,self.go,self.home):
            widget.configure(state="normal")
        if isinstance(data,str):
            self.busy = False
            self.note.configure(text=data,fg="#A64734")
            return
        self.folder,self.parent_path = data["folder"],data["parent"]
        self.path.set(self.folder)
        self.entry.xview_moveto(1)
        self.busy = False
        if self.folder!=self.parent_path:
            self.up.configure(state="normal")
        for name in data["children"]:
            self.listing.insert("","end",text=name,image=icon(self,"folder",ACCENT,17))
        self.checkpoint=data["checkpoint"]
        kind = "π₀.₅" if self.model in LANGUAGE else "ACT" if self.model in ACT_MODELS else "DP"
        if self.checkpoint:
            message = f"已找到 {kind} 模型，可选择当前目录。"
            if self.checkpoint != self.folder:
                message = f"已找到 {kind} 模型，将使用子目录 pretrained_model。"
            elif data.get("weights_bytes"):
                size = data["weights_bytes"] / (1024**3)
                for filename in (f"model.safetensors    ·    {size:.2f} GiB", "config.json",
                                 "policy_preprocessor.json", "policy_postprocessor.json"):
                    self.listing.insert("","end",text="    "+filename,tags=("file",))
            self.choose.configure(state="normal")
        elif data.get("missing"):
            message = f"模型缺少 {data['missing']}，请检查目录。"
        elif data.get("error") == "type":
            message = f"模型类型不匹配。请选择 {kind} 模型。"
        elif data.get("error") == "config":
            message = "无法解析 config.json。"
        elif data.get("error") == "unreadable":
            message = "当前 SSH 账号无法读取模型权重或归一化文件。请选择可读的部署目录。"
        elif not data["children"]:
            message = "此处没有可选模型或子目录，请返回上一级。"
        else:
            message = "双击打开文件夹，进入包含配置和权重的模型目录。"
        self.note.configure(text=message,fg=ACCENT if self.checkpoint else MUTED)

    def select(self):
        if self.checkpoint and not self.busy:
            self.on_select(self.checkpoint)
            self.close()

    def close(self):
        self.destroy()
        if self.owner.winfo_exists():
            self.owner.grab_set()
            self.owner.focus_set()
