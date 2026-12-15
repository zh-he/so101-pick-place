"""Native presentation components for the two-camera station."""
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

PAPER = "#F1F5F6"
WHITE = "#FFFFFF"
INK = "#112C3A"
MUTED = "#506975"
LINE = "#DEDEE1"
ACCENT = "#00766D"
VIEW_BG = "#E5ECEF"
FONT = "Microsoft YaHei UI"


def set_theme(root):
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", font=(FONT, 10), foreground=INK, background=WHITE)
    style.configure("TFrame", background=WHITE)
    style.configure("TLabel", background=WHITE)
    style.configure("TEntry", padding=5, fieldbackground=WHITE, bordercolor=LINE)
    style.configure("TSpinbox", padding=5, fieldbackground=WHITE, bordercolor=LINE)
    style.configure("TButton", font=(FONT, 10), padding=(14, 8), borderwidth=0,
                    background="#EBEBED", foreground=INK, focuscolor="#8A8A91")
    style.map("TButton", background=[("pressed", "#D5D5D9"), ("active", "#E1E1E5")])
    style.configure("Primary.TButton", font=(FONT, 10, "bold"), padding=(20, 8),
                    background=ACCENT, foreground=WHITE, focuscolor="#B9C5FF")
    style.map("Primary.TButton", background=[("disabled","#E5E5E8"),("pressed","#07574F"),("active","#05655E")],
              foreground=[("disabled", MUTED),("!disabled",WHITE)])
    style.configure("Quiet.TButton", background=WHITE, foreground=MUTED, padding=(10, 8))
    style.map("Quiet.TButton", background=[("active","#F2F2F3")])
    style.configure("Nav.TButton", background="#214755", foreground=WHITE, padding=(11,7))
    style.map("Nav.TButton", background=[("active","#305C69")],
              foreground=[("disabled","#9FB2B7"),("!disabled",WHITE)])
    style.configure("TCombobox", padding=5, bordercolor="#C5D4D9", arrowsize=14)
    style.map("TCombobox", fieldbackground=[("readonly",WHITE)],
              selectbackground=[("readonly",WHITE)], selectforeground=[("readonly",INK)])
    style.map("TEntry", bordercolor=[("focus",ACCENT)], fieldbackground=[("!disabled",WHITE)],
              selectbackground=[("focus",ACCENT)], selectforeground=[("focus",WHITE)])


def arm_mark(parent):
    size = 38
    c = tk.Canvas(parent, width=size, height=size, highlightthickness=0, bg=WHITE)
    c.create_polygon(8,2, 30,2, 36,2, 36,8, 36,30, 36,36, 30,36,
                     8,36, 2,36, 2,30, 2,8, 2,2, smooth=True, outline="", fill=INK)
    c.create_line(10, 28, 23, 28, width=2.2, fill=WHITE)
    c.create_line(15, 27, 12, 18, 21, 11, 26, 16, width=2.2, fill=WHITE, joinstyle="round")
    for x,y in ((12,18),(21,11)):
        c.create_oval(x-2,y-2,x+2,y+2,fill=INK,outline=WHITE,width=1.5)
    c.create_line(24, 17, 26, 19, 29, 16, width=1.6, fill=WHITE)
    return c


class CameraPane(tk.Frame):
    def __init__(self, parent, title, index):
        super().__init__(parent, bg=PAPER)
        caption = tk.Frame(self, bg=PAPER)
        caption.pack(side="top", fill="x", pady=(0,7))
        tk.Label(caption, text=title, font=(FONT, 12, "bold"), fg=INK, bg=PAPER).pack(side="left")
        self.source = tk.Label(caption, text=f"USB {index}", font=("Segoe UI", 10), fg=MUTED, bg=PAPER)
        self.source.pack(side="right")
        self.index = index
        self.canvas = tk.Canvas(self, width=160, height=100, bg=VIEW_BG,
                                bd=0, highlightthickness=0, takefocus=0)
        self.canvas.pack(fill="both", expand=True)
        self.mat = None
        self.frame = None
        self.photo = None
        self.mode = "offline"
        self.image_item = self.canvas.create_image(0,0,anchor="center")
        self.canvas.bind("<Configure>", lambda _: self.draw())

    def display(self, mode, frame=None):
        changed = self.mode != mode
        self.mode = mode
        if changed:
            suffix = {"offline":"", "live":"实时", "review":"回放", "waiting":"等待画面", "still":"静态画面"}[mode]
            self.source.configure(text=f"USB {self.index}" + (f"   ·   {suffix}" if suffix else ""))
        if mode in ("offline", "waiting"):
            self.frame = None
        elif frame is not None:
            self.frame = frame
        if changed or frame is not None:
            self.draw()

    def draw(self):
        c = self.canvas
        w, h = c.winfo_width(), c.winfo_height()
        if min(w, h) < 3:
            return
        x,y = w/2, h/2
        c.delete("empty")
        if self.frame is not None:
            img = Image.fromarray(self.frame)
            scale = min(w/img.width, h/img.height)
            size = (max(1,round(img.width*scale)),max(1,round(img.height*scale)))
            self.photo = ImageTk.PhotoImage(img.resize(size, Image.Resampling.BILINEAR))
            c.configure(bg="#181818")
            c.coords(self.image_item, x, y)
            c.itemconfigure(self.image_item,image=self.photo,state="normal")
            if self.mat is not None:
                self.mat.draw(self.frame,size)
            return
        if self.mat is not None:
            self.mat.draw(None,None)
        self.photo = None
        c.configure(bg=VIEW_BG)
        c.itemconfigure(self.image_item,state="hidden",image="")
        c.create_rectangle(1,1,w-1,h-1,outline=LINE,tags="empty")
        if h >= 94:
            # A pair of optical brackets makes the empty viewport recognizable on both pale and dark displays.
            y -= 7
            for side in (-1,1):
                c.create_line(x+side*11,y-10,x+side*18,y-10,x+side*18,y-4,
                              fill="#87878E",width=2,tags="empty")
                c.create_line(x+side*11,y+10,x+side*18,y+10,x+side*18,y+4,
                              fill="#87878E",width=2,tags="empty")
            c.create_oval(x-5,y-5,x+5,y+5,outline="#87878E",width=2,tags="empty")
            y += 30
        c.create_text(x,y,text="相机未连接" if self.mode=="offline" else "正在等待画面",
                      font=(FONT,10),fill=MUTED,tags="empty")


def edit_settings(parent, is_eval, target, remote, on_apply, chunk_steps=8, rtc_enabled=True, assisted_start=False):
    """Edit a draft so cancelling the dialog leaves the current batch alone."""
    dialog = tk.Toplevel(parent, bg=WHITE)
    dialog.withdraw()
    dialog.title("推理与批次设置" if is_eval else "批次设置")
    dialog.transient(parent)
    pane = tk.Frame(dialog, bg=WHITE, padx=22, pady=18)
    pane.pack(fill="both",expand=True)
    tk.Label(pane,text=dialog.title(),font=(FONT,16,"bold"),bg=WHITE,fg=INK).pack(anchor="w",pady=(0,14))
    labels = ["目标条数"] + (["GPU 服务地址","部署名","动作语义"] if is_eval else [])
    values = [str(target)] + (list(remote) if is_eval else [])
    fields = []
    if is_eval:
        from so101_dp60k import ACT, COTRAIN, PI05
        from so101_policy_sr import SEMANTICS
        from workbench import MODES as modes
        custom = "自定义远程服务"
        current = next((k for k,v in modes.items() if tuple(remote[:2]) == v), custom)
        preset = tk.StringVar(dialog, value=current)
        tk.Label(pane,text="推理模型",font=(FONT,10),fg=MUTED,bg=WHITE).pack(anchor="w")
        selector = ttk.Combobox(pane, state="readonly", textvariable=preset, values=(*modes, custom), width=38)
        selector.pack(fill="x",pady=(3,10))
    custom_fields = tk.Frame(pane,bg=WHITE)
    steps_field = tk.Frame(pane,bg=WHITE)
    steps = tk.StringVar(dialog,value=str(chunk_steps))
    rtc = tk.BooleanVar(dialog, value=rtc_enabled)
    assisted = tk.BooleanVar(dialog, value=assisted_start)
    if is_eval:
        ttk.Checkbutton(pane,text="辅助起步 · 从当前姿态叠加成功录像的起步动作，再运行策略",variable=assisted).pack(anchor="w",pady=(0,8))
        steps_label = tk.Label(steps_field,font=(FONT,10),fg=MUTED,bg=WHITE)
        steps_label.pack(anchor="w")
        step_picker = ttk.Combobox(steps_field,state="readonly",textvariable=steps)
        step_picker.pack(fill="x",pady=(3,10))
        rtc_button = ttk.Checkbutton(steps_field,text="RTC · 执行时预测下一段动作",variable=rtc)
        rtc_button.pack(anchor="w",pady=(0,8))
    for name,value in zip(labels,values):
        group = pane if not fields else custom_fields
        tk.Label(group,text=name,font=(FONT,10),fg=MUTED,bg=WHITE).pack(anchor="w")
        var = tk.StringVar(dialog,value=value)
        field = ttk.Entry(group, textvariable=var, width=42 if is_eval else 24)
        field.pack(fill="x",pady=(3,10))
        fields.append((field,var))
    error = tk.Label(pane,text="",fg="#9A482B",bg=WHITE,font=(FONT,9))
    error.pack(anchor="w")
    if is_eval:
        if current != custom:
            for (_,var),value in zip(fields[1:], ("tcp/127.0.0.1:7447","so101-pick-place",SEMANTICS)):
                var.set(value)
        def show_options(event=None):
            if preset.get() == custom:
                steps_field.pack_forget()
                custom_fields.pack(fill="x",before=error)
            else:
                pi05 = modes[preset.get()][1] in (PI05, COTRAIN)
                act = modes[preset.get()][1] == ACT
                limit = 50 if pi05 else 15
                steps_label.configure(text=f"每次执行步数（预测窗口 H = {50 if pi05 else 100 if act else 16}）")
                step_picker.configure(values=list(range(1,limit+1)))
                steps.set(str(min(int(steps.get()),limit)))
                rtc_button.configure(state="disabled" if act else "normal")
                if act or event is not None:
                    rtc.set(not act)
                if event is not None:
                    assisted.set(False)
                custom_fields.pack_forget()
                steps_field.pack(fill="x",before=error)
        selector.bind("<<ComboboxSelected>>",show_options)
        show_options()
    def apply(*_):
        vals = [var.get().strip() for _,var in fields]
        if is_eval and preset.get() in modes:
            vals[1:] = [*modes[preset.get()], SEMANTICS]
        if not vals[0].isascii() or not vals[0].isdecimal() or int(vals[0]) < 1:
            error.configure(text="目标条数须为正整数。")
            return
        if any(not value for value in vals[1:]):
            error.configure(text="请填写服务地址、部署名和动作语义。")
            return
        on_apply(int(vals[0]), vals[1:], int(steps.get()), rtc.get(), assisted.get())
        dialog.destroy()
    buttons = tk.Frame(pane,bg=WHITE)
    buttons.pack(fill="x")
    ttk.Button(buttons,text="应用",style="Primary.TButton",command=apply).pack(side="right")
    ttk.Button(buttons,text="取消",style="Quiet.TButton",command=dialog.destroy).pack(side="right",padx=6)
    dialog.bind("<Escape>",lambda _:dialog.destroy())
    dialog.bind("<Return>",apply)
    dialog.update_idletasks()
    x = max(0,min(parent.winfo_rootx()+(parent.winfo_width()-dialog.winfo_reqwidth())//2,
                  dialog.winfo_screenwidth()-dialog.winfo_reqwidth()-15))
    y = max(0,min(parent.winfo_rooty()+(parent.winfo_height()-dialog.winfo_reqheight())//2,
                  dialog.winfo_screenheight()-dialog.winfo_reqheight()-70))
    dialog.geometry(f"+{x}+{y}")
    dialog.resizable(False,False)
    dialog.deiconify()
    dialog.grab_set()
    fields[0][0].focus_set()
    fields[0][0].selection_range(0,tk.END)
    return dialog
