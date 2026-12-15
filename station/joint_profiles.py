"""Local shortcuts to read-only calibration files, separate from LeRobot device bindings."""
from pathlib import Path
import tkinter as tk
from studio_i18n import Button, Label, tr
from tkinter import filedialog, ttk

from joint_files import calibration_dir, check_joint_file
from settings import save_values, value
from studio_theme import FONT, INK, MUTED, WHITE, icon


def aliases(role):
    items = value(role + "_joint_aliases", {})
    if not isinstance(items, dict):
        return {}
    return {name: Path(path) for name, path in items.items()
            if name.strip() and isinstance(path, str) and Path(path).is_absolute()}


def save_alias(role, old, name, path):
    """Forget or rename a shortcut without manipulating the underlying file."""
    items = aliases(role)
    if old:
        items.pop(old, None)
    if path is not None:
        name = name.strip()
        if not name or len(name) > 32 or not name.isprintable() or name.startswith("设备默认"):
            raise ValueError("请输入 1 至 32 个字符的别名，不能以“设备默认”开头。")
        if name.casefold() in {item.casefold() for item in items}:
            raise ValueError("该机械臂已有同名文件，请换一个别名。")
        if path in items.values():
            raise ValueError("文件已有别名，请在下拉框选中后编辑。")
        items[name] = path
    save_values(**{role + "_joint_aliases": {k: str(v) for k,v in items.items()}})


class JointFileDialog(tk.Toplevel):
    """Browse one directory and save a shortcut only when the operator supplies an alias."""
    def __init__(self, parent, role, title, current, alias, on_select):
        super().__init__(parent, bg=WHITE)
        self.withdraw()
        self.title(tr(title + "核对文件"))
        self.transient(parent)
        self.resizable(False, False)
        self.role, self.editing, self.on_select = role, alias, on_select
        self.directory = tk.StringVar(self, value=str(current.parent if current else calibration_dir(role)))
        self.filename = tk.StringVar(self, value=current.name if current else "")
        self.alias = tk.StringVar(self, value=alias)
        pane = tk.Frame(self, bg=WHITE, padx=24, pady=20)
        pane.pack(fill="both", expand=True)
        pane.columnconfigure(0, weight=1)

        def label(row, text, size=10, color=INK):
            w = Label(pane, text=text, bg=WHITE, fg=color, font=(FONT,size),
                         justify="left", anchor="w", wraplength=496)
            w.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(9,4))
            return w

        Label(pane, text=self.title(), font=(FONT,15,"bold"), fg=INK, bg=WHITE).grid(
            row=0, column=0, sticky="w")
        self.new_btn = Button(pane, text="新增", style="Link.TButton", command=self.new)
        if alias:
            self.new_btn.grid(row=0, column=1, sticky="e")
        label(1, "文件夹")
        self.folder = ttk.Entry(pane, textvariable=self.directory, width=45, font=("Segoe UI",10))
        self.folder.grid(row=2, column=0, sticky="ew")
        self.folder.bind("<Return>", lambda _: self.scan())
        self.browse_btn = Button(pane, text="  浏览", image=icon(pane,"folder",INK,16),
                                     compound="left", command=self.browse)
        self.browse_btn.grid(row=2, column=1, padx=(8,0))
        label(3, "校准文件")
        self.files = ttk.Combobox(pane, textvariable=self.filename, state="readonly",
                                  postcommand=self.scan, font=(FONT,10))
        self.files.grid(row=4, column=0, columnspan=2, sticky="ew")
        self.files.bind("<<ComboboxSelected>>", lambda _: self.check())
        label(5, "别名")
        self.name_entry = ttk.Entry(pane, textvariable=self.alias, font=(FONT,10))
        self.name_entry.grid(row=6, column=0, columnspan=2, sticky="ew")
        label(7, "填入别名可在本机保存快捷方式。留空只在本次使用，原文件不变。",9,MUTED)
        self.note = label(8, "",9,MUTED)
        self.note.configure(height=2)
        bar = tk.Frame(pane, bg=WHITE)
        bar.grid(row=9, column=0, columnspan=2, sticky="ew", pady=(8,0))
        self.remove_btn = Button(bar, text="移除别名", style="Link.TButton", command=self.remove)
        if alias:
            self.remove_btn.pack(side="left")
        self.apply_btn = Button(bar, style="Primary.TButton", command=self.apply)
        self.apply_btn.pack(side="right")
        Button(bar, text="取消", command=self.destroy).pack(side="right", padx=8)
        self.bind("<Escape>",lambda _: self.destroy())
        self.directory.trace_add("write", self.folder_changed)
        self.alias.trace_add("write", self.update_button)
        self.update_button()
        self.scan()
        self.update_idletasks()
        width = max(554, self.winfo_reqwidth())
        height = self.winfo_reqheight()
        x = max(0, min(parent.winfo_rootx()+(parent.winfo_width()-width)//2, self.winfo_screenwidth()-width-10))
        y = max(0, min(parent.winfo_rooty()+(parent.winfo_height()-height)//2, self.winfo_screenheight()-height-60))
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.deiconify()
        self.grab_set()
        self.folder.xview_moveto(1)

    def update_button(self, *_):
        self.apply_btn.configure(text="保存并选中" if self.alias.get().strip() else "仅本次选中")

    def folder_changed(self, *_):
        self.filename.set("")
        self.files.configure(values=())
        self.note.configure(text="按回车或展开校准文件列表，读取此目录中的 JSON。", fg=MUTED)

    def new(self):
        self.editing = ""
        self.alias.set("")
        self.new_btn.grid_remove()
        self.remove_btn.pack_forget()
        self.filename.set("")
        self.scan()

    def location(self):
        path = Path(self.directory.get().strip()).expanduser()
        if not path.is_absolute() or not path.is_dir():
            raise ValueError("请选择已有文件夹，或输入完整目录。")
        return path

    def browse(self):
        try:
            start = self.location()
        except (ValueError, OSError, RuntimeError):
            start = Path.home()
        selected = filedialog.askdirectory(parent=self, title=tr("选择校准文件所在目录"),
                                            initialdir=str(start), mustexist=True)
        if selected:
            self.directory.set(str(Path(selected)))
            self.folder.xview_moveto(1)
            self.scan()

    def scan(self):
        try:
            names = sorted((p.name for p in self.location().iterdir()
                            if p.suffix.lower() == ".json" and p.is_file()), key=str.casefold)
            self.files.configure(values=names)
            if not names:
                raise ValueError("此目录没有 JSON 文件。请选择其他目录。")
            if not self.filename.get() and len(names)==1:
                self.filename.set(names[0])
            if self.filename.get():
                self.check()
            else:
                self.note.configure(text=f"此目录有 {len(names)} 个 JSON 文件，请选择一个。", fg=MUTED)
        except (OSError, RuntimeError, ValueError) as exc:
            self.files.configure(values=())
            self.note.configure(text=str(exc), fg="#B62A3C")

    def check(self):
        try:
            name = self.filename.get()
            if not name or Path(name).name != name:
                raise ValueError("请选择校准文件。")
            path = self.location() / name
            check_joint_file(path, self.role)
            self.note.configure(text="六个舵机的文件格式有效，尚未核对实机。", fg="#21725D")
            return path
        except (OSError, RuntimeError, ValueError) as exc:
            self.note.configure(text=str(exc), fg="#B62A3C")

    def apply(self):
        path = self.check()
        if path is None:
            return
        name = self.alias.get().strip()
        if name:
            try:
                save_alias(self.role, self.editing, name, path)
            except (OSError, RuntimeError, ValueError) as exc:
                self.note.configure(text=str(exc), fg="#B62A3C")
                return
        self.on_select(path, name)
        self.destroy()

    def remove(self):
        if not self.editing:
            return
        try:
            save_alias(self.role, self.editing, "", None)
        except (OSError, RuntimeError, ValueError) as exc:
            self.note.configure(text=str(exc), fg="#B62A3C")
            return
        self.on_select(None, "")
        self.destroy()
