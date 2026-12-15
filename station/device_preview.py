"""Preview draft USB assignments without saving them or starting any serial worker."""
import time
import tkinter as tk

from camera_pair import LivePreview
from so101_station_view import CameraPane
from studio_i18n import Label, Button, tr
from studio_theme import ACCENT, FONT, INK, MUTED, PAPER


class DevicePreview(tk.Toplevel):
    def __init__(self, parent, paths, on_close):
        super().__init__(parent, bg=PAPER, padx=16, pady=16)
        self.withdraw()
        self.transient(parent)
        self.title(tr("核对双相机"))
        self.on_close = on_close
        self.swapped = False
        self.closing = False
        self.accepted = False
        self.stream = LivePreview(bindings=paths)
        self.columnconfigure((0, 1), weight=1, uniform="camera")
        self.rowconfigure(1, weight=1)
        Label(self, text="左侧应看到桌面，右侧应看到夹爪。", fg=INK, bg=PAPER,
              font=(FONT, 13, "bold")).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))
        self.views = []
        for col, title in enumerate(("顶部相机", "腕部相机")):
            view = CameraPane(self, title, "—")
            view.grid(row=1, column=col, sticky="nsew", padx=(0, 6) if not col else (6, 0))
            view.display("waiting")
            self.views.append(view)
        self.note = Label(self, text="正在打开所选相机…", bg=PAPER, fg=MUTED, anchor="w",
                          font=(FONT, 10), justify="left", wraplength=720)
        self.note.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 8))
        footer = tk.Frame(self, bg=PAPER)
        footer.grid(row=3, column=0, columnspan=2, sticky="ew")
        self.swap_btn = Button(footer, text="互换顶部和腕部", command=self.swap, style="Soft.TButton",
                               state="disabled")
        self.swap_btn.pack(side="left")
        self.apply_btn = Button(footer, text="使用当前顺序", command=lambda: self.close(True),
                                state="disabled", style="Primary.TButton")
        self.apply_btn.pack(side="right")
        self.cancel_btn = Button(footer, text="取消", command=self.close)
        self.cancel_btn.pack(side="right", padx=8)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Escape>", lambda _: self.close())
        self.bind("<Destroy>", self._destroyed, add="+")
        self.minsize(610, 390)
        w, h = min(980, max(720, parent.winfo_width()-80)), min(580, max(440, parent.winfo_height()-85))
        x = max(0, parent.winfo_rootx() + (parent.winfo_width()-w)//2)
        y = max(0, parent.winfo_rooty() + (parent.winfo_height()-h)//2)
        self.geometry(f"{w}x{h}+{x}+{y}")
        self.deiconify()
        self.grab_set()
        self.job = None
        self.last = None
        self.stream.start()
        self.poll()

    def _destroyed(self, event):
        if event.widget is self:
            self.stream.stopping.set()
            if self.job is not None:
                self.after_cancel(self.job)

    def fresh(self):
        packet = self.stream.latest
        return bool(packet and self.stream.is_alive() and not self.stream.stopping.is_set()
                    and 0 <= time.monotonic() - packet[0] < .4)

    def swap(self):
        if self.fresh() and not self.closing:
            self.swapped = not self.swapped
            self.last = None
            self.render()

    def render(self):
        packet = self.stream.latest
        live = self.fresh() and packet is not None
        for btn in (self.swap_btn, self.apply_btn):
            btn.configure(state="normal" if live else "disabled")
        if not live:
            self.last = None
            for view in self.views:
                view.display("waiting")
            if not self.stream.is_alive():
                self.note.configure(text=str(self.stream.error or "预览已停止"), fg="#A12A36")
            else:
                self.note.configure(text="正在等待两路新画面…", fg=MUTED)
            return
        if packet is self.last:
            return
        self.last = packet
        order = ("wrist", "top") if self.swapped else ("top", "wrist")
        for view, source in zip(self.views, order):
            view.index = self.stream.indices[source]
            view.display("live", packet[1][source])
        self.note.configure(text="只预览相机。确认顺序后，请在设备页保存配置。", fg=ACCENT)

    def close(self, accept=False):
        if self.closing or (accept and not self.fresh()):
            return
        self.closing = True
        self.accepted = accept
        self.stream.stopping.set()
        self.note.configure(text="正在释放相机。", fg=MUTED)
        for btn in (self.apply_btn, self.swap_btn, self.cancel_btn):
            btn.configure(state="disabled")

    def poll(self):
        self.job = None
        if not self.closing:
            self.render()
        elif not self.stream.is_alive():
            self.grab_release()
            self.destroy()
            self.on_close(self.swapped if self.accepted and not self.stream.error else None)
            return
        self.job = self.after(45, self.poll)
