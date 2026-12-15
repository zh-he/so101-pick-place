"""Native presentation components for the two-camera station."""
import tkinter as tk
from studio_i18n import Label, tr

from PIL import Image, ImageTk

from studio_theme import FONT, PAPER, WHITE, INK, MUTED, VIEW_BG, icon, panel


class CameraPane(tk.Frame):
    def __init__(self, parent, title, index):
        super().__init__(parent, bg=PAPER)
        outer,inner = panel(self,x=12,y=12)
        outer.pack(fill="both",expand=True)
        caption = self.caption = tk.Frame(inner,bg=WHITE)
        caption.pack(side="top",fill="x",pady=(0,10))
        Label(caption,text="  "+title,image=icon(self,"video",size=20),compound="left",
                 font=(FONT,11,"bold"),fg=INK,bg=WHITE).pack(side="left",padx=4)
        self.source = Label(caption, text=f"USB {index}", font=(FONT,9), fg=MUTED,bg=WHITE)
        self.source.pack(side="right",padx=4)
        self.index = index
        self._seen_index = index
        self.canvas = tk.Canvas(inner, width=160, height=100, bg=VIEW_BG,
                                bd=0, highlightthickness=0, takefocus=0)
        self.canvas.pack(fill="both", expand=True)
        self.frame = None
        self.photo = None
        self.mode = "offline"
        self.image_item = self.canvas.create_image(0,0,anchor="center")
        self.canvas.bind("<Configure>", lambda _: self.draw())

    def display(self, mode, frame=None):
        changed = self.mode != mode or self._seen_index != self.index
        self._seen_index = self.index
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
            c.configure(bg=VIEW_BG)
            c.coords(self.image_item, x, y)
            c.itemconfigure(self.image_item,image=self.photo,state="normal")
            return
        self.photo = None
        c.configure(bg=VIEW_BG)
        c.itemconfigure(self.image_item,state="hidden",image="")
        if h >= 94:
            c.create_image(x,y-15,image=icon(self,"camera_idle","#95A4C0",36),tags="empty")
            y += 23
        c.create_text(x,y,text=tr("相机未连接" if self.mode=="offline" else "正在等待画面"),
                      font=(FONT,10),fill=MUTED,tags="empty")
