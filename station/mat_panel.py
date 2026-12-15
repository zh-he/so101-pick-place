"""Display-only comparison between the top RGB frame and training mat positions."""
import tkinter as tk
from tkinter import ttk

import numpy as np

from mat_geometry import TARGETS, WIDTH, HEIGHT, center, measure, perimeter, raw_pixels
from so101_station_view import FONT, INK, MUTED, PAPER, WHITE

OBSERVED = "#69fff1"
REFERENCE = "#ffcf45"
DARK = "#132731"


def relative_text(offset):
    dx,dy,rotation = offset
    parts=[]
    for delta,positive,negative in ((dx,"右","左"),(dy,"下","上")):
        if abs(delta) >= 5:
            parts.append(f"{positive if delta>0 else negative} {abs(delta)/10:.1f} cm")
    if not parts:
        parts.append("中心接近重合")
    if abs(rotation) >= 1.5:
        parts.append(f"{'顺' if rotation>0 else '逆'}时针 {abs(rotation):.0f}°")
    return "实测 → 训练　" + "　".join(parts)


class MatPanel(tk.Frame):
    def __init__(self, parent, pane):
        super().__init__(parent,bg=PAPER)
        self.pane = pane
        self.enabled = tk.BooleanVar(self,True)
        self.source = tk.IntVar(self,0)
        self.group = tk.IntVar(self,0)
        self.quad = None
        self.points = None
        self.middle = None
        self.last_frame = None
        self.buttons = []
        self.legend = tk.Canvas(self,width=128,height=25,bg=DARK,bd=0,highlightthickness=0)
        self.legend.pack(side="left",padx=(0,8))
        for i,(name,color,dash) in enumerate((("实测",OBSERVED,(4,2)),("训练",REFERENCE,()))):
            x = 7 + 63*i
            self.legend.create_line(x,13,x+17,13,fill=color,width=2,dash=dash)
            self.legend.create_text(x+21,12,text=name,anchor="w",font=(FONT,9),fill=WHITE)
        ttk.Checkbutton(self,text="垫板对照",variable=self.enabled,
                        command=self.refresh,takefocus=False).pack(side="left",padx=(0,8))
        for i,(text,var) in enumerate((("仿真",self.source),("真机",self.source),
                                       ("主位置",self.group),("次位置",self.group))):
            button = tk.Radiobutton(self,variable=var,value=i%2,indicatoron=False,
                         text=text,command=self.refresh,takefocus=False,borderwidth=0,
                         highlightthickness=0,bg="#eaedef",fg=INK,font=(FONT,9),padx=9,pady=4,
                         relief="flat",offrelief="flat",activebackground="#dbe5ef",
                         selectcolor="#cfdef9",cursor="hand2")
            button.pack(side="left",padx=(0,8 if i==1 else 1))
            self.buttons.append(button)
        self.readout = tk.Label(self,bg=PAPER,font=(FONT,10),fg=INK,anchor="e",justify="right",wraplength=370)
        self.readout.pack(side="left",fill="x",expand=True,padx=(6,0))
        self.readout.bind("<Configure>",lambda e:self.readout.configure(wraplength=max(115,e.width-3)))
        pane.mat = self
        self.refresh()

    def refresh(self):
        self.index = 2*self.source.get()+self.group.get()
        self.target=TARGETS[self.index]
        for i,button in enumerate(self.buttons):
            if i>=2:
                button.configure(text=TARGETS[2*self.source.get()+i-2].name.split("· ")[1])
            button.configure(state="normal" if self.enabled.get() else "disabled")
        self.pane.draw()

    def status(self,text):
        if self.readout.cget("text")!=text:
            self.readout.configure(text=text)

    def draw(self,frame,size):
        c = self.pane.canvas
        c.delete("mat")
        if not self.enabled.get() or frame is None:
            self.last_frame = self.quad = self.points = self.middle = None
            self.status("" if not self.enabled.get() else "等待顶部画面")
            return
        if getattr(frame,"shape",None) != (HEIGHT,WIDTH,3):
            self.status("画面尺寸不匹配，已隐藏标线")
            return
        if frame is not self.last_frame:
            self.last_frame = frame
            self.quad = self.points = self.middle = None
            try:
                corners = measure(frame)
                if corners is not None:
                    self.points = perimeter(corners)
                    self.middle = raw_pixels([center(corners)])[0]
                    self.quad = corners
            except Exception:
                # A display measurement must never block robot controls.
                self.quad = None
        origin = np.array([(c.winfo_width()-size[0])/2,(c.winfo_height()-size[1])/2])
        scale = np.array([size[0]/WIDTH,size[1]/HEIGHT])

        def trace(poly,mid,color,dash):
            line = (origin+poly*scale).ravel().tolist()
            for stroke,width in ((DARK,3.5),(color,2)):
                c.create_line(*line,tags="mat",fill=stroke,width=width,dash=dash,joinstyle="round")
            x,y = origin+mid*scale
            c.create_oval(x-3,y-3,x+3,y+3,fill=color,outline=DARK,tags="mat")

        trace(self.target.points,self.target.middle,REFERENCE,())
        if self.quad is None:
            self.status("边缘不清，仅显示训练参考")
            return
        trace(self.points,self.middle,OBSERVED,(6,4))
        start,end = origin+self.middle*scale,origin+self.target.middle*scale
        if np.linalg.norm(end-start)>13:
            direction = (end-start)/np.linalg.norm(end-start)
            for color,stroke in ((DARK,3),(REFERENCE,1.7)):
                c.create_line(*(start+4*direction),*(end-3*direction),fill=color,
                              arrow="last",arrowshape=(6,8,3),width=stroke,tags="mat")
        self.status(relative_text(self.target.offset(self.quad)))
