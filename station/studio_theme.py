"""Light native theme. Tk owns focus, hit testing and keyboard navigation."""
import tkinter as tk
from studio_i18n import Label
from tkinter import ttk
from PIL import Image, ImageDraw, ImageTk

PAPER = "#F4F6FB"
WHITE = "#FFFFFF"
INK = "#19223B"
MUTED = "#616F88"
LINE = "#DFE4F0"
ACCENT = "#4858D6"
TINT = "#EBEFFF"
VIEW_BG = "#F0F3FA"
FONT = "Microsoft YaHei UI"


def icon(parent, name, color=ACCENT, size=18):
    root = parent._root()
    cache = root._studio_icons
    key = (name, color, size)
    if key in cache:
        return cache[key]
    im = Image.new("RGBA", (120,120))
    d = ImageDraw.Draw(im)
    def pts(*points):
        return tuple(round(v*5) for v in points)
    def line(*points, width=1.8):
        d.line(pts(*points), fill=color, width=round(width*5), joint="curve")
    def rect(x,y,u,v,r=2):
        d.rounded_rectangle(pts(x,y,u,v), r*5, outline=color, width=9)
    def ring(x,y,r,fill=None):
        d.ellipse(pts(x-r,y-r,x+r,y+r), fill=fill, outline=color, width=9)
    if name in ("brand","arm","rua"):
        if name=="brand":
            d.rounded_rectangle(pts(0,0,23.8,23.8), 32, fill=ACCENT)
        line(4,18.5,14,18.5)
        line(8,18,6,11,13,5.5,18,10)
        for x,y in ((6,11),(13,5.5)):
            ring(x,y,2.2, ACCENT if name=="brand" else WHITE)
        line(15.5,13.5,15.5,11,18,8.5,20.5,8.5,width=1.5)
    elif name in ("devices","settings"):
        for x,y in ((8,5),(16,12),(10,19)):
            line(2,y,x-2,y)
            line(x+2,y,22,y)
            ring(x,y,2.6)
    elif name in ("collect","video"):
        rect(2,5,16.5,19,3)
        line(16,10,21.5,6.5,21.5,17.5,16,14)
    elif name=="camera":
        rect(3,3,21,21,3)
        line(9,3,9,21,width=1.4)
        line(15,3,15,21,width=1.4)
        line(3,9,21,9,width=1.4)
        line(3,15,21,15,width=1.4)
    elif name=="test":
        ring(12,12,9.8)
        line(10,7.7,16.4,12,10,16.3,10,7.5,width=1.6)
    elif name=="folder":
        line(2,8,2,5,3,4,9,4,11,6.5,20,6.5,21,7.5,21,18.5,20,19.5,3,19.5,2,18.5,2,8)
        line(2,10,21,10)
    elif name=="log":
        rect(2,4,22,20,3)
        line(6,9,9,12,6,15)
        line(12,15,17,15)
    elif name=="reload":
        d.arc(pts(3.5,3.5,20.5,20.5), -65,246,fill=color,width=9)
        line(14.5,3,19.5,4.5,18,9.5)
    elif name=="camera_idle":
        rect(2,6,22,20,3)
        ring(12,13,4)
        line(7,6,9,3,15,3,17,6)
    elif name=="plug":
        line(5,9,19,9)
        line(7,9,7,14,10,17,14,17,17,14,17,9)
        line(12,17,12,22)
        for x in (9,15):
            line(x,3,x,9)
    elif name=="dot":
        ring(12,12,6,color)
    elif name=="chevron":
        line(6,9,12,15,18,9,width=2.1)
    else:
        raise ValueError(name)
    cache[key] = ImageTk.PhotoImage(im.resize((size,size),Image.Resampling.LANCZOS), master=root)
    return cache[key]


def set_theme(root):
    root = root._root()
    if hasattr(root, "_studio_icons"):
        return
    root._studio_icons = {}
    root._studio_tiles = []
    style = ttk.Style(root)
    style.theme_use("clam")
    root.option_add("*TCombobox*Listbox.font", (FONT,10))
    root.option_add("*TCombobox*Listbox.selectBackground", TINT)
    root.option_add("*TCombobox*Listbox.selectForeground", ACCENT)
    root.option_add("*TCombobox*Listbox.background", WHITE)
    root.option_add("*TCombobox*Listbox.foreground", INK)
    style.configure(".", font=(FONT,10), foreground=INK, background=WHITE)
    style.configure("TLabel", background=WHITE)
    style.configure("TCheckbutton", background=WHITE, padding=(0,3), focuscolor=ACCENT)
    style.map("TCheckbutton",background=[("active",WHITE)])
    for name in ("TEntry","TCombobox","TSpinbox"):
        style.configure(name, padding=(9,7), bordercolor="#D3DBEA", lightcolor=WHITE,
                        darkcolor=WHITE, arrowcolor=MUTED, arrowsize=14, fieldbackground=WHITE,
                        insertcolor=INK, selectbackground=ACCENT, selectforeground=WHITE)
        style.map(name, bordercolor=[("focus",ACCENT),("active","#ACB7D0")],
                  fieldbackground=[("disabled",PAPER),("!disabled",WHITE)],
                  selectbackground=[("readonly", WHITE),("focus",ACCENT)],
                  selectforeground=[("readonly",INK),("focus",WHITE)],
                  background=[("active",TINT),("!disabled",WHITE)],
                  lightcolor=[("!disabled",WHITE)], darkcolor=[("!disabled",WHITE)])
    def tile(fill, border, radius, w=128, h=48):
        # Tk tiles the centre at its native size on Windows. Keep it large enough
        # that redrawing a camera panel needs only a handful of bitmap copies.
        im = Image.new("RGBA",(w*4,h*4))
        ImageDraw.Draw(im).rounded_rectangle((0,0,w*4-1,h*4-1), radius*4, fill=fill,
                                               outline=border, width=4)
        photo = ImageTk.PhotoImage(im.resize((w,h),Image.Resampling.LANCZOS), master=root)
        root._studio_tiles.append(photo)
        return photo
    def switch(on, disabled=False):
        im = Image.new("RGBA",(156,88))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((0,8,123,79),36,fill="#DFE4F0" if disabled else ACCENT if on else "#A0ACC2")
        x = 60 if on else 8
        d.ellipse((x,16,x+55,71),fill=WHITE)
        photo = ImageTk.PhotoImage(im.resize((39,22),Image.Resampling.LANCZOS), master=root)
        root._studio_tiles.append(photo)
        return photo
    style.element_create("Studio.indicator","image",switch(False),("disabled","selected",switch(True,True)),
                         ("disabled",switch(False,True)),("selected",switch(True)))
    layout = style.layout("TCheckbutton")
    layout[0][1]["children"][0] = ("Studio.indicator", {"side":"left","sticky":""})
    style.layout("TCheckbutton",layout)
    style.element_create("Studio.downarrow","image",icon(root,"chevron",MUTED,18),sticky="")
    style.element_create("Studio.field","image",tile(WHITE,"#D3DBEA",7),
                         ("disabled",tile(PAPER,LINE,7)), ("focus",tile(WHITE,ACCENT,7)),
                         ("active",tile(WHITE,"#AAB6D8",7)),border=9,padding=0,width=18,height=18,sticky="nsew")
    for name in ("Combobox","Entry"):
        children = [(name+".textarea",{"sticky":"nsew"})]
        if name == "Combobox":
            children.insert(0,("Studio.downarrow",{"side":"right","sticky":""}))
        style.layout("T"+name,[("Studio.field",{"sticky":"nsew","children":[
            (name+".padding",{"sticky":"nsew","children":children})]})])
        style.configure("T"+name,padding=(11,8))
    for name,bg,edge,over,down,fg,pad,weight in (
        ("TButton", WHITE, "#D6DDEC", PAPER, "#E7EAF5", INK, (15,8), "normal"),
        ("Primary.TButton", ACCENT, ACCENT, "#3E4CC1", "#303DAB", WHITE, (20,9), "bold"),
        ("Soft.TButton", TINT, TINT, "#DEE5FF", "#D2DAFF", ACCENT, (15,9), "bold"),
        ("Nav.TButton", WHITE, LINE, PAPER, TINT, INK, (12,7), "normal"),
        ("Quiet.TButton", WHITE, WHITE, PAPER, TINT, MUTED, (12,8), "normal"),
        ("Tab.TButton", WHITE, WHITE, PAPER, TINT, MUTED, (12,9), "normal"),
        ("Active.TButton", TINT, TINT, "#E4E9FF", "#DBE2FF", ACCENT, (12,9), "bold"),
        ("Stage.TButton", PAPER, PAPER, TINT, TINT, INK, (12,6), "normal"),
        ("Selected.TButton", TINT, "#D1D9FF", TINT, TINT, ACCENT, (12,6), "bold"),
        ("Link.TButton", WHITE, WHITE, TINT, TINT, ACCENT, (9,6), "normal"),
        ("Danger.TButton", "#FFF0F0", "#FFCACA", "#FFE1E1", "#FFD4D4", "#B62A3C", (14,9), "bold"),
    ):
        namepart = name+".skin"
        style.element_create(namepart, "image", tile(bg,edge,8),
                             ("disabled",tile(PAPER,LINE,8)),
                             ("pressed",tile(down,down,8)), ("active",tile(over,over,8)),
                             ("focus",tile(bg,"#93A3FF",8)), border=10, padding=0, width=20,height=20,sticky="nsew")
        style.layout(name,[(namepart,{"sticky":"nsew","children":[
            ("Button.padding",{"sticky":"nsew","children":[("Button.label",{"sticky":"nsew"})]})]})])
        style.configure(name, font=(FONT,10,weight), padding=pad, width=0, anchor="center",
                        background=WHITE, foreground=fg, borderwidth=0)
        style.map(name, foreground=[("disabled","#8D98AD"),("!disabled",fg)],
                  background=[("!disabled",WHITE)])
    style.configure("Stage.TButton",anchor="w")
    style.configure("Selected.TButton",anchor="w")
    for name,fill,edge,radius in (("Card.TFrame",WHITE,LINE,15),("Inset.TFrame",PAPER,PAPER,10),
                                  ("Info.TFrame","#F0F3FF","#F0F3FF",10)):
        style.element_create(name+".skin", "image", tile(fill,edge,radius,288,256),
                             border=radius+1, padding=0, width=32,height=32,sticky="nsew")
        style.layout(name,[(name+".skin",{"sticky":"nsew"})])
        style.configure(name,background=PAPER if name=="Card.TFrame" else WHITE)


def panel(parent, *, style="Card.TFrame", x=22, y=18):
    outer = ttk.Frame(parent, style=style)
    frame = tk.Frame(outer, bg={"Card.TFrame":WHITE,"Inset.TFrame":PAPER,"Info.TFrame":"#F0F3FF"}[style])
    frame.pack(fill="both",expand=True,padx=x,pady=y)
    return outer,frame


def heading(parent, name, text):
    row = tk.Frame(parent,bg=WHITE)
    row.pack(fill="x")
    Label(row,image=icon(parent,name,size=21),bg=WHITE,bd=0).pack(side="left",padx=(0,9))
    Label(row,text=text,font=(FONT,13,"bold"),fg=INK,bg=WHITE).pack(side="left")
    return row
