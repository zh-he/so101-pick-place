"""Live manual-focus aid for this station's USB camera."""
import argparse
from collections import deque
from pathlib import Path
from statistics import median
import time
import tkinter as tk
from tkinter import ttk

import cv2


TITLE = "SO-101 | USB HD Camera | 手动对焦"
SIDE = 128


def focus_patch(frame, center):
    h, w = frame.shape[:2]
    x = max(0, min(int(center[0]) - SIDE // 2, w - SIDE))
    y = max(0, min(int(center[1]) - SIDE // 2, h - SIDE))
    crop = frame[y:y+SIDE, x:x+SIDE]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    score = cv2.Laplacian(gray, cv2.CV_32F).var()
    return crop, (x,y), float(score)


def photo(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h,w = rgb.shape[:2]
    return tk.PhotoImage(data=f"P6\n{w} {h}\n255\n".encode() + rgb.tobytes(), format="PPM")


def preview(ready_file=None):
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    try:
        if not cap.isOpened():
            raise RuntimeError("无法打开 USB HD Camera 1，请先关闭占用它的采集或预览窗口。")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        root = tk.Tk()
        root.title(TITLE)
        root.resizable(False, False)
        view = tk.Label(root, borderwidth=0, highlightthickness=0)
        view.grid(row=0, column=0, rowspan=3)
        zoom = tk.Label(root, borderwidth=0)
        zoom.grid(row=0, column=1, padx=8)
        message = tk.StringVar(value="等候画面")
        ttk.Label(root, textvariable=message, justify="center").grid(row=1, column=1)
        center = [320, 240]
        scores = deque(maxlen=7)
        reference = None

        def select(event):
            nonlocal reference
            center[:] = (event.x, event.y)
            reference = None
            scores.clear()

        def remember(*_):
            nonlocal reference
            if len(scores) == scores.maxlen:
                reference = median(scores)

        ttk.Button(root, text="记下当前清晰度（空格）", command=remember).grid(row=2, column=1)
        ttk.Label(root, text="点击左图选择方块边缘或文字。保持距离和光照，慢转对焦环。Esc 关闭预览。").grid(row=3,column=0,columnspan=2,pady=6)
        view.bind("<Button-1>", select)
        root.bind("<space>", remember)
        root.bind("<Escape>", lambda _: root.destroy())
        deadline = time.monotonic() + 6
        active = False
        failed = False

        def update():
            nonlocal active, deadline, failed
            ok, frame = cap.read()
            if not ok or frame is None:
                if time.monotonic() >= deadline:
                    failed = True
                    root.destroy()
                    return
                root.after(50, update)
                return
            deadline = time.monotonic() + 6
            crop, (x,y), value = focus_patch(frame, center)
            scores.append(value)
            detail = cv2.resize(crop, (256,256), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(frame, (x,y), (x+SIDE-1,y+SIDE-1), (0,220,255), 2)
            for label, img in ((view,frame),(zoom,detail)):
                label.image = photo(img)
                label.configure(image=label.image)
            message.set(f"选区放大 2 倍\n当前清晰度  {median(scores):.1f}\n" +
                        ("空格记下调焦前数值" if reference is None else f"调焦前  {reference:.1f}"))
            if not active:
                root.update_idletasks()
                root.lift()
                if ready_file:
                    ready_file.write_text(f"{frame.shape[1]}x{frame.shape[0]} {cap.getBackendName()}", encoding="utf-8")
                active = True
            root.after(15, update)

        root.after(0, update)
        root.mainloop()
        if failed:
            raise RuntimeError("USB 相机未返回画面。")
    finally:
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ready-file", type=Path, help=argparse.SUPPRESS)
    preview(parser.parse_args().ready_file)
