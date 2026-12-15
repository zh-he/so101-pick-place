"""Lossless, bounded-queue review of one take. Does not own the dataset or the robot."""
from concurrent.futures import ThreadPoolExecutor
import shutil
import tempfile
import time
import tkinter as tk
from tkinter import ttk

import numpy as np

from studio_theme import ACCENT, FONT, INK, MUTED, WHITE
from studio_i18n import Label, Button

# Keep the existing lightweight preview when the temporary volume cannot keep up.
STRIDE = 6
SHAPE = (2, 480, 640, 3)
PAIR_BYTES = int(np.prod(SHAPE))
RESERVE_BYTES = 2 * 1024**3


class FrameCache:
    """Write one pair per index off the sampling thread. Never block for a full queue."""
    def __init__(self):
        self.count = 0
        self.submitted = 0
        self.failed = False
        self.closed = False
        self.file = None
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="review-cache")

    def append(self, pair):
        if self.failed or self.closed:
            return
        # Never present skipped pairs as consecutive native frames.
        if self.submitted - self.count >= 12:
            self.failed = True
            return
        try:
            if len(pair) != 2 or any(image.shape != SHAPE[1:] or image.dtype != np.uint8 for image in pair):
                self.failed = True
                return
            data = tuple(image.copy(order="C") for image in pair)
            self.writer.submit(self._write, data)
            self.submitted += 1
        except (MemoryError, RuntimeError, AttributeError, TypeError, ValueError):
            self.failed = True

    def _write(self, pair):
        if self.failed or self.closed:
            return
        try:
            if self.count % 60 == 0 and shutil.disk_usage(tempfile.gettempdir()).free < RESERVE_BYTES:
                self.failed = True
                return
            if self.file is None:
                self.file = tempfile.TemporaryFile(mode="w+b")
            for frame in pair:
                if self.file.write(frame) != frame.nbytes:
                    self.failed = True
                    return
            self.count += 1
        except (OSError, ValueError, MemoryError):
            self.failed = True

    def ready(self, total):
        return (not self.closed and not self.failed and self.file is not None
                and self.count == total == self.submitted and total > 0)

    def read(self, index):
        if not self.ready(self.submitted) or not 0 <= index < self.count:
            return None
        try:
            self.file.seek(index * PAIR_BYTES)
            return np.frombuffer(self.file.read(PAIR_BYTES), dtype=np.uint8).reshape(SHAPE)
        except (OSError, ValueError, MemoryError):
            self.failed = True
            return None

    def _release(self):
        if self.file is not None:
            self.file.close()
            self.file = None

    def close(self):
        if self.closed:
            return
        self.closed = True
        # Queue cleanup behind in-flight writes without waiting on the sampling thread.
        try:
            self.writer.submit(self._release)
        except RuntimeError:
            # The interpreter may already be shutting down the worker.
            self._release()
        self.writer.shutdown(wait=False)


class ReviewPlayer(tk.Frame):
    """Replay controls only. No key event is sent to the hardware controller."""
    def __init__(self, parent, app):
        super().__init__(parent, bg=WHITE, padx=12, pady=6)
        self.app = app
        self.session = None
        self.attempt = None
        self.focus_view = None
        self.index = 0
        self.paused = False
        self.native = False
        self.last = None
        self.pair = None
        self.columnconfigure(3, weight=1)
        self.prev = Button(self, text="上一帧", style="Nav.TButton", command=lambda: self.step(-1))
        self.prev.grid(row=0, column=0)
        self.play = Button(self, text="暂停", style="Soft.TButton", command=self.toggle)
        self.play.grid(row=0, column=1, padx=5)
        self.next = Button(self, text="下一帧", style="Nav.TButton", command=lambda: self.step(1))
        self.next.grid(row=0, column=2)
        self.position = tk.DoubleVar(self, 0)
        self.scale = ttk.Scale(self, from_=0, to=1, variable=self.position, command=self.seek,
                               orient="horizontal", takefocus=False)
        self.scale.grid(row=0, column=3, padx=(14, 10), sticky="ew")
        self.clock = Label(self, text="", fg=INK, bg=WHITE, font=("Segoe UI", 10))
        self.clock.grid(row=0, column=4, padx=(0, 10))
        self.quality = Label(self, text="", fg=MUTED, bg=WHITE, font=(FONT, 9))
        self.quality.grid(row=0, column=5, padx=(0, 10))
        self.mode_buttons = []
        for i, (caption, view) in enumerate((("双路", None), ("顶部", 0), ("腕部", 1))):
            btn = Button(self, text=caption, style="Nav.TButton", command=lambda k=view: self.show(k))
            btn.grid(row=0, column=6+i, padx=2)
            self.mode_buttons.append(btn)
        # Ahead of Tk's default button/scale bindings so Space cannot grade a take.
        tag = "ReviewKeys" + str(id(self))
        for sequence, command in (("<space>", self.toggle), ("<Left>", lambda: self.step(-1)),
                                  ("<Right>", lambda: self.step(1))):
            app.root.bind_class(tag, sequence, lambda e, fn=command: self.shortcut(fn))
        def tag_children(widget):
            widget.bindtags((tag, *widget.bindtags()))
            for child in widget.winfo_children():
                tag_children(child)
        tag_children(app.root)

    def shortcut(self, action):
        if self.app.session.phase == "review" and self.app.session is self.session:
            action()
            return "break"

    def show(self, view):
        self.focus_view = view
        for i, pane in enumerate(self.app.views):
            if view is None:
                pane.grid(column=i, columnspan=1, padx=(0, 9) if not i else (9, 0))
            elif i == view:
                pane.grid(column=0, columnspan=2, padx=0)
            else:
                pane.grid_remove()
        for i, btn in enumerate(self.mode_buttons):
            btn.configure(style="Soft.TButton" if i == (0 if view is None else view+1) else "Nav.TButton")

    def hide(self):
        if self.session is not None:
            self.show(None)
            self.grid_remove()
            self.session = self.attempt = self.pair = self.last = None

    def toggle(self):
        if self.session is None:
            return
        self.paused = not self.paused
        self.play.configure(text="播放" if self.paused else "暂停")
        self.anchor = time.monotonic() - self.index / self.session.fps

    def step(self, direction):
        if self.session is not None:
            self.seek(self.index + direction * (1 if self.native else STRIDE))

    def seek(self, value):
        s = self.session
        if s is None or s.phase != "review":
            return
        if not self.paused:
            self.toggle()
        i = max(0, min(s.frame_count-1, round(float(value))))
        self.index = i if self.native else i // STRIDE * STRIDE
        self.position.set(self.index)
        self.app.update_views("review")

    def frames(self, s):
        if not s.samples or not s.frame_count:
            return None
        if self.session is not s or self.attempt != s.attempt:
            self.session, self.attempt = s, s.attempt
            self.index, self.paused, self.last = 0, False, None
            self.anchor = time.monotonic()
            self.play.configure(text="暂停")
            self.scale.configure(to=max(1, s.frame_count-1))
            self.grid()
            self.show(None)
        cache = s.cache
        self.native = cache is not None and cache.ready(s.frame_count)
        if not self.paused:
            self.index = int((time.monotonic() - self.anchor) * s.fps) % s.frame_count
        if not self.native:
            self.index = self.index // STRIDE * STRIDE
        key = (self.index, self.native)
        if key == self.last:
            return self.pair
        pair = cache.read(self.index) if self.native else None
        if pair is None:
            self.native = False
            self.index = self.index // STRIDE * STRIDE
            pair = s.samples[min(len(s.samples)-1, self.index // STRIDE)]
        self.last = self.index, self.native
        self.pair = tuple(pair)
        self.position.set(self.index)
        self.quality.configure(text="原画" if self.native else "抽帧预览",
                               fg=ACCENT if self.native else "#98550D")
        self.clock.configure(text=f"{self.index+1} / {s.frame_count}   ·   {self.index/s.fps:.2f} s")
        return self.pair
