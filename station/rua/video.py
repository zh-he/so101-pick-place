"""Record only the two registered USB cameras. Side-by-side frames, top then wrist."""

import threading
import time
from contextlib import ExitStack
from fractions import Fraction

import av
import cv2
import numpy as np
from camera_pair import device_rows, resolve_rows

from .kinematics import require


def devices():
    rows = device_rows()
    indices = resolve_rows(rows)
    # DirectShow compares the original path spelling. Settings store lowercase keys.
    paths = [path for _, kind, path in rows if kind != "audio"]
    return {role: paths[index] for role, index in indices.items()}


class Film:
    def __init__(self, path):
        self.c = av.open(
            str(path), "w", format="mp4", options={"movflags": "+frag_keyframe+empty_moov+default_base_moof"}
        )
        s = self.c.add_stream("libx264", rate=20)
        s.width, s.height, s.pix_fmt = 1280, 480, "yuv420p"
        s.options = {"preset": "veryfast", "crf": "19", "tune": "zerolatency", "threads": "2"}
        s.gop_size = 40
        s.time_base = Fraction(1, 1000)
        self.stream = s
        self.n = 0
        self.last = -1

    def write(self, img, pts=None):
        f = av.VideoFrame.from_ndarray(img, format="bgr24")
        f.pts = max(self.last + 1, self.n * 50 if pts is None else int(pts))
        self.last = f.pts
        f.time_base = Fraction(1, 1000)
        for p in self.stream.encode(f):
            self.c.mux(p)
        self.n += 1

    def close(self):
        try:
            for p in self.stream.encode():
                self.c.mux(p)
        finally:
            self.c.close()


class Video:
    def __init__(self, out):
        self.out = out
        self.cams = {}
        self.pair = None
        self.error = None
        self.done = threading.Event()
        self.started = threading.Event()
        self.record_motion = threading.Event()
        self.t0 = None
        self.tasks = []
        self.stats = {}

    def grab(self, role, device):
        try:
            with av.open(
                "video=" + device,
                format="dshow",
                options=dict(video_size="640x480", framerate="30", vcodec="mjpeg", rtbufsize="10M"),
            ) as cam:
                for i, f in enumerate(cam.decode(video=0)):
                    if self.done.is_set():
                        break
                    bgr = f.to_ndarray(format="bgr24")
                    if i >= 16:
                        require(bgr.shape == (480, 640, 3), "camera size")
                        self.cams[role] = (time.monotonic(), bgr)
        except Exception as exc:
            self.error = exc

    def record(self):
        try:
            start = time.monotonic()
            with ExitStack() as stack:
                full = Film(self.out / "full.mp4")
                stack.callback(full.close)
                cuts = Film(self.out / "motion.mp4")
                stack.callback(cuts.close)
                prev = 0
                last_motion = -10
                while not self.done.is_set():
                    if self.error:
                        raise self.error
                    now = time.monotonic()
                    if now - prev < 0.048:
                        time.sleep(0.002)
                        continue
                    a, b = self.cams.get("top"), self.cams.get("wrist")
                    if a is None or b is None:
                        require(now - start < 24, "camera startup timeout")
                        time.sleep(0.02)
                        continue
                    if (
                        now - min(a[0], b[0]) > 0.12
                        or abs(a[0] - b[0]) > 0.085
                        or np.mean(cv2.absdiff(a[1][::6, ::6], b[1][::6, ::6])) < 9
                    ):
                        require(now - (prev or start) < 1.5, "lost or duplicated video")
                        time.sleep(0.008)
                        continue
                    if self.t0 is None:
                        self.t0 = now
                        last_motion = now
                    img = np.hstack((a[1], b[1]))
                    full.write(img, (now - self.t0) * 1000)
                    if self.record_motion.is_set():
                        last_motion = now
                    if now - last_motion < 1.0:
                        cuts.write(img)
                    self.pair = (min(a[0], b[0]), a[1], b[1])
                    prev = now
                    self.started.set()
                    self.stats = {"full": full.n, "motion": cuts.n}
        except Exception as exc:
            self.error = exc
            self.started.set()

    def start(self):
        self.tasks = [
            threading.Thread(target=self.grab, args=(role, path), daemon=True)
            for role, path in devices().items()
        ]
        self.tasks.append(threading.Thread(target=self.record, daemon=True))
        for t in self.tasks:
            t.start()
        require(self.started.wait(28), "video not ready")
        self.latest()

    def latest(self):
        if self.error:
            raise self.error
        pair = self.pair
        require(pair and time.monotonic() - pair[0] < 0.36, "no recent stereo pair")
        return pair

    def close(self):
        self.done.set()
        for t in self.tasks[::-1]:
            t.join(timeout=5)
