"""Resolve the calibrated SO-101 DirectShow pair, without scanning camera frames."""
from contextlib import ExitStack
import re
import threading
import time

from settings import value

KEYS = value("cameras", {})
LABELS = {"top": "顶部", "wrist": "腕部"}


def resolve_rows(rows, bindings=None):
    paths = KEYS if bindings is None else bindings
    if set(paths) != {"top", "wrist"} or not all(paths.values()):
        raise RuntimeError("请先在设备校准页绑定两台 USB 相机。")
    videos = [(n, path.lower()) for n, kind, path in rows if kind != "audio"]
    result = {}
    for role, key in paths.items():
        matches = [i for i, (name, path) in enumerate(videos)
                   if path == key.lower()]
        if len(matches) != 1:
            raise RuntimeError(f"{LABELS[role]}相机与标定设备不匹配，请检查原 USB 接口。已停止连接。")
        result[role] = matches[0]
    if result["top"] == result["wrist"]:
        raise RuntimeError("两路相机不能使用同一设备。")
    return result


def device_rows():
    import av
    previous = av.logging.get_level()
    try:
        av.logging.set_level(av.logging.INFO)
        with av.logging.Capture() as entries:
            try:
                av.open("dummy", format="dshow", options={"list_devices":"true"})
            except av.error.FFmpegError:
                pass  # listing terminates without opening a stream
        listing = "".join(msg for _, _, msg in entries)
    finally:
        av.logging.set_level(previous)
    rows = re.findall(r'^"([^"]+)" \(([^)]*)\)\s+Alternative name "([^"]+)"', listing, re.M)
    if not rows or len(rows) != listing.count('Alternative name "'):
        raise RuntimeError("无法完整识别 DirectShow 设备，已停止连接。")
    return rows


def camera_indices():
    return resolve_rows(device_rows())


def verify_indices(indices):
    if indices != camera_indices():
        raise RuntimeError("相机编号在连接期间发生变化，请重新连接。")


def verify_config(cameras):
    if set(cameras) != set(KEYS) or any(int(cam.backend) != 700 for cam in cameras.values()):
        raise RuntimeError("需要使用标定时的两路 DirectShow 相机。")
    indices = {role: cam.index_or_path for role, cam in cameras.items()}
    verify_indices(indices)
    return indices


class LivePreview(threading.Thread):
    """Local USB only. Keep a single fresh pair, never a queue of delayed frames."""
    def __init__(self, bindings=None):
        super().__init__(name="SO101-USB-preview",daemon=True)
        self.bindings = dict(bindings) if bindings is not None else None
        self.stopping = threading.Event()
        self.latest = None
        self.indices = {}
        self.error = None

    def selected_indices(self):
        return camera_indices() if self.bindings is None else resolve_rows(device_rows(), self.bindings)

    def check_selection(self):
        if self.indices != self.selected_indices():
            raise RuntimeError("相机编号在连接期间发生变化，请重新连接。")

    def run(self):
        try:
            from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
            self.indices = self.selected_indices()
            cams = {}
            with ExitStack() as stack:
                for role, index in self.indices.items():
                    if self.stopping.is_set():
                        return
                    self.check_selection()
                    cam = OpenCVCamera(OpenCVCameraConfig(index_or_path=index, backend=700,
                                       fourcc="MJPG", width=640, height=480, fps=30))
                    cam.connect()
                    stack.callback(cam.disconnect)
                    cams[role] = cam
                self.check_selection()
                while not self.stopping.is_set():
                    frames = {role: cam.async_read(timeout_ms=650).copy() for role, cam in cams.items()}
                    if any(frame.shape != (480,640,3) for frame in frames.values()):
                        raise RuntimeError("相机没有返回 640 × 480 RGB 图像。")
                    self.latest = (time.monotonic(), frames)
        except Exception as error:
            self.error = error
        finally:
            self.latest = None

    def release_for_session(self):
        """Called off the UI thread, before another reader can open these cameras."""
        self.stopping.set()
        self.join(timeout=6)
        if self.is_alive():
            raise RuntimeError("预览相机尚未释放，已取消连接。")
        if self.error is not None:
            raise RuntimeError(f"相机预览异常，已取消连接。{self.error}") from self.error
