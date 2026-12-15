"""One supervised run. The agent may only send base-frame tool poses, not motor targets."""

import json
import queue
import secrets
import threading
import time
import traceback

import cv2
import numpy as np
from joint_files import check_joint_file, device_file

from .kinematics import HZ, NAMES, Interlock, eef, require
from .preview import preview
from .video import Video


def serial_for(port):
    from serial.tools.list_ports import comports

    matches = [
        p.serial_number
        for p in comports()
        if p.device.upper() == port.upper() and p.vid == 0x1A86 and p.pid == 0x55D3 and p.serial_number
    ]
    require(len(matches) == 1, "未找到指定串口的 SO-101 控制器")
    return matches[0]


def connect_bus(port, name, serial):
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    require(serial and serial_for(port) == serial, "从臂 USB 序列号不一致")
    check_joint_file(device_file("follower", name), "follower")
    return SO101Follower(
        SO101FollowerConfig(
            port=port, id=name, cameras={}, use_degrees=True, disable_torque_on_disconnect=False
        )
    ).bus


def read(b, name, normalize=False):
    a = b.sync_read(name, normalize=normalize)
    return np.array([a[k] for k in NAMES])


def position(b):
    return read(b, "Present_Position", True).astype(float)


def check_health(b, on):
    require(np.all(read(b, "Torque_Enable") == int(on)), "unexpected torque")
    s = read(b, "Status")
    require(np.all(s == 0), "motor status " + str(s))
    require(np.max(read(b, "Present_Temperature")) < 50, "temperature")
    v = read(b, "Present_Voltage")
    require(np.all((v >= 105) & (v <= 130)), "supply")


def limits(b):
    ms = [b.calibration[n] for n in NAMES[:5]]
    hi = np.array([(m.range_max - m.range_min) * 180 / 4095 for m in ms])
    return np.stack([np.r_[-hi, 0], np.r_[hi, 55]])


class Session:
    def __init__(self, dest, instruction, device):
        self.device = device
        self.snapshot = None
        self.out = dest
        self.instruction = instruction
        self.video = Video(dest)
        self.armed = False
        self.bus = None
        self.pause = threading.Event()
        self.input = queue.Queue()
        self.ui = queue.Queue()
        self.contact = False
        self.seq = 0

    def notify(self, s):
        self.ui.put(s)

    def gate(self):
        require(not self.pause.is_set(), "现场停止")
        self.video.latest()

    def log(self, kind, **kw):
        row = dict(kind=kind, t=round(time.monotonic() - self.video.t0, 4), **kw)
        with (self.out / "actions.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)

    def sense(self):
        self.gate()
        b = self.bus
        q = position(b)
        load = read(b, "Present_Load")
        ts, top, wrist = self.video.latest()
        prefix = f"obs{self.seq:02}"
        for role, frame in [("top", top), ("wrist", wrist)]:
            (self.out / f"{prefix}_{role}.png").write_bytes(cv2.imencode(".png", frame)[1].tobytes())
        data = dict(
            instruction=self.instruction,
            observation=prefix,
            obs=self.seq,
            token=secrets.token_hex(16),
            joint_limits=self.bounds.tolist(),
            origin_eef=eef(self.origin).tolist(),
            last_joints=self.last.tolist(),
            images=[prefix + "_top.png", prefix + "_wrist.png"],
            calibration="calibration.json",
            image_seconds=round(ts - self.video.t0, 3),
            state={
                "joint_deg_and_grip_pct": q.tolist(),
                "eef_mm_deg_pct": eef(q).round(4).tolist(),
                "last_goal_eef": eef(self.last).round(4).tolist(),
                "load_raw": load.tolist(),
                "torque": read(b, "Torque_Enable").tolist(),
                "contact_limited": self.contact,
            },
        )
        (self.out / (prefix + ".json")).write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8"
        )
        self.log("observe", **data)
        self.seen = time.monotonic()
        self.scene = top
        self.snapshot = data
        # Publish only after the pair and matching state have been completely saved.
        request = self.out / "request.json"
        temp = request.with_suffix(".tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
        temp.replace(request)

    def enable(self):
        b = self.bus
        self.gate()
        check_health(b, False)
        require(b.is_calibrated and np.all(read(b, "Operating_Mode") == 0), "arm config")
        require(
            read(b, "Max_Torque_Limit")[-1] <= 500 and read(b, "Protection_Current")[-1] <= 250,
            "gripper limit",
        )
        require(np.max(abs(position(b) - self.origin)) < 0.5, "start moved")
        raw = read(b, "Present_Position")
        for key, v in zip(NAMES, raw):
            require(b.calibration[key].range_min <= v <= b.calibration[key].range_max, "joint outside limits")
        b.sync_write("Goal_Position", dict(zip(NAMES, map(int, raw))), normalize=False)
        require(
            np.array_equal(read(b, "Goal_Position"), raw)
            and max(abs(read(b, "Present_Position") - raw)) <= 3,
            "initial hold",
        )
        self.gate()
        self.armed = True  # A failed enable can still leave some motors holding.
        b.enable_torque()
        check_health(b, True)
        time.sleep(0.2)
        require(max(abs(position(b) - self.origin)) < 1.8, "unexpected initial motion")
        self.log("enabled")

    def command(self, q):
        self.gate()
        self.bus.sync_write("Goal_Position", dict(zip(NAMES, map(float, q))))
        self.last = q.copy()

    def act(self, path, opening):
        b = self.bus
        self.video.record_motion.set()
        self.notify("正在执行末端指令　·　录像中")
        holding = self.contact and abs(opening - self.last[-1]) < 0.12
        closing = opening < self.last[-1] - 0.5
        if opening > self.last[-1] + 0.5:
            self.contact = False
        last = time.monotonic()
        for i, q in enumerate(path):
            t = time.monotonic()
            require(t - last < 0.24, "control loop pause")
            last = t
            self.gate()
            if i % 12 == 0:
                check_health(b, True)
            actual = position(b)
            for _ in range(8):
                if not (4.45 < abs(actual[1] - q[1]) < 5):
                    break
                self.gate()
                time.sleep(0.011)
                actual = position(b)
            require(
                np.all(abs(actual[:5] - q[:5]) < [4.5, 5, 5, 4.5, 4.5]),
                "joint tracking " + str((actual - q).round(2)),
            )
            if holding:
                require(actual[5] > q[5] + 0.43 and actual[5] < q[5] + 4.0, "contact lost")
            force = read(b, "Present_Load")[-1] if closing or holding else 0
            if closing and actual[-1] - q[-1] > 1.15 and force >= 80:
                # Stop closing on contact. Do not continue to a fixed object-specific opening.
                v = q.copy()
                v[-1] = max(self.last[-1], actual[-1] - 1.65)
                self.command(v)
                self.contact = True
                self.log("limited_contact", load=int(force), actual=actual.tolist(), command=v.tolist())
                break
            require(abs(actual[5] - q[5]) < 4.2, "unexpected finger obstruction")
            self.command(q)
            print(
                json.dumps([round(t - self.video.t0, 4), *q.round(4).tolist(), *actual.round(4).tolist()]),
                file=self.trace,
            )
            time.sleep(max(0, 1 / HZ - (time.monotonic() - t)))
        time.sleep(0.28)
        self.trace.flush()
        check_health(b, True)
        q = position(b)
        require(max(abs(self.last[:5] - q[:5])) < 4.2, "terminal error " + str((q - self.last).round(2)))
        if closing and q[-1] > self.last[-1] + 0.8 and read(b, "Present_Load")[-1] >= 50:
            self.contact = True
        self.video.record_motion.clear()
        self.log("end", actual_eef=eef(q).round(4).tolist(), actual=q.tolist(), contact=self.contact)

    def loop(self):
        self.notify("相机与关节只读检查")
        self.bus = connect_bus(*self.device)
        b = self.bus
        b.connect()
        check_health(b, False)
        require(b.is_calibrated, "从臂校准与设备 ID 不一致")
        self.origin = self.last = position(b)
        self.bounds = limits(b)
        require(
            np.all((self.origin >= self.bounds[0]) & (self.origin <= self.bounds[1])), "起始关节超出允许范围"
        )
        self.video.start()
        time.sleep(0.35)
        self.log(
            "start",
            instruction=self.instruction,
            initial_eef=eef(self.origin).tolist(),
            joint_limits=self.bounds.tolist(),
        )
        self.sense()
        while True:
            self.notify(("保持姿态" if self.armed else "未使能") + "　·　等待 EEF　·　录像中")
            self.ui.put(("ready", self.snapshot))
            while True:
                self.gate()
                try:
                    s = self.input.get(timeout=0.35)
                    break
                except queue.Empty:
                    check_health(b, self.armed)
                    require(time.monotonic() - self.seen < 240, "observation timeout")
                    if self.armed:
                        require(max(abs(position(b)[:5] - self.last[:5])) < 5, "pose drift")
            self.gate()
            if s == "observe":
                self.seq += 1
                self.sense()
                continue
            if s == "end" and not self.armed:
                break
            if s == "rest":
                if (
                    not self.armed
                    or self.contact
                    or not np.all(abs(position(b) - self.origin) < [2, 2, 2, 2, 2, 3])
                ):
                    self.notify("请先释放物体并分段返回起点，再结束录像。")
                    self.seq += 1
                    self.sense()
                    continue
                b.disable_torque()
                self.armed = False
                time.sleep(0.45)
                check_health(b, False)
                self.seq += 1
                self.sense()
                self.log("rest")
                time.sleep(0.55)
                break
            try:
                targets, speed, path = preview(self.snapshot, s)
                require(time.monotonic() - self.seen < 75, "观测已过期")
                check_health(b, self.armed)
                require(b.is_calibrated, "从臂校准发生变化")
                require(np.max(abs(position(b)[:5] - self.last[:5])) < 4.2, "姿态已变化")
                self.gate()
                now = self.video.latest()[1]
                delta = cv2.absdiff(cv2.blur(self.scene, (9, 9)), cv2.blur(now, (9, 9)))
                require(np.mean(delta.max(axis=2) > 45) < 0.013, "scene changed")
            except (Interlock, ValueError, KeyError, TypeError) as exc:
                self.notify("拒绝动作 · " + str(exc))
                self.seq += 1
                self.sense()
                continue
            self.log("action", obs=self.seq, eef=targets.tolist(), rate=speed)
            if not self.armed:
                self.enable()
            self.act(path, float(targets[-1, 5]))
            self.seq += 1
            self.sense()

    def worker(self):
        try:
            with (self.out / "feedback.jsonl").open("x", encoding="utf8") as self.trace:
                self.loop()
            self.notify("已结束　·　扭矩关闭")
        except BaseException as e:
            self.notify("停止发送　·　" + str(e))
            (self.out / "error.log").write_text(traceback.format_exc(), encoding="utf8")
            if self.video.t0 is not None:
                self.log("stopped", reason=str(e), may_hold=self.armed)
        finally:
            try:
                if self.bus is not None and self.bus.is_connected:
                    self.bus.disconnect(disable_torque=False)
            finally:
                try:
                    self.video.close()
                finally:
                    self.ui.put(None)
