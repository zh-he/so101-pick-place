"""No real hardware. Exercise the attended handoff, archive, and video encoders."""

import json
import sys
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from tkinter import ttk
from unittest.mock import Mock, patch

import av
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "station"))
import so101_review_gui as gui
from rua.kinematics import Interlock, eef
from rua.preview import preview, history, historical_preview
from rua.session import Session
from rua.video import Film, devices
from rua import panel


def find_button(parent, text):
    for child in parent.winfo_children():
        if isinstance(child, ttk.Button) and child.cget("text") == text:
            return child
        if answer := find_button(child, text):
            return answer


class Attended(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        run = self.run_mock = Session(self.folder, "fixture", ("dummy", "dummy", "dummy"))
        run.bus = Mock()
        run.video = Mock(t0=time.monotonic())
        self.left = np.zeros((480, 640, 3), np.uint8)
        self.right = np.full_like(self.left, 220)
        run.video.latest.return_value = (time.monotonic(), self.left, self.right)
        run.origin = run.last = np.array([-5, -103, 96, 79, -2, 3.0], float)
        run.bounds = np.array([[-120, -105, -98, -103, -180, 0], [120, 105, 98, 103, 180, 55]])
        run.log("start", joint_limits=run.bounds.tolist())
        with (
            patch("rua.session.position", return_value=run.last.copy()),
            patch("rua.session.read", return_value=np.zeros(6)),
        ):
            run.sense()
        run.bus.sync_write.assert_not_called()
        run.bus.enable_torque.assert_not_called()
        self.data = json.loads((self.folder / "request.json").read_text(encoding="utf-8"))
        self.raw = json.dumps(dict(token=self.data["token"], obs=0, rate=10, eef=[eef(run.last).tolist()]))

    def test_approval_scope(self):
        target, _, path = preview(self.data, self.raw)
        np.testing.assert_allclose(eef(path[-1]), target[0])
        for fields in (
            {"token": "old"},
            {"obs": 1},
            {"rate": 19},
            {"eef": [[1] * 5]},
            {"eef": [[1, 2, 3, 4, 5, float("nan")]]},
            {"eef": [[100, 0, 0, 10, 0, 99]]},
            {"joints": [0] * 6},
            {"eef": [[170, 0, 40, 10, 0, 0]]},
        ):
            with self.assertRaises(Interlock):
                preview(self.data, json.dumps({**json.loads(self.raw), **fields}))
        run = self.run_mock
        run.pause.set()
        with self.assertRaises(Interlock):
            run.command(run.last)
        run.bus.sync_write.assert_not_called()
        with self.assertRaises(Interlock):
            panel.calibration(panel.CALIBRATION, "wrong-follower")

    def test_recording(self):
        rows = [("USB", "video", "Wrist_Path"), ("speaker", "audio", "skip"), ("USB", "video", "Top_Path")]
        with (
            patch.dict("camera_pair.KEYS", {"top": "top_path", "wrist": "wrist_path"}, clear=True),
            patch("rua.video.device_rows", return_value=rows),
        ):
            self.assertEqual(devices(), {"top": "Top_Path", "wrist": "Wrist_Path"})
        for name in ("full.mp4", "motion.mp4"):
            film = Film(self.folder / name)
            try:
                for i in range(4):
                    film.write(np.hstack((self.left, self.right)), i * 50 if name == "full.mp4" else None)
            finally:
                film.close()
            with av.open(str(self.folder / name)) as playback:
                frames = list(playback.decode(video=0))
                self.assertEqual(len(frames), 4)
                frame = frames[0].to_ndarray(format="bgr24")
                self.assertEqual(frame.shape, (480, 1280, 3))
                self.assertGreater(frame[:, 640:].mean() - frame[:, :640].mean(), 200)

    def test_observation_loop_is_read_only_and_ignores_unsolicited_plans(self):
        run = self.run_mock
        bus = run.bus
        location = self.folder / "session"
        location.mkdir()
        run.out = location
        (location / "plan.json").write_text(self.raw, encoding="utf-8")
        run.input.put("observe")
        run.input.put("end")
        with (
            patch("rua.session.connect_bus", return_value=bus),
            patch("rua.session.check_health"),
            patch("rua.session.limits", return_value=run.bounds),
            patch("rua.session.position", return_value=run.last.copy()),
            patch("rua.session.read", return_value=np.zeros(6)),
        ):
            run.worker()
        self.assertFalse((location / "error.log").exists())
        first = json.loads((location / "obs00.json").read_text(encoding="utf-8"))
        recent = json.loads((location / "request.json").read_text(encoding="utf-8"))
        self.assertEqual(recent["obs"], 1)
        self.assertNotEqual(first["token"], recent["token"])
        bus.enable_torque.assert_not_called()
        bus.sync_write.assert_not_called()
        bus.disconnect.assert_called_once_with(disable_torque=False)

    def test_plan_indicator_and_expiry_never_send_a_command(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        app = gui.RecorderWindow(root)
        app.workspace.select("rua")
        ui = app.workspace.rua
        run = self.run_mock
        ui.out, ui.busy, ui.run = self.folder, True, run
        ui.display(self.data)
        file = self.folder / "plan.json"
        run.seen = time.monotonic()
        cases = [
            (None, "等待计划"),
            ("{", "计划格式有误"),
            (json.dumps({**json.loads(self.raw), "token": "previous"}), "等待本次计划"),
            (json.dumps({**json.loads(self.raw), "eef": []}), "计划格式有误"),
            (self.raw, "可预览"),
        ]
        with patch.object(panel, "preview", wraps=preview) as check:
            for payload, status in cases:
                if payload:
                    file.write_text(payload, encoding="utf-8")
                ui.controls()
                self.assertIn(status, ui.plan_status.source_text)
                self.assertIn(" s", ui.plan_status.source_text)
                self.assertTrue(run.input.empty())
            check.assert_not_called()
            ui.plan_btn.invoke()
            check.assert_called_once()
        run.seen -= 76
        ui.update_plan_state()
        self.assertIn("已过期", ui.plan_status.source_text)
        for button in (ui.copy_btn, ui.plan_btn, ui.execute_btn):
            self.assertTrue(button.instate(["disabled"]))
        self.assertFalse(ui.refresh_btn.instate(["disabled"]))
        self.assertTrue(run.input.empty())
        run.bus.enable_torque.assert_not_called()
        run.bus.sync_write.assert_not_called()
        ui.dismiss()
        run.seen = time.monotonic()
        ui.controls()
        self.assertFalse(ui.plan_btn.instate(["disabled"]))
        self.assertEqual(file.read_text(encoding="utf-8"), self.raw)

    def test_no_automatic_handoff_and_readonly_replay(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        app = gui.RecorderWindow(root)
        run = self.run_mock
        with patch.object(panel, "serial_for") as serial, patch.object(panel, "camera_indices") as cameras:
            app.workspace.select("rua")
            ui = app.workspace.rua
            ui.out, ui.busy, ui.run = self.folder, True, run
            ui.display(self.data)
            ui.controls()
            app.workspace.select("test")
            self.assertEqual(app.workspace.page, "rua")
            file = self.folder / "plan.json"
            file.write_text(self.raw, encoding="utf-8")
            ui.plan_btn.invoke()
            self.assertTrue(run.input.empty())
            button = find_button(ui.dialog, "确认执行本段")
            with patch.object(panel.messagebox, "askyesno", return_value=False):
                button.invoke()
            self.assertTrue(run.input.empty())
            file.write_text("changed after preview", encoding="utf-8")
            with patch.object(panel.messagebox, "askyesno", return_value=True):
                button.invoke()
            self.assertEqual(run.input.get_nowait(), self.raw)
            self.assertTrue(run.input.empty())
            ui.busy = False
            ui.controls()
            run.log("action", obs=0, rate=10, eef=json.loads(self.raw)["eef"])
            data, raw = history(self.folder / "actions.jsonl")["obs00"]
            self.assertEqual(data["token"], "offline")
            historical_preview(data, raw)
            with self.assertRaises(Interlock):
                preview(self.data, raw)
            with patch.object(
                panel.filedialog, "askopenfilename", return_value=str(self.folder / "actions.jsonl")
            ):
                ui.history_btn.invoke()
            ui.plan_btn.invoke()
            self.assertIsNotNone(ui.dialog)
            self.assertIsNone(find_button(ui.dialog, "确认执行本段"))
            self.assertTrue(run.input.empty())
            serial.assert_not_called()
            cameras.assert_not_called()
            app.workspace.select("test")
            self.assertEqual(app.workspace.page, "test")
