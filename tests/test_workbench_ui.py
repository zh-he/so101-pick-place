"""Offline checks for presentation state, full-resolution review and graceful fallback."""
import json
import sys
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "station"))
import settings
import so101_review_gui as gui
import studio_i18n as i18n
import workbench as ui
from policy_options import Policy, Options, Route, SSH_RUN
from review_player import FrameCache, STRIDE


def frames():
    return np.zeros((480, 640, 3), np.uint8), np.full((480, 640, 3), 255, np.uint8)


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.cache = FrameCache()
        self.addCleanup(self.cache.close)

    def flush(self):
        self.cache.writer.submit(lambda: None).result(timeout=5)

    def test_lossless_random_access_and_cleanup(self):
        pair = frames()
        for i in range(9):
            pair[0][10, 15, 2] = i
            pair[1][8, 25, 0] = 255 - i
            self.cache.append(pair)
        pair[0].fill(99)
        self.flush()
        self.assertTrue(self.cache.ready(9))
        self.assertFalse(self.cache.ready(8))
        self.assertIsNone(self.cache.read(9))
        for i in (8, 0, 3, 4):
            a, b = self.cache.read(i)
            self.assertEqual(a.shape, (480, 640, 3))
            self.assertEqual(a[10, 15, 2], i)
            self.assertEqual(b[8, 25, 0], 255-i)
        temp = self.cache.file
        self.cache.close()
        self.cache.close()
        self.cache.writer.shutdown(wait=True)
        self.assertTrue(temp.closed)
        self.assertIsNone(self.cache.read(0))

    def test_low_disk_and_bad_shape_cannot_masquerade_as_native(self):
        with patch("review_player.shutil.disk_usage", return_value=SimpleNamespace(free=1)):
            self.cache.append(frames())
            self.flush()
        self.assertTrue(self.cache.failed)
        self.assertIsNone(self.cache.file)
        broken = FrameCache()
        self.addCleanup(broken.close)
        broken.append((frames()[0],))
        self.assertFalse(broken.ready(1))
        self.assertTrue(broken.failed)

    def test_partial_write_falls_back(self):
        with patch("review_player.tempfile.TemporaryFile", side_effect=OSError("volume full")):
            self.cache.append(frames())
            self.flush()
        self.assertTrue(self.cache.failed)
        self.assertIsNone(self.cache.read(0))


class WorkbenchTest(unittest.TestCase):
    def setUp(self):
        self.profile = Path(self.enterContext(tempfile.TemporaryDirectory())) / "station.local.json"
        self.enterContext(patch.object(settings, "PROFILE", self.profile))
        self.enterContext(patch.dict(settings.SETTINGS, {"language": "zh", **ui.DEFAULTS}, clear=True))
        self.enterContext(patch.object(ui, "device_rows", return_value=[]))
        self.enterContext(patch.dict(ui.KEYS, {}, clear=True))
        self.addCleanup(i18n.set_language, i18n.current_language())
        self.root = tk.Tk()
        self.addCleanup(self.root.destroy)
        self.root.withdraw()
        self.app = gui.RecorderWindow(self.root)
        self.w = self.app.workspace

    def switch(self, code):
        self.w.language.set(i18n.LANGUAGES[code])
        self.w.change_language()
        self.assertEqual(i18n.current_language(), code)
        self.assertEqual(self.root.title(), i18n.TITLES[code])

    def test_language_persists_without_committing_device_draft(self):
        self.w.select("devices")
        self.w.fields["leader_port"].set("COM94")
        self.switch("en")
        self.assertIn("Devices", self.w.links["devices"]["text"])
        self.assertEqual(self.w.fields["leader_port"].get(), "COM94")
        self.assertTrue(self.w.device_changes())
        saved = json.loads(self.profile.read_text(encoding="utf-8"))
        self.assertEqual(saved["language"], "en")
        self.assertEqual(saved["leader_port"], ui.DEFAULTS["leader_port"])
        self.assertNotIn("cameras", saved)
        with patch.object(ui, "save_values", side_effect=OSError("read only")), \
                patch.object(ui.messagebox, "showwarning") as notice:
            self.w.language.set("中文")
            self.w.change_language()
            notice.assert_called_once()
        self.assertEqual(i18n.current_language(), "en")
        self.assertEqual(self.w.language.get(), "English")
        self.switch("zh")
        self.assertIn("设备校准", self.w.links["devices"]["text"])

    def test_translation_preserves_diagnostics_and_stage_counts(self):
        self.switch("en")
        self.assertIn("Overhead intrinsics", i18n.tr(" 1    顶部内参      04 / 20"))
        self.assertIn("04 / 20", i18n.tr(" 1    顶部内参      04 / 20"))
        summary = i18n.tr("顶部   拟合 RMS 0.047 px，留出图中位 RMS 0.039 px\n"
                          "腕部   拟合 RMS 0.202 px，留出图中位 RMS 0.171 px")
        self.assertNotRegex(summary, "[一-龥]")
        self.assertIn("Wrist   Fit RMS 0.202 px", summary)
        change = i18n.tr("主臂串口　COM6 → 空\n顶部相机　未选择 → USB 0")
        self.assertIn("COM6 → empty", change)
        self.assertIn("Unassigned → USB 0", change)
        text = i18n.tr("主臂 COM6 与 旧设备.json 有 1 个舵机不符。elbow（零位、下限）")
        self.assertIn("Leader COM6", text)
        self.assertIn("旧设备.json", text)
        self.assertIn("elbow (offset, lower limit)", text)
        self.assertIn("20.0°", i18n.tr("5/6 已对齐　先增大主臂肘部屈伸读数　10.0° → 20.0°"))

    def test_new_policy_route_and_user_text_survive_language_changes(self):
        self.w.select("test")
        self.switch("en")
        self.app.new_policy_btn.invoke()
        win = self.app.settings_window
        location = win.fields["location"]
        location.current(1)
        location.event_generate("<<ComboboxSelected>>")
        self.assertEqual(location.raw.get(), SSH_RUN)
        self.assertIn("SSH", location.get())
        win.destroy()
        opt = Options(checkpoint="~/模型/060000/pretrained_model", steps=10, samples=8, task="放进杯子")
        policy = Policy("测试 DP", "DP", opt, Route("robot-server"))
        self.app.policies[policy.label] = policy
        self.app.selector.configure(values=self.app.policy_choices())
        self.app.selector.set(policy.label)
        self.app.pick_model()
        session = self.app.session
        for code in ("zh", "en"):
            self.switch(code)
            self.assertIn("测试 DP", self.app.selector.get())
            self.assertIn("060000", self.app.detail["text"])
            self.assertIn("robot-server", self.app.detail["text"])
            self.assertIs(self.app.session, session)
            self.assertEqual(self.app.inference_options(), opt)
            self.assertEqual(self.app.endpoint.get(), "ssh://robot-server")
        self.w.select("rua")
        self.w.rua.task.set("放进杯子")
        self.switch("zh")
        self.switch("en")
        self.assertEqual(self.w.rua.task.get(), "放进杯子")
        self.assertFalse(self.w.rua.busy)

    def test_review_shortcuts_never_score_or_change_the_trace(self):
        self.w.select("test")
        s = self.app.session
        s.trace_indices, s.cache, s.fps = range(5), FrameCache(), 30
        top, wrist = frames()
        for i in range(9):
            s.sample({"observation.state": (i, 1, 2, 3, 4, 5),
                      "observation.images.top": top, "observation.images.wrist": wrist})
        s.cache.writer.submit(lambda: None).result(timeout=5)
        s.phase = "review"
        before = list(s.return_trace)
        self.app.refresh()
        player = self.app.player
        self.assertTrue(player.native)
        player.seek(3)
        self.assertTrue(player.paused)
        self.assertEqual(player.shortcut(lambda: player.step(1)), "break")
        self.assertEqual(player.index, 4)
        player.mode_buttons[2].invoke()
        self.assertFalse(self.app.views[0].winfo_manager())
        self.switch("en")
        self.assertEqual((player.paused, player.index, player.focus_view), (True, 4, 1))
        self.assertIn("Retrace", self.app.drop_btn["text"])
        self.assertIn("Fold", self.app.keep_btn["text"])
        s.cache.failed = True
        player.seek(0)
        player.step(1)
        self.assertEqual(player.index, STRIDE)
        self.assertFalse(player.native)
        self.assertEqual(player.pair[0].shape, top[::3, ::3].shape)
        self.assertEqual(s.return_trace, before)
        self.assertFalse(s.decision.is_set())
        s.phase = "idle"
        self.app.refresh()
        self.assertIsNone(player.shortcut(player.toggle))
        self.assertTrue(all(view.winfo_manager() for view in self.app.views))


if __name__ == "__main__":
    unittest.main()
