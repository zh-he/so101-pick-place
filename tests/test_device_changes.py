"""Exercise device-page edits with an isolated profile and simulated USB enumeration."""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import tkinter as tk
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "station"))
import settings
import so101_review_gui as gui
import workbench as ui
from camera_pair import LivePreview


class DeviceChangesTest(unittest.TestCase):
    def setUp(self):
        self.profile = Path(self.enterContext(tempfile.TemporaryDirectory())) / "station.local.json"
        self.enterContext(patch.object(settings, "PROFILE", self.profile))
        self.enterContext(patch.dict(os.environ))
        for key in ui.DEFAULTS:
            os.environ.pop("SO101_" + key.upper(), None)
        self.paths = {"top": "vid_one", "wrist": "vid_two"}
        self.rows = [("USB HD Camera", "video", path) for path in self.paths.values()]
        self.enterContext(patch.dict(settings.SETTINGS, ui.DEFAULTS, clear=True))
        self.enterContext(patch.dict(ui.KEYS, self.paths, clear=True))
        self.scan = self.enterContext(patch.object(ui, "device_rows", return_value=self.rows))
        self.warning = self.enterContext(patch.object(ui.messagebox, "showwarning"))
        self.worker = self.enterContext(patch.object(ui.Workspace, "start_joint_worker"))
        self.root = tk.Tk()
        self.addCleanup(self.root.destroy)
        self.root.withdraw()
        self.w = gui.RecorderWindow(self.root).workspace
        self.w.select("devices")

    def test_cancel_discard_and_save_from_the_dialog(self):
        w = self.w
        # Exercise the actual three buttons, including the Tk modal event loop.
        def leave(text):
            found = []

            def respond():
                dialog = next((item for item in self.root.winfo_children()
                               if isinstance(item, tk.Toplevel)), None)
                if not dialog:
                    return
                try:
                    for frame in dialog.winfo_children()[0].winfo_children():
                        for control in frame.winfo_children():
                            if control.cget("text") == text:
                                found.append(text)
                                control.invoke()
                                return
                finally:
                    if dialog.winfo_exists():
                        dialog.destroy()

            self.root.after(40, respond)
            w.links["collect"].invoke()
            self.assertEqual(found, [text])

        w.fields["leader_port"].set("COM8")
        leave("取消")
        self.assertEqual(w.page, "devices")
        self.assertEqual(w.fields["leader_port"].get(), "COM8")
        leave("放弃")
        self.assertEqual(w.page, "collect")
        self.assertFalse(self.profile.exists())
        w.select("devices")
        self.assertEqual(w.fields["leader_port"].get(), "COM6")
        w.fields["follower_id"].set("follower_test")
        leave("保存")
        self.assertEqual(w.page, "collect")
        self.assertEqual(json.loads(self.profile.read_text())["follower_id"], "follower_test")
        self.assertEqual(settings.value("follower_id"), "follower_test")
        self.assertFalse(self.worker.called)

    def test_preview_uses_uncommitted_paths_and_rechecks_identity(self):
        draft = {"top": self.paths["wrist"], "wrist": self.paths["top"]}
        stream = LivePreview(bindings=draft)
        with patch("camera_pair.device_rows", return_value=self.rows) as scan:
            stream.indices = stream.selected_indices()
            self.assertEqual(stream.indices, {"top": 1, "wrist": 0})
            stream.check_selection()
            scan.return_value = self.rows[::-1]
            with self.assertRaises(RuntimeError):
                stream.check_selection()
            scan.return_value = self.rows[:1]
            with self.assertRaises(RuntimeError):
                stream.selected_indices()
        self.assertEqual(ui.KEYS, self.paths)

    def test_preview_swap_cancel_and_stale_frames(self):
        w = self.w
        top = np.zeros((480, 640, 3), dtype=np.uint8)
        wrist = np.full_like(top, 255)
        for accept in (False, True):
            stream = Mock(indices={"top": 0, "wrist": 1}, stopping=threading.Event(), error=None)
            stream.is_alive.side_effect = lambda: not stream.stopping.is_set()
            frames = {"top": top, "wrist": wrist}
            stream.latest = (time.monotonic() - 5, frames)
            with patch("device_preview.LivePreview", return_value=stream) as factory:
                w.preview_pair_btn.invoke()
                factory.assert_called_once_with(bindings=self.paths)
                dialog = w.pair_dialog
                self.assertTrue(dialog.apply_btn.instate(["disabled"]))
                dialog.close(True)
                self.assertFalse(dialog.closing)
                stream.latest = (time.monotonic(), frames)
                dialog.render()
                self.assertIs(dialog.views[0].frame, top)
                dialog.swap_btn.invoke()
                self.assertIs(dialog.views[0].frame, wrist)
                self.assertEqual(dialog.views[0].index, 1)
                w.select("test")
                self.assertEqual(w.page, "devices")
                dialog.close(accept)
                self.root.wait_window(dialog)
                self.assertIsNone(w.pair_dialog)
                self.assertEqual(w.cam_boxes["top"].current(), int(accept))
                self.assertEqual(w.cam_boxes["wrist"].current(), int(not accept))
                self.assertEqual(ui.KEYS, self.paths)
                self.assertFalse(self.profile.exists())
        self.worker.assert_not_called()

    def test_refresh_keeps_physical_selection_across_index_changes(self):
        w = self.w
        w.cam_boxes["top"].current(1)
        w.cam_boxes["wrist"].current(0)
        self.scan.return_value = list(reversed(self.rows))
        w.scan()
        self.assertEqual(w.cam_boxes["top"].current(), 0)
        self.assertEqual(w.cam_boxes["wrist"].current(), 1)
        with patch.object(w, "ask_device_changes", return_value="save") as prompt:
            w.select("test")
        self.assertEqual(len(prompt.call_args.args[0]), 2)
        self.assertEqual(w.page, "test")
        swapped = {"top": "vid_two", "wrist": "vid_one"}
        self.assertEqual(ui.KEYS, swapped)
        self.assertEqual(json.loads(self.profile.read_text())["cameras"], swapped)
        w.select("devices")
        self.assertEqual(w.device_changes(), [])

    def test_error_keeps_the_draft_and_previous_binding(self):
        w = self.w
        with patch.object(w, "ask_device_changes", return_value="save"):
            w.fields["follower_port"].set("COM6")
            w.select("test")
            self.assertEqual(w.page, "devices")
            self.assertEqual(w.fields["follower_port"].get(), "COM6")
            w.fields["follower_port"].set("COM7")
            w.cam_boxes["top"].current(1)
            w.select("collect")
            self.assertEqual(w.page, "devices")
            w.cam_boxes["wrist"].current(0)
            with patch.object(ui, "save_values", side_effect=OSError("read only")):
                w.select("collect")
        self.assertEqual(w.page, "devices")
        self.assertEqual(self.warning.call_count, 3)
        self.assertEqual(w.fields["follower_port"].get(), "COM7")
        self.assertEqual(ui.KEYS, self.paths)
        self.assertFalse(self.profile.exists())

    def test_unplugged_camera_is_never_silently_substituted(self):
        w = self.w
        w.cam_boxes["top"].current(1)
        w.cam_boxes["wrist"].current(0)
        self.scan.return_value = self.rows[:1]
        w.scan()
        self.assertIn("未检测", w.cam_boxes["top"].get())
        with patch.object(w, "ask_device_changes", return_value="save"):
            w.select("test")
        self.assertEqual(w.page, "devices")
        self.assertFalse(self.profile.exists())
        self.scan.side_effect = RuntimeError("offline")
        w.scan()
        self.assertTrue(w.device_changes())
        self.scan.side_effect = None
        self.scan.return_value = self.rows
        w.scan()
        self.assertEqual(w.cam_boxes["top"].current(), 1)
        self.assertEqual(w.cam_boxes["wrist"].current(), 0)

    def test_unchanged_and_inspection_only_selections_do_not_prompt(self):
        w = self.w
        w.fields["leader_id"].set("changed")
        with patch.object(w, "ask_device_changes", return_value="cancel") as prompt:
            w.select("devices")
            self.assertEqual(w.fields["leader_id"].get(), "changed")
            w.fields["leader_id"].set(ui.DEFAULTS["leader_id"])
            w.select_joint_file("leader", self.profile.with_name("preview.json"), "")
            self.scan.return_value = []
            w.scan()
            w.select("test")
            self.assertEqual(w.page, "test")
            prompt.assert_not_called()
        self.assertFalse(self.profile.exists())

    def test_calibration_cancel_and_window_close_preserve_edits(self):
        w = self.w
        w.fields["leader_id"].set("new_leader")
        with patch.object(ui.messagebox, "askokcancel", return_value=False):
            w.begin("leader")
        with patch.object(w, "ask_device_changes", return_value="cancel"):
            self.assertFalse(w.prepare_close())
        self.assertFalse(self.profile.exists())
        self.assertFalse(self.worker.called)
        with patch.object(ui.messagebox, "askokcancel", return_value=True):
            w.begin("leader")
        self.worker.assert_called_once_with(["leader"])
        self.assertEqual(settings.value("leader_id"), "new_leader")
        self.assertEqual(w.device_changes(), [])

    def test_environment_override_cannot_be_silently_ignored(self):
        with patch.dict(os.environ, {"SO101_LEADER_PORT": "COM9"}):
            self.assertFalse(self.w.persist())
            self.assertIn("SO101_LEADER_PORT", self.warning.call_args.args[1])
        self.assertFalse(self.profile.exists())


if __name__ == "__main__":
    unittest.main()
