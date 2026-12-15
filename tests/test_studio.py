"""Run in a Tk-capable environment. No serial port, camera or model is opened."""
from pathlib import Path
from unittest.mock import patch
import json
import sys
import tempfile
import tkinter as tk
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'station'))
import so101_review_gui as gui
import so101_calibrate as cal
import camera_pair as devices
import workbench as ui
import settings
import policy_dialog
from so101_dp60k import ACT_MODELS


class StudioTest(unittest.TestCase):
    def test_collection_directory_validation(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            batch = root / "双相机 数据 #1" / "batch"
            args = gui.station.record_args(batch, top_index=1, wrist_index=0)
            # A literal # must be quoted for the YAML-backed CLI parser.
            raw_path = next(arg.split("=", 1)[1] for arg in args if arg.startswith("--dataset.root="))
            self.assertEqual(Path(json.loads(raw_path)), batch)
            missing = root / "missing"
            file = root / "existing.txt"
            file.write_text("keep")
            for bad in ("", "relative", missing, file):
                with self.assertRaises(ValueError):
                    gui.collection_directory(bad)
            self.assertFalse(missing.exists())
            with patch.object(gui.station, "DATASETS", root / "datasets"):
                self.assertEqual(gui.collection_directory(gui.station.DATASETS), root / "datasets")
                self.assertEqual(list((root / "datasets").iterdir()), [])
            with patch.object(gui, "NamedTemporaryFile", side_effect=PermissionError("read only")):
                with self.assertRaisesRegex(ValueError, "无法写入"):
                    gui.collection_directory(root)
            self.assertEqual(file.read_text(), "keep")

    def test_collection_picker_and_batch_paths(self):
        def button(widget, text):
            def all_children(parent):
                for child in parent.winfo_children():
                    yield child
                    yield from all_children(child)
            return next(c for c in all_children(widget)
                        if isinstance(c, gui.ttk.Button) and c.cget("text").strip() == text)

        with tempfile.TemporaryDirectory() as scratch, patch.dict(settings.SETTINGS, {}, clear=True), \
                patch.object(settings, "PROFILE", Path(scratch) / "local.json"), \
                patch.object(gui.station, "DATASETS", Path(scratch) / "datasets"), \
                patch.object(gui.station, "conflicting_capture", return_value=None), \
                patch.object(gui, "camera_indices", return_value={"top":1, "wrist":0}) as cameras, \
                patch.object(gui, "messagebox") as messages, patch.object(gui.threading, "Thread") as worker:
            pick = Path(scratch) / "双相机 数据 #1"
            pick.mkdir()
            root = tk.Tk()
            root.withdraw()
            try:
                app = gui.RecorderWindow(root)
                app.workspace.select("collect")
                self.assertEqual(app.heading.master.grid_size()[1], 2)
                self.assertEqual(app.settings_btn.cget("text").strip(), "批次设置")
                for action in ("取消", "应用设置"):
                    with patch.object(policy_dialog.filedialog, "askdirectory", return_value=str(pick)) as browse:
                        app.settings_btn.invoke()
                        root.update_idletasks()
                        browse.assert_not_called()
                        button(app.settings_window, "浏览").invoke()
                        browse.assert_called_once()
                        button(app.settings_window, action).invoke()
                    if action == "取消":
                        self.assertEqual(app.collection_dir, gui.station.DATASETS)
                        self.assertFalse(settings.PROFILE.exists())
                self.assertEqual(app.collection_dir, pick)
                self.assertEqual(json.loads(settings.PROFILE.read_text(encoding="utf8"))["collection_dir"], str(pick))
                app.start()
                app.refresh()
                self.assertEqual(app.folder.parent, pick)
                self.assertTrue(app.folder.name.startswith("so101_pick_place_top_wrist_"))
                self.assertEqual(list(pick.iterdir()), [])
                self.assertEqual(worker.return_value.start.call_count, 1)
                worker.return_value.is_alive.return_value = False
                app.session.phase = "done"
                app.folder.mkdir()
                app.refresh()
                self.assertEqual(app.output_link, app.folder)
                self.assertTrue(app.open_folder.winfo_manager())
                app.folder.rmdir()
                app.workspace.select("test")
                self.assertEqual(app.heading.master.grid_size()[1], 2)
                self.assertEqual(app.settings_btn.cget("text").strip(), "推理设置")
                self.assertTrue(app.selector.winfo_manager())
                self.assertFalse(hasattr(app, "teach_btn"))
                app.session.phase = "await_trial"
                app.refresh()
                self.assertTrue(app.home_btn.winfo_manager())
                app.session.phase = "idle"
                app.workspace.select("collect")
                self.assertEqual(app.heading.master.grid_size()[1], 2)
                pick.rmdir()
                cameras.reset_mock()
                app.start()
                messages.showwarning.assert_called_once()
                cameras.assert_not_called()
                self.assertEqual(app.session.phase, "idle")
                app.settings()
                button(app.settings_window,"恢复默认目录").invoke()
                button(app.settings_window,"应用设置").invoke()
                self.assertEqual(app.collection_dir, gui.station.DATASETS)
                self.assertEqual(settings.SETTINGS["collection_dir"], "")
            finally:
                if 'app' in locals() and app._refresh_job:
                    root.after_cancel(app._refresh_job)
                root.destroy()

    def test_archive_keeps_original_and_checks_legacy_usb_identity(self):
        key="6&abc128&0&0000"
        current="@device_pnp_#vid_1e45&pid_8022&mi_00#"+key+"#{id}"
        with tempfile.TemporaryDirectory() as tmp,patch.dict(devices.KEYS,{"top":key,"wrist":"w"}):
            source=Path(tmp)/"source"
            record=cal.write_record(source,"top-intr",cal.np.zeros((480,640,3),cal.np.uint8),
                                    cal.np.zeros((88,2)),[],1)
            devices.KEYS['top']=current
            self.assertTrue(cal.matches_camera("top",key))
            self.assertFalse(cal.matches_camera("wrist",key))
            self.assertFalse(cal.matches_camera("top",key[2:]))
            copy=cal.import_session(source,Path(tmp)/"copies")
            self.assertNotEqual(copy,source)
            self.assertEqual(record.read_bytes(),(copy/"top-intr"/record.name).read_bytes())
            devices.KEYS['top']=current.replace("abc128","abc129")
            with self.assertRaises(ValueError):
                cal.import_session(source,Path(tmp)/"copies")
            self.assertEqual(list((Path(tmp)/"copies").iterdir()),[copy])

    def test_calibration_binding(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(devices.KEYS, {"top":"a","wrist":"b"}):
            data = Path(tmp)
            args = (cal.np.zeros((480,640,3),cal.np.uint8),cal.np.zeros((88,2)),[],1)
            cal.write_record(data,"top-intr",*args)
            self.assertEqual(len(cal.load_stage(data/"top-intr",cal.board_points(20),1)),1)
            devices.KEYS["top"]="another"
            with self.assertRaises(ValueError):
                cal.load_stage(data/"top-intr",cal.board_points(20),1)
            with self.assertRaises(ValueError):
                cal.write_record(data,"wrist-intr",*args)

    def test_bindings(self):
        with patch.dict(devices.KEYS, {"top":"usb/b","wrist":"usb/a"}, clear=True):
            rows=[("Integrated","video","laptop"),("USB","video","usb/a"),("USB","video","usb/b")]
            self.assertEqual(devices.resolve_rows(rows), {"top":2,"wrist":1})
            for invalid in (rows[:2],rows+rows[1:]):
                with self.assertRaises(RuntimeError):
                    devices.resolve_rows(invalid)
        with self.assertRaises(ValueError):
            ui.validate_ports({**ui.DEFAULTS,"leader_port":"COM5"})

    def test_navigation(self):
        with tempfile.TemporaryDirectory() as scratch, patch.object(ui,"HERE",Path(scratch)), \
                patch.object(ui,"device_rows",return_value=[]), patch.object(cal,"connect_camera") as camera, \
                patch.object(gui.RecorderWindow,"record") as record:
            root=tk.Tk()
            root.withdraw()
            try:
                app=gui.RecorderWindow(root)
                w=app.workspace
                for key in ("devices","camera","collect","test"):
                    w.select(key)
                    root.update_idletasks()
                    self.assertEqual(w.page,key)
                    if key=="camera":
                        self.assertEqual(len(w.camera.buttons),6)
                        self.assertIsNone(w.camera.cap)
                    if key=="collect":
                        self.assertFalse(app.is_eval)
                self.assertTrue(app.is_eval)
                for label,(endpoint,model) in ui.MODES.items():
                    app.selector.set(label)
                    app.pick_model()
                    self.assertEqual((app.endpoint.get(),app.deployment.get()),(endpoint,model))
                    self.assertEqual(app.dp_rtc,model not in ACT_MODELS)
                    self.assertFalse(app.assisted_start)
                app.settings()
                root.update_idletasks()
                app.settings_window.destroy()
                app.session.phase="recording"
                w.select("devices")
                self.assertEqual(w.page,"test")
                app.session.phase="idle"
                w.select("devices")
                self.assertEqual(w.page,"devices")
                self.assertFalse(camera.called or record.called)
            finally:
                root.destroy()


if __name__=="__main__":
    unittest.main()
