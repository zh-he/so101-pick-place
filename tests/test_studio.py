"""Run in a Tk-capable environment. No serial port, camera or model is opened."""
from pathlib import Path
from unittest.mock import patch
import sys
import tempfile
import tkinter as tk
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'station'))
import so101_review_gui as gui
import so101_calibrate as cal
import camera_pair as devices
import workbench as ui
from so101_dp60k import ACT, COTRAIN, TRIM, LOCAL_ENDPOINT, SSH_ENDPOINT


class StudioTest(unittest.TestCase):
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
                    self.assertEqual(app.dp_rtc,model!=ACT)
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
