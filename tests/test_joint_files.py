"""No serial access. Validate the file picker, local identity hints and schema."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import tkinter as tk
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "station"))
import joint_files as files


def sample():
    return {name: dict(id=i, drive_mode=0, homing_offset=-25, range_min=100, range_max=4000)
            for i,name in enumerate(files.MOTORS, 1)}


class JointFilesTest(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.path=self.root / "leader_v2.json"
        self.path.write_text(json.dumps(sample()),encoding="utf-8")

    def test_identity(self):
        self.assertEqual(files.check_joint_file(self.path, "leader"),sample())
        with self.assertRaises(ValueError):
            files.check_joint_file(self.path, "follower")
        other=self.root/"so_follower"/"sample.json"
        other.parent.mkdir()
        other.write_bytes(self.path.read_bytes())
        with self.assertRaises(ValueError):
            files.check_joint_file(other,"leader")
        with self.assertRaises(ValueError):
            files.device_file("leader", "../bad")
        with self.assertRaises(ValueError):
            files.check_joint_file(self.root/"missing.json","leader")

    def test_bad_content(self):
        for contents in (b'{',b'{"id":1,"id":2}',b'\xff',b'[]',b'{}',b' '*65537):
            self.path.write_bytes(contents)
            with self.assertRaises(ValueError):
                files.check_joint_file(self.path,"leader")
        for changes in (dict(id=2),dict(id=True),dict(homing_offset=-2048),
                        dict(range_min=4000),dict(range_max=4096),dict(drive_mode=5)):
            data=sample()
            data['shoulder_pan'].update(changes)
            self.path.write_text(json.dumps(data),encoding='utf-8')
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                files.check_joint_file(self.path,"leader")
        data=sample()
        del data['gripper']['range_max']
        self.path.write_text(json.dumps(data),encoding="utf-8")
        with self.assertRaises(ValueError):
            files.check_joint_file(self.path,"leader")

    def test_collection_stops_before_follower_if_leader_mismatches(self):
        cfg=SimpleNamespace(teleop=SimpleNamespace(id="leader_v2",port="COM6"),
                            robot=SimpleNamespace(id="follower_v4",port="COM5"))
        with patch.object(files,'inspect_arm',side_effect=RuntimeError("mismatch")) as inspect:
            with self.assertRaisesRegex(RuntimeError,"mismatch"):
                files.verify_for_collection(cfg)
            inspect.assert_called_once_with("leader","COM6","leader_v2")

    def test_readback_never_enables_or_writes(self):
        from unittest.mock import MagicMock
        arm=MagicMock()
        bus=arm.bus
        bus.calibration={k:SimpleNamespace(**x) for k,x in sample().items()}
        current=sample()
        current["wrist_roll"]["homing_offset"]+=1
        bus.read_calibration.return_value={k:SimpleNamespace(**x) for k,x in current.items()}
        with patch.object(files,'calibration_dir',return_value=self.root),\
             patch('lerobot.teleoperators.so_leader.SO101Leader',return_value=arm):
            with self.assertRaisesRegex(RuntimeError,"1 个舵机"):
                files.inspect_arm("leader","COM6","leader_v2")
            bus.disconnect.assert_called_once_with(disable_torque=False)
            for action in (arm.connect,bus.enable_torque,bus.disable_torque,bus.write_calibration,bus.write,bus.sync_write):
                action.assert_not_called()

    def test_selected_file_is_compared_not_the_default(self):
        import joint_worker
        from unittest.mock import MagicMock
        from contextlib import redirect_stdout
        from io import StringIO
        preview=self.root/"异地 备份"/"leader_v2.json"
        preview.parent.mkdir()
        other=sample()
        other["wrist_roll"]["homing_offset"]+=1
        preview.write_text(json.dumps(other),encoding="utf8")
        follower=self.root/"follower_v4.json"
        follower.write_bytes(self.path.read_bytes())
        bus=MagicMock()
        bus.read_calibration.return_value={k:SimpleNamespace(**x) for k,x in sample().items()}
        args=["joint_worker.py","--inspect","COM6","leader_v2",str(preview),
              "COM5","follower_v4",str(follower)]
        with patch("lerobot.motors.SerialMotorsBus",return_value=bus) as create, \
             patch.object(sys,"argv",args),patch.object(files,"calibration_dir",return_value=self.root):
            report=StringIO()
            with redirect_stdout(report):
                joint_worker.inspect_devices()
            self.assertIn("@device leader mismatch",report.getvalue())
            self.assertIn("wrist_roll（零位）",report.getvalue())
            self.assertIn("@device follower match",report.getvalue())
            self.assertEqual([call.kwargs["port"] for call in create.call_args_list],["COM6","COM5"])
            self.assertEqual(bus.read_calibration.call_count,2)
            self.assertEqual(bus.disconnect.call_count,2)
            bus.disconnect.assert_called_with(disable_torque=False)
            for action in (bus.enable_torque,bus.disable_torque,bus.write_calibration,bus.write,bus.sync_write):
                action.assert_not_called()
            preview.write_text("{}",encoding="utf8")
            with self.assertRaises(RuntimeError):
                files.inspect_arm("leader","COM6","leader_v2",preview=preview)
            self.assertEqual(create.call_count,2)

    def test_check_only(self):
        import so101_review_gui as gui
        import workbench as ui
        import joint_profiles as jp
        import settings
        import serial
        follower=self.root/"follower_v4.json"
        folder=self.root/"自定义 目录"
        folder.mkdir()
        preview=folder/"leader_backup.json"
        raw=self.path.read_bytes()
        preview.write_bytes(raw)
        follower.write_bytes(raw)
        profile=self.root/"station.local.json"
        defaults=dict(ui.DEFAULTS)
        profile.write_text(json.dumps(defaults),encoding="utf8")
        with patch.object(ui,"device_rows",return_value=[]),patch.object(files,"calibration_dir",return_value=self.root),\
             patch.object(ui,"calibration_dir",return_value=self.root), patch.object(ui,"save_values") as save,\
             patch.object(settings,"PROFILE",profile),patch.dict(settings.SETTINGS,defaults,clear=True),\
             patch.object(jp.filedialog,"askdirectory",return_value=str(folder)):
            root=tk.Tk()
            root.withdraw()
            try:
                app=gui.RecorderWindow(root)
                w=app.workspace
                w.select("devices")
                with patch.object(serial.Serial,"open") as port,patch.object(ui.subprocess,"Popen") as proc:
                    self.assertEqual(w.joint_status['leader']['text'],"文件有效 · 未核对")
                    self.assertEqual(w.joint_path("leader"),self.path)
                    w.choose_joint_file("leader")
                    d=w.joint_dialog
                    d.browse_btn.invoke()
                    d.apply_btn.invoke()
                    self.assertEqual(w.joint_choices,{"leader":preview})
                    self.assertEqual(json.loads(profile.read_text()),defaults)
                    self.assertEqual(w.fields["leader_id"].get(),"leader_v2")
                    w.choose_joint_file("follower")
                    d=w.joint_dialog
                    d.browse_btn.invoke()
                    d.apply_btn.invoke()
                    self.assertIn("主臂",d.note["text"])
                    self.assertTrue(d.winfo_exists())
                    d.destroy()
                    self.assertEqual(w.joint_path("follower"),follower)
                    w.choose_joint_file("leader")
                    d=w.joint_dialog
                    d.alias.set("左侧主臂")
                    d.apply_btn.invoke()
                    self.assertEqual(jp.aliases("leader"),{"左侧主臂":preview})
                    self.assertFalse(jp.aliases("follower"))
                    self.assertIn("左侧主臂",w.joint_boxes["leader"].get())
                    with patch.object(ui.messagebox,"askokcancel",return_value=False):
                        w.inspect_devices()
                    self.assertFalse(proc.called)
                    with patch.object(w,"start_joint_worker") as launch, \
                         patch.object(ui.messagebox,"askokcancel",return_value=True):
                        w.inspect_devices()
                        launch.assert_called_once_with(["--inspect","COM6","leader_v2",str(preview),
                                                        "COM5","follower_v4",str(follower)])
                    self.assertIn(str(preview),w.transcript.get('1.0','end'))
                    self.assertEqual(w.joint_path("leader"),preview)
                    w.choose_joint_file("leader")
                    w.joint_dialog.alias.set("历史主臂")
                    w.joint_dialog.apply_btn.invoke()
                    self.assertEqual(jp.aliases("leader"),{"历史主臂":preview})
                    with self.assertRaises(ValueError):
                        jp.save_alias("leader","","历史主臂",self.path)
                    w.joint_boxes["leader"].current(0)
                    w.pick_joint_file("leader")
                    self.assertEqual(w.joint_path("leader"),self.path)
                    w.fields["leader_id"].set("leader_new")
                    self.assertIn("leader_new.json",w.joint_boxes["leader"].get())
                    self.assertEqual(w.joint_status["leader"]["text"],"未找到")
                    w.joint_boxes["leader"].current(1)
                    w.pick_joint_file("leader")
                    self.assertEqual(w.joint_path("leader"),preview)
                    w.choose_joint_file("leader")
                    w.joint_dialog.remove_btn.invoke()
                    self.assertFalse(jp.aliases("leader"))
                    self.assertEqual(w.joint_choices,{})
                    self.assertFalse(port.called or proc.called or save.called)
                    saved=json.loads(profile.read_text(encoding="utf8"))
                    self.assertEqual({k:saved[k] for k in defaults},defaults)
                    for f in (self.path,preview,follower):
                        self.assertEqual(f.read_bytes(),raw)
            finally:
                root.destroy()


if __name__=="__main__":
    unittest.main()
