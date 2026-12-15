"""Offline contract checks. No GPU, SSH connection, video feed or real arm."""
from dataclasses import replace
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
import tkinter as tk
from tkinter import ttk
import unittest
from unittest.mock import patch, Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"station"))
import so101_review_gui as gui
import so101_dp60k as transport
import workbench
import remote_browser
import remote_listing
import settings
from policy_options import Options, TRIM, ACT, ACT60, PI05, COTRAIN, FAST, default_path
from policy_options import NEW_POLICY, SSH_RUN, load_policies, Policy, update_policy


def model_fixture(base, kind="dp-trim-100k"):
    folder = base / "含 空格" / "pretrained_model"
    folder.mkdir(parents=True)
    (folder/"config.json").write_bytes((ROOT/"configs"/kind/"config.json").read_bytes())
    for f in ("model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
        (folder/f).touch()
    return folder


def descendants(parent):
    for widget in parent.winfo_children():
        yield widget
        yield from descendants(widget)


class OptionsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        profile = patch.object(settings,"PROFILE",Path(temp.name)/"profile.json")
        profile.start()
        self.addCleanup(profile.stop)
        config = patch.dict(settings.SETTINGS, {"policy_directories":{}}, clear=True)
        config.start()
        self.addCleanup(config.stop)

    def test_device_save_preserves_direct_route(self):
        settings.PROFILE.write_text(json.dumps(dict(cotrain_host="gpu",cotrain_via="")),encoding="utf-8")
        with patch.dict(settings.SETTINGS,dict(cotrain_host="old",cotrain_via="jump")):
            settings.save_values(leader_port="COM6")
        saved=json.loads(settings.PROFILE.read_text(encoding="utf-8"))
        self.assertEqual(saved,dict(cotrain_host="gpu",cotrain_via="",leader_port="COM6"))
        with patch.dict(settings.SETTINGS,saved):
            route=transport.remote_command(True,["-B","-c","print(1)"])
            self.assertEqual(route[-2],"gpu")
            self.assertEqual(shlex.split(route[-1])[0],"env")
            self.assertNotIn("jump",route)

    def test_preselect_cotrain(self):
        root=tk.Tk()
        root.withdraw()
        try:
            with patch.dict(settings.SETTINGS,{"default_policy":"cotrain"}):
                app=gui.RecorderWindow(root)
                app.workspace.select("test")
                self.assertEqual(app.endpoint.get(),transport.COTRAIN_ENDPOINT)
                self.assertEqual(app.deployment.get(),COTRAIN)
                self.assertTrue(app.dp_rtc)
                self.assertEqual(app.session.phase,"idle")
        finally:
            root.destroy()

    def test_remote_picker_script_and_ssh_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = model_fixture(Path(tmp))
            self.assertEqual(remote_listing.inspect_folder(folder,"pi05")["error"],"type")
            self.assertEqual(remote_listing.inspect_folder(tmp,"diffusion")["checkpoint"],"")
            run = subprocess.run
            def local_probe(args,**kwargs):
                self.assertEqual(args[-2],"jump")
                command = shlex.split(args[-1])
                self.assertEqual(command[-2],"gpu")
                python = shlex.split(command[-1])
                self.assertEqual(python[-1],"diffusion")
                return run([sys.executable,*python[python.index("-B"):-2],str(folder.parent),python[-1]],**kwargs)
            with patch.dict(settings.SETTINGS,dict(cotrain_via="jump",cotrain_host="gpu")):
                argv=transport.remote_command(True,["-B","-c","pass","/srv/model's path"])
                self.assertEqual(argv[-2],"jump")
                inner=shlex.split(argv[-1])
                self.assertEqual(inner[-2],"gpu")
                self.assertEqual(shlex.split(inner[-1])[-1],"/srv/model's path")
                with patch.object(remote_browser.subprocess,"run",side_effect=local_probe):
                    result=remote_browser.list_remote(FAST,"/srv/model's path",route=transport.Route("gpu",via="jump"))
                self.assertEqual(result["checkpoint"],str(folder.resolve()))
            with patch.object(remote_browser.subprocess,"run",side_effect=subprocess.TimeoutExpired("ssh",25)):
                with self.assertRaisesRegex(RuntimeError,"超时"):
                    remote_browser.list_remote(FAST,"~/bad")

    def test_remote_picker_without_overlay(self):
        root = tk.Tk()
        root.withdraw()
        try:
            app=gui.RecorderWindow(root)
            app.workspace.select("test")
            self.assertFalse(hasattr(app,"mat_panel"))
            model=COTRAIN
            app.selector.set(next(k for k,v in workbench.MODES.items() if v[1]==model))
            app.pick_model()
            app.session.phase="connecting"
            app.refresh()
            self.assertFalse(app.settings_btn.winfo_manager())
            app.session.phase="failed"
            app.refresh()
            self.assertEqual(app.heading.master.grid_size()[1], 2)
            self.assertTrue(app.settings_btn.winfo_manager())
            checkpoint="/srv/新模型 02/pretrained_model"
            response=dict(folder="/srv/新模型 02",parent="/srv",children=["pretrained_model"],
                          checkpoint=checkpoint)
            with patch.object(remote_browser,"list_remote",return_value=response) as listing:
                app.settings_btn.invoke()
                root.update()
                win=app.settings_window
                listing.assert_not_called()
                next(w for w in descendants(win) if isinstance(w,ttk.Button)
                     and w.cget("text").strip()=="浏览远程").invoke()
                picker=next(w for w in win.winfo_children() if isinstance(w,remote_browser.RemoteBrowser))
                until=time.monotonic()+3
                while picker.busy and time.monotonic()<until:
                    root.update()
                    time.sleep(.02)
                listing.assert_called_once()
                self.assertEqual(picker.checkpoint,checkpoint)
                picker.choose.invoke()
            self.assertEqual(app.inference_options().checkpoint,"")
            for caption in ("记住此预设的目录","应用设置"):
                next(w for w in descendants(win) if isinstance(w,(ttk.Button,ttk.Checkbutton))
                     and w.cget("text")==caption).invoke()
            self.assertEqual(app.inference_options().checkpoint,checkpoint)
            self.assertEqual(app.session.phase,"idle")
            self.assertEqual(Options.defaults(model).checkpoint,checkpoint)
            self.assertEqual(Options.defaults(PI05).checkpoint,"")
            self.assertTrue(settings.PROFILE.is_file())
            with patch.dict(settings.SETTINGS,{"cotrain_host":"another-host"}):
                self.assertEqual(Options.defaults(model).checkpoint,"")
            app.settings()
            for caption in ("恢复预设","应用设置"):
                next(w for w in descendants(app.settings_window) if isinstance(w,ttk.Button)
                     and w.cget("text")==caption).invoke()
            self.assertEqual(Options.defaults(model).checkpoint,"")
        finally:
            root.destroy()

    def test_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = model_fixture(Path(tmp))
            opt = Options(str(folder.parent),9,True,12)
            self.assertEqual(opt.checked(TRIM).checkpoint,str(folder.resolve()))
            for attrs in (dict(checkpoint=tmp),dict(steps=""),dict(steps=16),dict(samples=0),dict(samples="12.5")):
                with self.assertRaises(ValueError):
                    replace(opt,**attrs).checked(TRIM)
            with self.assertRaises(ValueError):
                replace(opt,rtc=False).checked(ACT)
            with self.assertRaises(ValueError):
                opt.checked(ACT)
        for attrs in (dict(checkpoint="C:/models/dir"),dict(samples=101),dict(task="  "),dict(steps=51)):
            with self.assertRaises(ValueError):
                replace(Options("~/pi run",6,True,10),**attrs).checked(COTRAIN)

    def test_act_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = model_fixture(Path(tmp), "act-trim-100k")
            opt = Options(str(folder))
            self.assertEqual(Options.defaults(ACT).steps, 15)
            self.assertFalse(Options.defaults(ACT).ensemble)
            self.assertTrue(replace(opt,ensemble=True).checked(ACT).ensemble)
            with self.assertRaises(ValueError):
                replace(opt,ensemble=True,steps=100).checked(ACT)
            with self.assertRaises(ValueError):
                replace(opt,ensemble=True,samples=10).checked(PI05)
            for h in (1, 15, 30, 40, 50, 100):
                self.assertEqual(replace(opt, steps=str(h)).checked(ACT).steps, h)
            for fields in (dict(steps=0), dict(steps=101), dict(steps=40, rtc=True)):
                with self.assertRaises(ValueError):
                    replace(opt, **fields).checked(ACT)
            config = folder / "config.json"
            meta = json.loads(config.read_text(encoding="utf-8"))
            meta["chunk_size"] = 32
            config.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"32"):
                replace(opt,steps=40).checked(ACT)

    def test_act_40_editor_to_session(self):
        self.check_act_editor(False)

    def test_act_ensemble_editor_to_session(self):
        self.check_act_editor(True)

    def test_act_60k_selector_and_session(self):
        self.assertEqual(Path(default_path(ACT60)).parent.name, "act_trimstart_60k")
        self.assertEqual(Path(default_path(ACT)).parent.name, "act_trimstart_100k")
        self.check_act_editor(True, ACT60)

    def check_act_editor(self, enabled, model=ACT):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gui.station,"conflicting_capture",return_value=None), \
                patch.object(gui,"camera_indices",return_value={"top":3,"wrist":5}), \
                patch.object(gui.RecorderWindow,"record") as record:
            folder = model_fixture(Path(tmp), "act-trim-100k")
            root = tk.Tk()
            root.withdraw()
            try:
                app = gui.RecorderWindow(root)
                app.workspace.select("test")
                choice = next(k for k,v in workbench.MODES.items() if v[1]==model)
                self.assertIn(choice, app.selector.cget("values"))
                if model == ACT60:
                    self.assertIn("Trim 60k", choice)
                app.selector.set(choice)
                app.pick_model()
                app.settings()
                win = app.settings_window
                fields = win.inference_entries
                self.assertEqual(fields[1].get(), default_path(model))
                for field, text in ((fields[1], str(folder)), (fields[2], "40")):
                    field.delete(0,tk.END)
                    field.insert(0,text)
                toggle = next(w for w in descendants(win) if isinstance(w,ttk.Checkbutton)
                              and w.cget("text").startswith("时间集成"))
                toggle.invoke()
                self.assertEqual(fields[2].get(),"10")
                if not enabled:
                    toggle.invoke()
                    self.assertEqual(fields[2].get(),"40")
                next(w for w in descendants(win) if isinstance(w,ttk.Button)
                     and w.cget("text")=="应用设置").invoke()
                self.assertFalse(win.winfo_exists())
                self.assertEqual(app.inference_options().steps,10 if enabled else 40)
                self.assertEqual(app.deployment.get(),model)
                if model == ACT60:
                    app.selector.set(next(k for k,v in workbench.MODES.items() if v[1]==ACT))
                    app.pick_model()
                    self.assertFalse(app.inference_options().ensemble)
                    app.selector.set(choice)
                    app.pick_model()
                    self.assertEqual(app.inference_options().checkpoint, str(folder.resolve()))
                app.start()
                app.worker.join(2)
                record.assert_called_once()
                self.assertEqual(app.session.chunk_steps,10 if enabled else 40)
                self.assertEqual(app.session.act_ensemble,enabled)
                self.assertFalse(app.session.rtc_enabled)
                self.assertFalse(app.session.assisted_start)
            finally:
                if 'app' in locals() and app._refresh_job is not None:
                    root.after_cancel(app._refresh_job)
                root.destroy()

    def test_editor_to_session(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gui.station,"conflicting_capture",return_value=None), \
                patch.object(gui,"camera_indices",return_value={"top":3,"wrist":5}), \
                patch.object(gui.RecorderWindow,"record") as record:
            folder = model_fixture(Path(tmp))
            root = tk.Tk()
            root.withdraw()
            try:
                app = gui.RecorderWindow(root)
                app.workspace.select("test")
                def pick(model):
                    app.selector.set(next(k for k,v in workbench.MODES.items() if v[1]==model))
                    app.pick_model()
                pick(TRIM)
                with patch("policy_dialog.filedialog.askdirectory",return_value=str(folder.parent)) as browse:
                    app.settings_btn.invoke()
                    root.update()
                    browse.assert_not_called()
                    next(w for w in descendants(app.settings_window) if isinstance(w,ttk.Button)
                         and w.cget("text").strip()=="浏览").invoke()
                    browse.assert_called_once()
                win = app.settings_window
                fields = win.inference_entries
                def change(field,value):
                    field.delete(0,tk.END)
                    field.insert(0,value)
                def apply():
                    next(w for w in descendants(win) if isinstance(w,ttk.Button)
                         and w.cget("text")=="应用设置").invoke()
                change(fields[0],"4")
                change(fields[2],"0")
                change(fields[3],"12")
                apply()
                self.assertTrue(win.winfo_exists())
                self.assertEqual(app.target,10)
                change(fields[2],"9")
                apply()
                self.assertFalse(win.winfo_exists())
                self.assertEqual(app.target,4)
                pick(ACT)
                self.assertFalse(app.dp_rtc)
                self.assertEqual(app.inference_options().checkpoint,"")
                pick(TRIM)
                self.assertIn("自定义目录",app.selector.get())
                app.settings()
                app.settings_window.destroy()
                self.assertEqual(app.inference_options(),Options(str(folder.resolve()),9,True,12))
                app.start()
                app.worker.join(2)
                record.assert_called_once()
                self.assertEqual(app.session.inference_steps,12)
                self.assertEqual(app.session.chunk_steps,9)
                self.assertEqual(app.session.checkpoint,str(folder.resolve()))
                self.assertTrue(app.session.rtc_enabled)
            finally:
                if 'app' in locals() and app._refresh_job is not None:
                    root.after_cancel(app._refresh_job)
                root.destroy()

    def test_named_profiles_ui_and_runtime(self):
        root=tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        app=gui.RecorderWindow(root)
        app.workspace.select("test")
        def button(text):
            return next(w for w in descendants(app.settings_window)
                        if isinstance(w,ttk.Button) and w.cget("text").strip()==text)
        def create():
            app.selector.set(NEW_POLICY)
            app.pick_model()
            return app.settings_window.fields
        with tempfile.TemporaryDirectory() as tmp:
            local=model_fixture(Path(tmp))
            fields=create()
            fields["name"].insert(0,"本地对照")
            fields["path"].set(str(local))
            fields["steps"].set("8")
            button("应用设置").invoke()
            previous=app.active_policy
            self.assertEqual(previous.options.steps,8)
            self.assertIsNone(previous.route)
            fields=create()
            fields["name"].insert(0,"训练机一")
            fields["location"].set(SSH_RUN)
            fields["location"].event_generate("<<ComboboxSelected>>")
            fields["host"].set("-invalid")
            fields["path"].set("~/model")
            button("应用设置").invoke()
            self.assertTrue(app.settings_window.winfo_exists())
            self.assertEqual(app.active_policy,previous)
            fields["host"].set("new-trainer")
            fields["python"].set("/env/py 1/python")
            fields["via"].set("hop")
            fields["pythonpath"].set("/repo/lerobot")
            fields["steps"].set("12")
            route=transport.Route("new-trainer","/env/py 1/python","hop","/repo/lerobot")
            with patch("policy_dialog.RemoteBrowser") as picker:
                button("浏览远程").invoke()
                self.assertEqual(picker.call_args.kwargs["route"],route)
            button("应用设置").invoke()
            remote=app.active_policy
            self.assertEqual(remote.route,route)
            self.assertEqual(app.endpoint.get(),"ssh://new-trainer")
            self.assertEqual(app.inference_options().checkpoint,"~/model")
            self.assertEqual(remote.model,FAST)
            with patch.dict(settings.SETTINGS,json.loads(settings.PROFILE.read_text(encoding="utf8")),clear=True):
                self.assertEqual(load_policies(),{previous.label:previous,remote.label:remote})
            app.selector.set(previous.label)
            app.pick_model()
            self.assertEqual(app.inference_options().checkpoint,str(local.resolve()))
            self.assertEqual(app.dp_steps,8)
            app.selector.set(remote.label)
            app.pick_model()
            with patch.object(gui.station,"conflicting_capture",return_value=None), \
                 patch.object(gui,"camera_indices",return_value={"top":3,"wrist":5}), \
                 patch.object(gui.messagebox,"askokcancel",return_value=True) as confirm, \
                 patch.object(gui.RecorderWindow,"record") as record:
                app.start()
                app.worker.join(2)
                self.assertIn("new-trainer",confirm.call_args.args[1])
                self.assertEqual(app.session.policy,remote)
                self.assertEqual(app.session.chunk_steps,12)
                record.assert_called_once()
            import so101_dp_rollout as rollout
            from contextlib import nullcontext
            app.session.shutdown.set()
            with patch.object(rollout,"connect_policy",return_value=nullcontext((Mock(),{}))) as worker, \
                    patch.object(rollout,"verify_config") as camera_check:
                rollout.run_dp_evaluation(app.session,None,remote.model,gui.SEMANTICS)
                camera_check.assert_not_called()
                self.assertEqual(worker.call_args.kwargs["route"],route)
                self.assertEqual(worker.call_args.kwargs["checkpoint"],"~/model")
                self.assertFalse(worker.call_args.kwargs["local"])
            app.session.phase="done"
            app.settings()
            with patch("policy_dialog.messagebox.askyesno",return_value=True):
                button("移除").invoke()
            self.assertEqual(app.active_policy,previous)
            self.assertEqual(load_policies(),{previous.label:previous})
            self.assertTrue(local.is_dir())

    def test_profile_routes_and_protocols(self):
        route=transport.Route("gpu2","/env/python",via="jump",pythonpath="/my python")
        for kind in ("ACT","DP","π₀.₅","π₀.₅ 联合训练"):
            p=Policy(kind,kind,Options("~/test",samples=7),route).checked()
            self.assertEqual(p.endpoint,"ssh://gpu2")
            update_policy(None,p)
            with self.assertRaises(ValueError):
                update_policy(None,p)
            self.assertEqual(load_policies()[p.label],p)
        for local,act in ((False,True),(True,False)):
            proc=Mock()
            proc.stdout=io.StringIO('{"ready":true,"rtc":false}\n'+
                                    json.dumps(dict(id=1,actions=[[0]*6]*8))+"\n")
            proc.stdin=Mock()
            with patch.object(transport.subprocess,"Popen",return_value=proc) as launch:
                with transport.connect_policy(True,act=act,pi05=not act,local=local,route=None if local else route,
                                              checkpoint="/test/model A") as (predict,_):
                    cmd=launch.call_args.args[0]
                    if local:
                        self.assertTrue(cmd[2].endswith("pi05_worker.py"))
                        self.assertNotIn("--shared",cmd)
                    else:
                        self.assertEqual(cmd[-2],"jump")
                        ssh=shlex.split(cmd[-1])
                        self.assertEqual(ssh[-2],"gpu2")
                        argv=shlex.split(ssh[-1])
                        for field in ("/env/python","PYTHONPATH=/my python","/test/model A"):
                            self.assertIn(field,argv)
                    rgb=np.zeros((480,640,3),np.uint8)
                    obs=dict(dict.fromkeys(transport.JOINTS,0.),top=rgb,wrist=rgb)
                    predict((obs,obs),2)
                    msg=json.loads(proc.stdin.write.call_args.args[0])
                    self.assertIn("observation",msg)
                    self.assertEqual("task" in msg,not act)

    def test_remote_argv_and_prompt(self):
        for model in (FAST,PI05,COTRAIN):
            pi = model!=FAST
            path = "/srv/project's models/run 04"
            proc = Mock()
            proc.stdout = io.StringIO('{"ready":true,"rtc":false}\n' +
                                      json.dumps(dict(id=1,actions=[[0]*6]*8))+"\n")
            proc.stdin = Mock()
            with patch.object(transport.subprocess,"Popen",return_value=proc) as launch, \
                    patch.object(transport,"value",side_effect=lambda k,d="": d), \
                    patch.object(transport,"encode_fast_pair",return_value={}):
                with transport.connect_policy(True,pi05=pi,cotrain=model==COTRAIN,checkpoint=path,
                        flow_steps=7 if pi else None,ddim_steps=12,task="test instruction") as (predict,_):
                    args = shlex.split(launch.call_args.args[0][-1])
                    self.assertEqual(args[args.index("--checkpoint")+1],path)
                    self.assertEqual(args[args.index("--inference-steps")+1],"7" if pi else "12")
                    rgb = np.zeros((480,640,3),np.uint8)
                    obs = dict(dict.fromkeys(transport.JOINTS,0.),top=rgb,wrist=rgb)
                    self.assertEqual(predict((obs,obs),2).shape,(8,6))
                    request = json.loads(proc.stdin.write.call_args.args[0])
                    self.assertEqual(request.get("task"),"test instruction" if pi else None)


if __name__ == "__main__":
    unittest.main()
