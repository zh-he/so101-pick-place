"""Batch and policy editor. Only applying a valid draft changes the workstation."""

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk, messagebox

from policy_options import ACT_MODELS, LANGUAGE, LOCAL_DIRS, Options, default_path, positive, saved_directory
from policy_options import NEW_POLICY, LOCAL_RUN, SSH_RUN, FAMILIES, Policy, Route, engine, family
from so101_dp60k import WORKER_ENDPOINTS, COTRAIN, remote_host, execution_limit
from remote_browser import RemoteBrowser
from act_ensemble import DEFAULT_INTERVAL
from studio_i18n import Button, Label, Checkbutton, tr, Choice, policy_caption
from studio_theme import FONT, WHITE, INK, MUTED, LINE, icon

CUSTOM = "自定义远程服务"


def edit_settings(
    parent,
    is_eval,
    target,
    remote,
    on_apply,
    profiles,
    current_options,
    *,
    edit_path=False,
    collection_dir=None,
    policies=None,
    active=None,
    create=False,
):
    from so101_policy_sr import SEMANTICS
    from workbench import MODES

    win = tk.Toplevel(parent, bg=WHITE)
    win.withdraw()
    win.title(tr("推理设置" if is_eval else "批次设置"))
    win.transient(parent)
    compact = win.winfo_screenheight() < 855
    pane = tk.Frame(win, bg=WHITE, padx=24, pady=8 if compact else 17)
    pane.pack(fill="both", expand=True)

    def label(group, text, size=10, color=INK, bold=False, **kw):
        return Label(
            group,
            text=text,
            font=(FONT, size, "bold" if bold else "normal"),
            fg=color,
            bg=WHITE,
            anchor="w",
            justify="left",
            bd=0,
            **kw,
        )

    def entry(group, title, var, width=18):
        label(group, title).pack(fill="x")
        field = ttk.Entry(group, textvariable=var, width=width, font=(FONT, 10))
        field.pack(fill="x", pady=(5, 0))
        return field

    def row(group):
        frame = tk.Frame(group, bg=WHITE)
        frame.pack(fill="x", pady=(0, 5 if compact else 12))
        return frame

    top = row(pane)
    label(top, win.title(), 16, bold=True).pack(side="left")
    count = tk.StringVar(win, value=str(target))
    content = tk.Frame(pane, bg=WHITE)
    content.pack(fill="x")
    group = row(content)
    if is_eval:
        policies = policies or {}
        current = (
            active.label if active else next((k for k, v in MODES.items() if tuple(remote[:2]) == v), CUSTOM)
        )
        preset = tk.StringVar(win, value=NEW_POLICY if create else current)
        model_box = tk.Frame(group, bg=WHITE)
        model_box.pack(side="left", fill="x", expand=True, padx=(0, 16))
        label(model_box, "策略配置").pack(anchor="w")
        selector = Choice(
            model_box, formatter=lambda key: policy_caption(key, policies),
            state="readonly",
            textvariable=preset,
            values=(NEW_POLICY, *policies, *MODES, CUSTOM),
            font=(FONT, 10),
            width=35,
        )
        selector.pack(fill="x", pady=(5, 0))
    target_box = tk.Frame(group, bg=WHITE)
    target_box.pack(side="left", fill="x", expand=not is_eval)
    target_field = entry(target_box, "测试轮数" if is_eval else "目标条数", count, 12 if is_eval else 30)
    if is_eval:
        path = tk.StringVar(win)
        remember = tk.BooleanVar(win)
        steps = tk.StringVar(win)
        samples = tk.StringVar(win)
        task = tk.StringVar(win)
        rtc = tk.BooleanVar(win)
        ensemble = tk.BooleanVar(win)
        plain_steps = tk.StringVar(win)
        assisted = tk.BooleanVar(win)
        identity = tk.Frame(content, bg=WHITE)
        name, location, kind = (tk.StringVar(win) for _ in range(3))
        host, python, via, pythonpath = (tk.StringVar(win) for _ in range(4))
        details = tk.BooleanVar(win)
        line = row(identity)

        def cell(line, pad=0):
            box = tk.Frame(line, bg=WHITE)
            box.pack(side="left", fill="x", expand=True, padx=(pad, 0))
            return box

        name_field = entry(cell(line), "策略别名", name, 17)

        def combo(title, var, choices, width):
            box = cell(line, 12)
            label(box, title).pack(fill="x")
            cb = Choice(
                box, textvariable=var, values=choices, state="readonly", font=(FONT, 10), width=width
            )
            cb.pack(fill="x", pady=(5, 0))
            return cb

        run_box = combo("运行位置", location, (LOCAL_RUN, SSH_RUN), 12)
        kind_box = combo("模型类型", kind, FAMILIES, 16)
        ssh = tk.Frame(identity, bg=WHITE)
        line = host_row = row(ssh)
        entry(cell(line), "SSH 主机别名", host, 14)
        entry(cell(line, 12), "远程 Python", python, 24)
        extra = tk.Frame(ssh, bg=WHITE)
        line = row(extra)
        entry(cell(line), "跳板机（可选）", via, 14)
        entry(cell(line, 12), "PYTHONPATH（可选）", pythonpath, 25)

        def more():
            if details.get():
                extra.pack(fill="x")
            else:
                extra.pack_forget()
            place()

        Checkbutton(host_row, text="高级", variable=details, command=more).pack(
            side="left", padx=(8, 0), anchor="s"
        )

        def named():
            return preset.get() == NEW_POLICY or preset.get() in policies

        def route():
            if location.get() == SSH_RUN:
                return Route(*(var.get().strip() for var in (host, python, via, pythonpath))).checked()

        def model_key():
            return engine(kind.get(), location.get() == LOCAL_RUN) if named() else MODES[preset.get()][1]

        advanced = tk.Frame(content, bg=WHITE)
        custom = tk.Frame(content, bg=WHITE)
        custom_values = []
        initial = remote if current == CUSTOM else ("tcp/127.0.0.1:7447", "so101-pick-place", SEMANTICS)
        for title, default in zip(("GPU 服务地址", "部署名", "动作语义"), initial):
            var = tk.StringVar(win, value=default)
            entry(row(custom), title, var)
            custom_values.append(var)
        label(custom, "模型路径及采样参数由服务端管理。", 9, MUTED).pack(anchor="w", pady=(0, 8))

        paths = row(advanced)
        path_title = label(paths, "模型目录")
        path_title.pack(fill="x")
        bar = tk.Frame(paths, bg=WHITE)
        bar.pack(fill="x", pady=(5, 0))
        folder = ttk.Entry(bar, textvariable=path, font=("Segoe UI", 10), width=30)
        folder.pack(side="left", fill="x", expand=True)

        def chosen_path(chosen):
            if chosen:
                path.set(chosen)
                folder.xview_moveto(1)
                error.configure(text="")

        def browse():
            model = model_key()
            if location.get() == SSH_RUN if named() else model not in LOCAL_DIRS:
                try:
                    RemoteBrowser(win, model, path.get(), chosen_path, route=route() if named() else None)
                except ValueError as exc:
                    error.configure(text=str(exc))
                    place()
                return
            start = Path(path.get().strip()).expanduser()
            chosen = filedialog.askdirectory(
                parent=win,
                title=tr("选择模型目录或其上一级目录"),
                initialdir=str(start if start.is_dir() else Path.home()),
                mustexist=True,
            )
            chosen_path(chosen)

        browse_btn = Button(
            bar, text="  浏览", image=icon(bar, "folder", INK, 16), compound="left", command=browse
        )
        browse_btn.pack(side="right", padx=(8, 0))
        path_note = label(paths, "", 9, MUTED)
        path_note.pack(fill="x", pady=(4, 0))
        tk.Frame(advanced, bg=LINE, height=1).pack(fill="x", pady=(0, 12))
        params = row(advanced)
        exec_box = tk.Frame(params, bg=WHITE)
        exec_box.pack(side="left", fill="x", expand=True)
        step_label = label(exec_box, "")
        step_label.pack(fill="x")
        step_entry = ttk.Entry(exec_box, textvariable=steps, width=14, font=(FONT, 10))
        step_entry.pack(fill="x", pady=(5, 0))
        sample_box = tk.Frame(params, bg=WHITE)
        sample_label = label(sample_box, "")
        sample_label.pack(fill="x")
        sample_entry = ttk.Entry(sample_box, textvariable=samples, width=14, font=(FONT, 10))
        sample_entry.pack(fill="x", pady=(5, 0))
        prompt = tk.Frame(advanced, bg=WHITE)
        entry(prompt, "任务指令", task, 42)
        toggle = Checkbutton(advanced, text="RTC　执行时提前预测下一段动作", variable=rtc)

        def act_label():
            step_label.configure(
                text="重算间隔（步）  ·  须小于预测长度，建议 10 步"
                if ensemble.get()
                else "每次执行步数  ·  1–100，且不超过模型预测长度"
            )

        def change_ensemble():
            if ensemble.get():
                plain_steps.set(steps.get())
                steps.set(str(DEFAULT_INTERVAL))
            else:
                steps.set(plain_steps.get())
            act_label()

        blend = Checkbutton(
            advanced,
            text="时间集成　融合多次预测中对应同一时刻的动作",
            variable=ensemble,
            command=change_ensemble,
        )
        Checkbutton(pane, text="辅助起步　先执行示范中的起步动作，再交给策略", variable=assisted).pack(
            anchor="w"
        )
    else:
        from record_so101 import DATASETS

        path = tk.StringVar(win, value=str(collection_dir or DATASETS))
        paths = row(content)
        label(paths, "示范保存目录").pack(fill="x")
        bar = tk.Frame(paths, bg=WHITE)
        bar.pack(fill="x", pady=(5, 0))
        folder = ttk.Entry(bar, textvariable=path, font=("Segoe UI", 10), width=44)
        folder.pack(side="left", fill="x", expand=True)

        def set_directory(directory):
            path.set(str(directory))
            folder.xview_moveto(1)
            error.configure(text="")

        def browse():
            start = Path(path.get().strip())
            if not start.is_dir():
                start = start.parent if start.parent.is_dir() else Path.home()
            chosen = filedialog.askdirectory(
                parent=win, title=tr("选择示范保存目录"), initialdir=str(start), mustexist=True
            )
            if chosen:
                set_directory(Path(chosen))

        Button(
            bar, text="  浏览", image=icon(bar, "folder", INK, 16), compound="left", command=browse
        ).pack(side="right", padx=(8, 0))
        Button(
            top, text="恢复默认目录", style="Link.TButton", command=lambda: set_directory(DATASETS)
        ).pack(side="right")
        label(paths, "每批自动新建带时间戳的子目录。应用后记住此位置。", 9, MUTED).pack(fill="x", pady=(6, 0))
    error = label(pane, "", 9, "#B63841", wraplength=500)
    error.pack(fill="x", pady=(4, 4))
    footer = tk.Frame(pane, bg=WHITE)
    footer.pack(fill="x")

    def place():
        win.update_idletasks()
        width = max(572, win.winfo_reqwidth())
        height = win.winfo_reqheight()
        x = max(
            0,
            min(
                parent.winfo_rootx() + (parent.winfo_width() - width) // 2,
                win.winfo_screenwidth() - width - 15,
            ),
        )
        y = max(
            0,
            min(
                parent.winfo_rooty() + (parent.winfo_height() - height) // 2,
                win.winfo_screenheight() - height - 70,
            ),
        )
        win.geometry(f"{width}x{height}+{x}+{y}")

    def show_options(event=None, *, reset=False, draft=None):
        identity.pack_forget()
        copy_btn.pack_forget()
        delete_btn.pack_forget()
        remember_btn.pack_forget()
        reset_btn.pack_forget()
        error.configure(text="")
        advanced.pack_forget()
        custom.pack_forget()
        if preset.get() == CUSTOM:
            custom.pack(fill="x")
            assisted.set(current_options.assisted if current == CUSTOM else False)
            reset_btn.pack_forget()
            remember_btn.pack_forget()
        else:
            if named():
                profile = draft or policies.get(preset.get())
                if profile:
                    name.set(profile.name)
                    kind.set(profile.kind)
                    location.set(SSH_RUN if profile.route else LOCAL_RUN)
                    opt = profile.options
                else:
                    name.set("")
                    kind.set("DP")
                    location.set(LOCAL_RUN)
                    opt = Options.defaults(engine("DP", True), reset=True)
                r = profile.route if profile and profile.route else Route("")
                for var, val in zip((host, python, via, pythonpath), (r.host, r.python, r.via, r.pythonpath)):
                    var.set(val)
                details.set(bool(r.via or r.pythonpath))
                more()
                if preset.get() in policies:
                    delete_btn.pack(side="right")
                    copy_btn.pack(side="right")
                identity.pack(fill="x")
                path.set(opt.checkpoint)
            else:
                reset_btn.pack(side="right")
                copy_btn.pack(side="right")
                model = model_key()
                opt = profiles.get(model, Options.defaults(model))
                if reset:
                    opt = Options.defaults(model, reset=True)
                elif current == preset.get():
                    opt = current_options
                remember.set(not reset and bool(saved_directory(model)))
                remember_btn.pack(side="left")
                path.set(opt.checkpoint or default_path(model))
            model = model_key()
            steps.set(str(opt.steps))
            samples.set(str(opt.samples or ""))
            task.set(opt.task)
            rtc.set(opt.rtc)
            act = model in ACT_MODELS
            ensemble.set(act and opt.ensemble)
            plain_steps.set(str(Options.defaults(model, reset=True).steps if opt.ensemble else opt.steps))
            assisted.set(opt.assisted)
            advanced.pack(fill="x")
            render_fields()
        place()
        folder.xview_moveto(1)

    def render_fields(event=None):
        model = model_key()
        local = location.get() == LOCAL_RUN if named() else model in LOCAL_DIRS
        pi, act = model in LANGUAGE, model in ACT_MODELS
        if named():
            if local:
                ssh.pack_forget()
            else:
                ssh.pack(fill="x")
        if event is not None:
            error.configure(text="")
            if event.widget is run_box:
                path.set("")
            else:
                defaults = Options.defaults(model, reset=True)
                samples.set(str(defaults.samples or ""))
                rtc.set(defaults.rtc)
                steps.set(str(defaults.steps))
                plain_steps.set(steps.get())
            ensemble.set(False)
        path_title.configure(
            text="本机模型目录"
            if local
            else "远程模型目录"
            if named()
            else "远程模型目录    ·    " + remote_host(model == COTRAIN)
        )
        path_note.configure(
            text="选择含 config.json 和权重的 pretrained_model 目录，或它的上一级。"
            if local
            else "可直接粘贴服务器路径，或通过 SSH 浏览。仅浏览目录不会加载模型。"
        )
        browse_btn.configure(text="  浏览" if local else "  浏览远程")
        limit = execution_limit(act=act, pi05=pi)
        step_label.configure(text=f"每次执行步数  ·  1–{limit}")
        sample_box.pack_forget()
        toggle.pack_forget()
        blend.pack_forget()
        prompt.pack_forget()
        if act:
            act_label()
            if local:
                blend.pack(anchor="w")
        else:
            sample_label.configure(text=("Flow" if pi else "DDIM") + " 采样步数  ·  1–100")
            sample_box.pack(side="left", fill="x", expand=True, padx=(16, 0))
            if pi:
                prompt.pack(fill="x", pady=(0, 10))
            toggle.pack(anchor="w")
        place()

    def draft_options():
        return Options(
            path.get(), steps.get(), rtc.get(), samples.get(), task.get(), assisted.get(), ensemble.get()
        )

    def copy_policy():
        model = model_key()
        if named():
            server = (
                Route(*(v.get().strip() for v in (host, python, via, pythonpath)))
                if location.get() == SSH_RUN
                else None
            )
        else:
            server = None if model in LOCAL_DIRS else Route.default(model == COTRAIN)
        draft = Policy("", family(model), draft_options(), server)
        preset.set(NEW_POLICY)
        show_options(draft=draft)
        name_field.focus_set()

    def remove_policy():
        profile = policies[preset.get()]
        if messagebox.askyesno(tr("移除策略"), tr(f"从工作台移除「{profile.name}」？模型文件将保留。"), parent=win):
            try:
                on_apply(target, None, None, old_profile=profile)
            except (OSError, ValueError, RuntimeError) as exc:
                error.configure(text=str(exc))
                place()
                return
            win.destroy()

    def apply():
        try:
            total = positive(count.get(), "目标条数")
            if not is_eval:
                values, opt = [path.get().strip()], current_options
            elif named():
                profile = Policy(name.get(), kind.get(), draft_options(), route()).checked()
                if profile.label in MODES:
                    raise ValueError("别名和内置预设重名，请换一个名字。")
                on_apply(
                    total,
                    [profile.endpoint, profile.model, SEMANTICS],
                    profile.options,
                    profile=profile,
                    old_profile=policies.get(preset.get()),
                )
                win.destroy()
                return
            elif preset.get() == CUSTOM:
                values = [v.get().strip() for v in custom_values]
                if not all(values) or values[0] in WORKER_ENDPOINTS:
                    raise ValueError("请填写独立的服务地址、部署名和动作语义。")
                opt = Options(assisted=assisted.get())
            else:
                endpoint, model = MODES[preset.get()]
                values = [endpoint, model, SEMANTICS]
                opt = draft_options().checked(model)
            on_apply(total, values, opt, is_eval and preset.get() != CUSTOM and remember.get())
        except (ValueError, OSError, RuntimeError) as exc:
            error.configure(text=str(exc))
            place()
            return
        win.destroy()

    if is_eval:
        reset_btn = Button(
            top, text="恢复预设", style="Link.TButton", command=lambda: show_options(reset=True)
        )
        copy_btn = Button(top, text="复制为新策略", style="Link.TButton", command=copy_policy)
        delete_btn = Button(top, text="移除", style="Link.TButton", command=remove_policy)
        selector.bind("<<ComboboxSelected>>", show_options, add="+")
        for cb in (kind_box, run_box):
            cb.bind("<<ComboboxSelected>>", render_fields, add="+")
        win.inference_entries = (target_field, folder, step_entry, sample_entry)
        win.fields = dict(
            preset=selector,
            name=name_field,
            kind=kind_box,
            location=run_box,
            host=host,
            python=python,
            via=via,
            pythonpath=pythonpath,
            path=path,
            steps=steps,
            samples=samples,
            rtc=rtc,
        )
        remember_btn = Checkbutton(footer, text="记住此预设的目录", variable=remember)
    Button(footer, text="应用设置", style="Primary.TButton", command=apply).pack(side="right")
    Button(footer, text="取消", command=win.destroy).pack(side="right", padx=8)
    win.bind("<Escape>", lambda _: win.destroy())
    if is_eval:
        show_options()
    else:
        place()
    win.resizable(False, False)
    win.deiconify()
    win.grab_set()
    if is_eval and edit_path and current != CUSTOM:
        folder.focus_set()
        folder.selection_range(0, tk.END)
        win.after_idle(browse)
    elif not is_eval:
        folder.xview_moveto(1)
        target_field.focus_set()
        target_field.selection_range(0, tk.END)
    return win
