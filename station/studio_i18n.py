"""Presentation-only translations. Internal keys, prompts and device data stay unchanged."""
from functools import lru_cache
import re
import tkinter as tk
from tkinter import ttk

from studio_en import TEXT, PATTERNS


LANGUAGES = {"zh": "中文", "en": "English"}
TITLES = {"zh": "SO101实验工作台", "en": "SO101 Workbench"}
_language = "zh"
_HAN = re.compile(r"[\u3400-\u9fff]")


def current_language():
    return _language


def set_language(code):
    global _language
    _language = code if code in LANGUAGES else "zh"


@lru_cache(maxsize=2048)
def _english(source):
    if not source or not _HAN.search(source):
        return source
    core = source.strip()
    if not core:
        return source
    result = TEXT.get(core)
    if result is None:
        # Parameterised notices may contain a path, count or numeric measurement.
        for pattern, replacement in PATTERNS:
            match = pattern.fullmatch(core)
            if match:
                result = match.expand(replacement)
                break
        else:
            result = _parts(core)
    start = len(source) - len(source.lstrip())
    return source[:start] + result + source[start+len(core):]


def _parts(core):
    # Reuse captions in composed UI strings without translating an operator's model name,
    # task, path or notes. Native/library diagnostics that are not known are shown as-is.
    stage = re.fullmatch(r"(\d+)\s+(\S+)\s+(\d+ / \d+)", core)
    if stage:
        return f"{stage[1]}    {_english(stage[2])}     {stage[3]}"
    camera_error = re.fullmatch(r"(顶部|腕部)\s+(拟合 RMS .+)", core)
    if camera_error:
        return f"{TEXT[camera_error[1]]}   {_english(camera_error[2])}"
    saved = re.fullmatch(r"已保存 (.+) 第 (\d+) 张。(.+)", core)
    if saved:
        return f"Saved {_english(saved[1])} #{saved[2]}. {_english(saved[3])}"
    aligned = re.fullmatch(r"(\d+/\d+) 已对齐　先(增大|减小|张开|收拢)主臂(.+?)(?:读数)?　(.+)", core)
    if aligned:
        return f"{aligned[1]} aligned   {_english(aligned[2])} leader {_english(aligned[3]).lower()}   {aligned[4]}"
    if "\n" in core:
        return "\n".join(_english(piece) for piece in core.split("\n"))
    edit = re.fullmatch(r"(主臂串口|从臂串口|主臂设备 ID|从臂设备 ID|顶部相机|腕部相机)　(.*) → (.*)", core)
    if edit:
        before, after = (TEXT[v] if v in ("空", "未检测到", "未选择") else v for v in edit.groups()[1:])
        return f"{TEXT[edit[1]]}    {before} → {after}"
    if core.startswith("相机预览异常，已取消连接。"):
        return TEXT["相机预览异常，已取消连接。"] + " " + _english(core.split("。", 1)[1])
    device = re.fullmatch(r"(主臂|从臂) (COM\d+) 与 (.+) 的舵机 ID、零位和行程一致。", core)
    if device:
        return f"{TEXT[device[1]]} {device[2]} matches {device[3]} in motor IDs, offsets and ranges."
    mismatch = re.fullmatch(r"(主臂|从臂) (COM\d+) 与 (.+) 有 (\d+) 个舵机不符。(.*)", core)
    if mismatch:
        details = mismatch[5].replace("（", " (").replace("）", ")").replace("、", ", ")
        for field in ("零位", "上限", "下限"):
            details = details.replace(field, TEXT[field])
        return (f"{TEXT[mismatch[1]]} {mismatch[2]} differs from {mismatch[3]} "
                f"on {mismatch[4]} motor(s). {details}")
    warning = re.fullmatch(r"(主臂|从臂) (COM\d+) 与 (.+) 的设备校准不一致。", core)
    if warning:
        return f"{TEXT[warning[1]]} {warning[2]} does not match the calibration for {warning[3]}."
    check = re.fullmatch(r"(主臂|从臂) (.+) (核对失败|的校准文件有误)，(.+)", core)
    if check:
        reason = "check failed" if check[3] == "核对失败" else "invalid calibration"
        return f"{TEXT[check[1]]} {check[2]} · {reason}. {_english(check[4])}"
    for separator in (" · ", "　·　", " / "):
        if separator in core:
            return separator.join(_english(piece) for piece in core.split(separator))
    if core.endswith("须为正整数。"):
        return _english(core.removesuffix("须为正整数。")) + " must be a positive integer."
    bounds = re.fullmatch(r"(.+)须在 1–(\d+) 之间。", core)
    if bounds:
        return f"{_english(bounds[1])} must be between 1 and {bounds[2]}."
    for role in ("主臂", "从臂"):
        if core.startswith(role+"　"):
            return TEXT[role] + "    " + TEXT.get(core[len(role)+1:], core[len(role)+1:])
    if "：" in core:
        kind, reason = core.split("：", 1)
        return _english(kind) + " · " + _english(reason)
    return core


def tr(text):
    return _english(text) if _language == "en" and isinstance(text, str) else text


def refresh_text(parent):
    """Repaint in place, retaining unsaved entries, selection, streams and replay position."""
    if isinstance(parent, (_Caption, Choice)):
        parent.relabel()
    for child in parent.winfo_children():
        refresh_text(child)


class _Caption:
    def __init__(self, parent, **kw):
        self.source_text = kw.get("text", "")
        if "text" in kw:
            kw["text"] = tr(self.source_text)
        super().__init__(parent, **kw)

    def configure(self, cnf=None, **kw):
        if "text" in kw:
            self.source_text = kw["text"]
            kw["text"] = tr(self.source_text)
        return super().configure(cnf, **kw)

    config = configure

    def relabel(self):
        super().configure(text=tr(self.source_text))


class Label(_Caption, tk.Label):
    pass


class Button(_Caption, ttk.Button):
    pass


class FlatButton(_Caption, tk.Button):
    pass


class Checkbutton(_Caption, ttk.Checkbutton):
    pass


class Choice(ttk.Combobox):
    """Separate the user's visible labels from the stable StringVar used by the application."""
    def __init__(self, parent, *, values, textvariable=None, formatter=tr, **kw):
        self.raw = textvariable if textvariable is not None else tk.StringVar(parent)
        self.formatter = formatter
        self.keys_in_order = tuple(values)
        super().__init__(parent, **kw)
        self.trace = self.raw.trace_add("write", self._display)
        self.bind("<<ComboboxSelected>>", self._choose)
        self.relabel()

    def _choose(self, event):
        index = self.current()
        if index >= 0:
            self.raw.set(self.keys_in_order[index])

    def _display(self, *_):
        super().set(self.formatter(self.raw.get()))

    def relabel(self):
        super().configure(values=tuple(self.formatter(key) for key in self.keys_in_order))
        self._display()

    def configure(self, cnf=None, **kw):
        if "values" in kw:
            self.keys_in_order = tuple(kw.pop("values"))
            self.relabel()
            if not kw and cnf is None:
                return
        return super().configure(cnf, **kw)

    def set(self, value):
        self.raw.set(value)

    def destroy(self):
        self.raw.trace_remove("write", self.trace)
        super().destroy()


def policy_caption(key, profiles):
    if _language == "zh":
        return key
    if key in profiles:
        profile = profiles[key]
        return ("SSH    " if profile.route else "Local    ") + profile.name
    if "    " in key:
        site, title = key.split("    ", 1)
        return tr(site) + "    " + tr(title)
    return tr(key)
