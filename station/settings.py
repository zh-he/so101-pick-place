"""Station-local paths. Never put keys or passwords in station.local.json."""
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROFILE = HERE / "station.local.json"
SETTINGS = json.loads(PROFILE.read_text(encoding="utf-8")) if PROFILE.exists() else {}


def value(name, default=""):
    return os.environ.get("SO101_" + name.upper(), SETTINGS.get(name, default))


def save_values(**values):
    # Device edits must not restore an old SSH route from a long-running UI.
    current = json.loads(PROFILE.read_text(encoding="utf-8")) if PROFILE.exists() else SETTINGS
    merged = {**current, **values}
    tmp = PROFILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(PROFILE)
    SETTINGS.update(values)


def ssh_alias(host):
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.@-]*", host):
        raise ValueError("请使用 SSH 配置中的主机别名。")
    return host


def python_path():
    return value("dp_python", str(Path(sys.executable).with_name("python.exe"))
                 if sys.platform == "win32" else sys.executable)


def local_model(name):
    key = "legacy_model_dir" if name == "so101_dp_100k" else "model_dir"
    base = Path(value(key, str(HERE / "models"))).expanduser()
    return (base / name / "pretrained_model").resolve()
