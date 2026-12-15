"""User-selected inference options, independent of Tk and robot connections."""

from dataclasses import dataclass, asdict
import json
from functools import lru_cache
from pathlib import Path
from act_ensemble import ensemble_window
from so101_dp60k import Route, LOCAL_ENDPOINT

from settings import local_model, value, save_values
from so101_dp60k import (
    ACT,
    ACT60,
    ACT_MODELS,
    TRIM,
    LOCAL,
    LOCAL8,
    FAST,
    PI05,
    COTRAIN,
    PI05_TASK,
    JOINTS,
    remote_host,
    execution_limit,
)

LOCAL_DIRS = {
    ACT: "act_trimstart_100k",
    ACT60: "act_trimstart_60k",
    TRIM: "dp_trimstart_100k",
    LOCAL: "so101_dp_100k",
    LOCAL8: "so101_dp_100k",
}
REMOTE_DIRS = {
    PI05: ("pi05_checkpoint", "~/so101-models/pi05-10k"),
    COTRAIN: ("cotrain_checkpoint", "~/so101-models/pi05-cotrain-20k"),
    FAST: ("dp_checkpoint", "~/so101-models/dp-60k"),
}
LANGUAGE = (PI05, COTRAIN)


@lru_cache(maxsize=None)
def default_path(model):
    if model in LOCAL_DIRS:
        return str(local_model(LOCAL_DIRS[model]))
    return value(*REMOTE_DIRS[model])


def saved_directory(model):
    record = value("policy_directories", {}).get(model, {})
    host = "" if model in LOCAL_DIRS else remote_host(model == COTRAIN)
    return record.get("path", "") if record.get("host") == host else ""


def remember_directory(model, path):
    directories = dict(value("policy_directories", {}))
    if path:
        host = "" if model in LOCAL_DIRS else remote_host(model == COTRAIN)
        directories[model] = dict(path=path, host=host)
    else:
        directories.pop(model, None)
    if directories != value("policy_directories", {}):
        save_values(policy_directories=directories)


def remote_directory(path):
    path = path.strip()
    if path == "~":
        return "~/"
    if not path.startswith(("/", "~/")) or "\\" in path or any(ord(c) < 32 for c in path):
        raise ValueError("请输入远端目录，例如 /data/models/run1 或 ~/models/run1。")
    return path


def positive(raw, name, limit=None):
    text = str(raw).strip()
    if not text.isascii() or not text.isdecimal() or len(text) > 9 or int(text) < 1:
        raise ValueError(f"{name}须为正整数。")
    if limit and int(text) > limit:
        raise ValueError(f"{name}须在 1–{limit} 之间。")
    return int(text)


def local_checkpoint(path, model, steps, samples, ensemble=False):
    folder = Path(path).expanduser().resolve()
    if not (folder / "config.json").is_file() and (folder / "pretrained_model").is_dir():
        folder = folder / "pretrained_model"
    for file in ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
        if not (folder / file).is_file():
            raise ValueError(f"所选目录缺少 {file}，请选择完整的 pretrained_model 文件夹。")
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        act = model in ACT_MODELS
        pi = model in LANGUAGE
        if config["type"] != ("pi05" if pi else "act" if act else "diffusion"):
            raise ValueError("权重类型与所选策略不匹配，请核对模型类型。")
        if pi:
            if (
                not (folder / "tokenizer").is_dir()
                or config["n_obs_steps"] != 1
                or config.get("use_relative_actions")
                or config["action_feature_names"] != list(JOINTS)
            ):
                raise ValueError("需要带 tokenizer 的 SO-101 六维绝对动作 π₀.₅ 模型。")
            positive(steps, "每次执行步数", config["chunk_size"])
            return str(folder)
        inputs = {k: v["shape"] for k, v in config["input_features"].items()}
        expected = {
            "observation.state": [6],
            "observation.images.top": [3, 480, 640],
            "observation.images.wrist": [3, 480, 640],
        }
        if (
            inputs != expected
            or config["output_features"]["action"]["shape"] != [6]
            or config["n_obs_steps"] != (1 if act else 2)
            or config.get("use_relative_actions")
            or (config.get("action_feature_names") and config["action_feature_names"] != list(JOINTS))
        ):
            raise ValueError("模型需要匹配 SO-101 双相机、六维状态和六维绝对关节动作。")
        if act:
            horizon = positive(config["chunk_size"], "ACT 预测步数")
            positive(steps, "每次执行步数", horizon)
            if ensemble:
                ensemble_window(horizon, steps)
        else:
            if config["resize_shape"] != [240, 320] or max(8, steps) > config["horizon"] - 1:
                raise ValueError("DP 的图像缩放或可执行窗口与当前设置不匹配。")
            positive(samples, "DDIM 采样步数", config["num_train_timesteps"])
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as error:
        raise ValueError("config.json 格式错误或缺少模型参数。") from error
    return str(folder)


@dataclass(frozen=True)
class Options:
    checkpoint: str = ""
    steps: int = 15
    rtc: bool = False
    samples: int | None = None
    task: str = PI05_TASK
    assisted: bool = False
    ensemble: bool = False

    @classmethod
    def defaults(cls, model, *, reset=False):
        return cls(
            checkpoint="" if reset else saved_directory(model),
            rtc=model not in ACT_MODELS,
            samples=None
            if model in ACT_MODELS
            else 10
            if model in LANGUAGE
            else 8
            if model == LOCAL8
            else 16,
        )

    def checked(self, model, *, local=None):
        pi = model in LANGUAGE
        act = model in ACT_MODELS
        steps = positive(self.steps, "每次执行步数", execution_limit(act=act, pi05=pi))
        if act and self.rtc:
            raise ValueError("ACT 不支持 RTC。")
        if self.ensemble and not act:
            raise ValueError("时间集成仅适用于 ACT。")
        samples = None if act else positive(self.samples, "采样步数", 100)
        path = self.checkpoint.strip()
        if not path or any(ord(c) < 32 for c in path):
            raise ValueError("请指定有效的模型目录。")
        if local is None:
            local = model in LOCAL_DIRS
        if not local and self.ensemble:
            raise ValueError("时间集成目前仅适用于本机 ACT。")
        if local:
            path = local_checkpoint(path, model, steps, samples, self.ensemble)
        else:
            path = remote_directory(path)
        prompt = self.task.strip() if pi else PI05_TASK
        if not prompt or "\0" in prompt:
            raise ValueError("请填写 π₀.₅ 的任务指令。")
        return Options(path, steps, self.rtc, samples, prompt, self.assisted, self.ensemble)


NEW_POLICY = "＋ 新建策略…"
LOCAL_RUN = "本机"
SSH_RUN = "远程 SSH"
FAMILIES = ("ACT", "DP", "π₀.₅", "π₀.₅ 联合训练")


def family(model):
    return FAMILIES[3 if model == COTRAIN else 2 if model == PI05 else 0 if model in ACT_MODELS else 1]


def engine(kind, local):
    return dict(zip(FAMILIES, (ACT, LOCAL if local else FAST, PI05, COTRAIN)))[kind]


@dataclass(frozen=True)
class Policy:
    name: str
    kind: str
    options: Options
    route: Route | None = None

    @property
    def endpoint(self):
        return "ssh://" + self.route.host if self.route else LOCAL_ENDPOINT

    @property
    def model(self):
        return engine(self.kind, self.route is None)

    @property
    def label(self):
        return ("远程" if self.route else "本机") + "    " + self.name

    def checked(self, *, files=True):
        if not self.name.strip() or len(self.name) > 32 or any(ord(c) < 32 for c in self.name):
            raise ValueError("请填写 1–32 字的策略别名。")
        if self.kind not in FAMILIES or not self.options.checkpoint.strip():
            raise ValueError("请选择模型类型并填写模型目录。")
        if self.route:
            self.route.checked()
        options = self.options.checked(self.model, local=self.route is None) if files else self.options
        return Policy(self.name.strip(), self.kind, options, self.route)


def load_policies():
    result = {}
    for name, data in value("policy_profiles", {}).items():
        try:
            route = Route(**data["route"]) if data.get("route") else None
            profile = Policy(name, data["kind"], Options(**data["options"]), route).checked(files=False)
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
        result[profile.label] = profile
    return result


def update_policy(old, new):
    records = dict(value("policy_profiles", {}))
    if old:
        records.pop(old.name, None)
    if new:
        if any(k.casefold() == new.name.casefold() for k in records):
            raise ValueError("该别名已存在，请换一个名字。")
        data = asdict(new)
        records[data.pop("name")] = data
    save_values(policy_profiles=records)
    return load_policies()
