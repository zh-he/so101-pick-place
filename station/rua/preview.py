"""Pure validation and trajectory preview, shared by the viewer and the motor thread."""

import json
from pathlib import Path

import numpy as np

from .kinematics import eef, plan, require, solve


def preview(snapshot, raw):
    require(isinstance(raw, str) and len(raw) <= 8192, "指令应为短 JSON 文本")
    command = json.loads(raw)
    require(
        isinstance(command, dict) and set(command) == {"obs", "token", "rate", "eef"},
        "需要 obs、token、rate、eef 四项",
    )
    require(
        type(command["obs"]) is int
        and command["obs"] == snapshot["obs"]
        and snapshot["token"]
        and command["token"] == snapshot["token"],
        "这份计划与本次观测不匹配",
    )
    rate = command["rate"]
    rows = command["eef"]
    require(type(rate) in (int, float) and 1 <= rate <= 18, "速度需在 1–18 之间")
    require(
        isinstance(rows, list)
        and 1 <= len(rows) <= 5
        and all(
            isinstance(row, list)
            and len(row) == 6
            and all(type(x) in (int, float) and abs(x) < 1000 for x in row)
            for row in rows
        ),
        "每段需要 1–5 个六维末端目标",
    )
    targets = np.array(rows, float)
    last = np.array(snapshot["last_joints"], float)
    bounds = np.array(snapshot["joint_limits"], float)
    require(
        last.shape == (6,)
        and bounds.shape == (2, 6)
        and np.isfinite(last).all()
        and np.isfinite(bounds).all(),
        "关节状态或行程无效",
    )
    contact = snapshot["state"]["contact_limited"]
    delta = targets[:, 5] - last[-1]
    if contact:
        require(np.min(delta) >= -0.05, "已接触物体，请勿继续闭爪")
    if (contact and np.max(delta) > 0.12) or np.min(delta) < -0.5:
        require(np.max(abs(targets[:, :5] - eef(last)[:5])) < 0.2, "闭爪或释放时请保持末端位置和朝向")
    # Avoid a transient squeeze hidden by an opening waypoint later in the segment.
    require(
        np.all(np.diff(np.r_[last[-1], targets[:, 5]]) >= -0.05)
        or np.all(np.diff(np.r_[last[-1], targets[:, 5]]) <= 0.05),
        "同一段内不能交替开合夹爪",
    )
    return targets, rate, plan(last, targets, bounds, rate)


def read_plan(path):
    with Path(path).open("rb") as stream:
        data = stream.read(8193)
    require(len(data) <= 8192, "计划文件过大")
    return data.decode("utf-8-sig")


def history(path):
    """Read an observation or the original archived session. Strip any live tokens."""
    path = Path(path)
    log = path.parent / "actions.jsonl"
    frames, actions = {}, {}
    limits = None
    if log.is_file():
        with log.open(encoding="utf-8-sig") as stream:
            for line in stream:
                row = json.loads(line)
                if row["kind"] == "start":
                    limits = row["joint_limits"]
                elif row["kind"] == "observe":
                    frames[row["observation"]] = row
                elif row["kind"] == "action":
                    index = row["obs"]
                    actions[index] = json.dumps(
                        dict(obs=index, token="offline", rate=row["rate"], eef=row["eef"])
                    )
    if path.suffix.lower() == ".json":
        frames = {path.stem: json.loads(path.read_text(encoding="utf-8-sig"))}
    require(frames, "未找到观测，请打开 obsNN.json 或包含原始观测的 actions.jsonl")
    result = {}
    for prefix, data in frames.items():
        require(
            prefix.startswith("obs") and prefix[3:].isdigit() and prefix == data["observation"],
            "观测编号无效",
        )
        index = int(prefix[3:])
        data.update(token="offline", obs=index)
        if limits is not None:
            data.setdefault("joint_limits", limits)
        result[prefix] = (data, actions.get(index))
    return result


def historical_preview(data, raw):
    """Older archives kept the previous EEF goal but not its joint-space equivalent."""
    if "last_joints" not in data:
        state = data["state"]
        q = solve(state["joint_deg_and_grip_pct"], state["last_goal_eef"])
        data = dict(data, last_joints=q)
    return preview(data, raw)
