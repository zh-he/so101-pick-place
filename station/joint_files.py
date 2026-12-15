"""Read-only checks of SO-101 LeRobot calibration files, independent of the bus."""
import json
import re
from pathlib import Path

MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
FIELDS = {"id", "drive_mode", "homing_offset", "range_min", "range_max"}
GROUP = {"leader": "teleoperators", "follower": "robots"}


def calibration_dir(role):
    from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
    return Path(HF_LEROBOT_CALIBRATION) / GROUP[role] / ("so_" + role)


def device_file(role, name):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("设备 ID 无效")
    return calibration_dir(role) / (name + ".json")


def unique_keys(items):
    data = {}
    for key, value in items:
        if key in data:
            raise ValueError("JSON 中有重复字段")
        data[key] = value
    return data


class CalibrationMismatch(RuntimeError):
    """The serial read succeeded but one or more stored offsets or limits differ."""


def inspect_arm(role, port, name, *, preview=None):
    """Explicit bus read. Never call device.connect(), configure(), or write_calibration()."""
    path = device_file(role, name) if preview is None else Path(preview)
    label = "主臂" if role == "leader" else "从臂"
    try:
        expected = check_joint_file(path, role)
    except (OSError,ValueError) as error:
        raise RuntimeError(f"{label} {path.name} 的校准文件有误，{error}") from error
    if preview is not None:
        # A preview may be outside the LeRobot cache and the default JSON may be missing.
        # Read raw calibration registers without loading the active device profile.
        from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus
        motors = {key: Motor(i, "sts3215", MotorNormMode.RANGE_0_100 if key == "gripper"
                             else MotorNormMode.DEGREES) for i,key in enumerate(MOTORS,1)}
        bus = SerialMotorsBus(port=port, motors=motors)
    elif role == "leader":
        from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
        bus = SO101Leader(SO101LeaderConfig(port=port, id=name, use_degrees=True)).bus
    else:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        bus = SO101Follower(SO101FollowerConfig(port=port,id=name,use_degrees=True,
                                                cameras={},disable_torque_on_disconnect=False)).bus
    try:
        bus.connect()
        actual = bus.read_calibration()
        # STS3215 drive_mode is a file-side option, not a readable register.
        fields = {"id":"ID", "homing_offset":"零位", "range_min":"下限", "range_max":"上限"}
        differences = []
        for motor in MOTORS:
            diff = [title for k,title in fields.items()
                    if motor not in actual or getattr(actual[motor], k) != expected[motor][k]]
            if diff:
                differences.append(f"{motor}（{'、'.join(diff)}）")
        if differences:
            raise CalibrationMismatch(f"{label} {port} 与 {path.name} 有 {len(differences)} 个舵机不符。"
                                      + "、".join(differences))
        if preview is None and not bus.is_calibrated:
            raise CalibrationMismatch(f"{label} {port} 与 {name} 的设备校准不一致。")
    except CalibrationMismatch:
        raise
    except Exception as exc:
        raise RuntimeError(f"{label} {port} / {name} 核对失败，{exc}") from exc
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)


def verify_for_collection(config):
    # The upstream interactive recorder can prompt to restore old offsets on mismatch.
    # Reject before it opens the follower or creates any new training samples.
    for role,device in (("leader",config.teleop),("follower",config.robot)):
        inspect_arm(role, device.port, device.id)


def check_joint_file(path, role):
    """Validate local data only. Matching motor names cannot establish physical identity."""
    path = Path(path)
    if path.suffix.lower() != ".json":
        raise ValueError("请选择 JSON 文件")
    if not path.is_file():
        raise ValueError("找不到文件")
    path = path.resolve(strict=True)
    other = {"leader": "follower", "follower": "leader"}[role]
    if (re.match(r"^(?:so(?:101)?[_-])?" + other + r"(?:$|[-_0-9])", path.stem, re.I)
            or any(x.lower() in {"so_" + other, "so101_" + other} for x in path.parts[:-1])):
        raise ValueError("文件名或目录指向" + ("从臂" if other == "follower" else "主臂"))
    with path.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("文件超过 64 KiB，请核对类型")
    try:
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_keys)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("无法解析 UTF-8 JSON") from exc
    if not isinstance(data, dict) or set(data) != set(MOTORS):
        raise ValueError("应包含五个臂关节和一个夹爪")
    for num, name in enumerate(MOTORS, 1):
        motor = data[name]
        if not isinstance(motor, dict) or set(motor) != FIELDS:
            raise ValueError(f"{name} 的校准字段不完整或多余")
        if not all(type(v) is int for v in motor.values()):
            raise ValueError(f"{name} 的校准值必须是整数")
        if motor["id"] != num:
            raise ValueError(f"{name} 的舵机 ID 应为 {num}")
        if motor["drive_mode"] not in (0, 1) or abs(motor["homing_offset"]) > 2047:
            raise ValueError(f"{name} 的方向或零位偏移异常")
        if not 0 <= motor["range_min"] < motor["range_max"] <= 4095:
            raise ValueError(f"{name} 的行程范围异常")
    return data
