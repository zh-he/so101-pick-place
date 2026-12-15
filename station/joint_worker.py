"""Run one LeRobot 0.7 calibration with explicit, tagged GUI acknowledgements.

The range recorder normally polls a console keyboard. Only this short-lived
child adapts that poll to the same input pipe used for the two CLI prompts.
"""
from datetime import datetime
from pathlib import Path
import builtins
import queue
import shutil
import sys
import threading


def inspect_devices():
    from joint_files import CalibrationMismatch, inspect_arm
    args = sys.argv[2:]
    if len(args) not in (4, 6):
        raise ValueError("核对参数不完整")
    width = len(args) // 2
    for i, role in enumerate(("leader","follower")):
        port, name, *files = args[width*i:width*(i+1)]
        path = Path(files[0]) if files else None
        try:
            inspect_arm(role,port,name,preview=path)
        except CalibrationMismatch as exc:
            print(f"@device {role} mismatch",flush=True)
            print(str(exc),flush=True)
        except Exception as exc:
            print(f"@device {role} error",flush=True)
            print(str(exc),flush=True)
        else:
            print(f"@device {role} match",flush=True)
            print(f"{'主臂' if i==0 else '从臂'} {port} 与 {path or name} 的舵机 ID、零位和行程一致。",flush=True)


def main():
    from lerobot.motors import motors_bus
    from lerobot.scripts import lerobot_calibrate
    from settings import HERE, value

    role = sys.argv[1]
    if role not in {"leader", "follower"}:
        raise ValueError("Unknown device")
    from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
    group = "robots" if role == "follower" else "teleoperators"
    kind = "so101_" + role
    name = value(role + "_id", "follower_v4" if role == "follower" else "leader_v2")
    port = value(role + "_port", "COM5" if role == "follower" else "COM6")
    old = Path(HF_LEROBOT_CALIBRATION) / group / ("so_" + role) / (name + ".json")
    if old.is_file():
        backup = HERE / "calibration_backups" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        backup.mkdir(parents=True)
        shutil.copy2(old, backup / old.name)
        print("备份已有校准文件", backup / old.name, flush=True)
    pending = queue.Queue()

    def read_pipe():
        for line in sys.stdin:
            pending.put(line.strip())
        pending.put("abort")

    threading.Thread(target=read_pipe, daemon=True).start()

    def command(stage, wait=True):
        try:
            value_in = pending.get(block=wait)
        except queue.Empty:
            return None
        if value_in == "abort":
            raise InterruptedError("操作员中止了本次校准，请重新核对校准状态。")
        if not value_in.startswith(stage + "/"):
            raise RuntimeError("Unexpected calibration input")
        return value_in.split("/", 1)[1]

    def prompt(text=""):
        stage = "existing" if "calibration file" in text else "middle"
        print(text, flush=True)
        print("@prompt " + stage, flush=True)
        answer = command(stage)
        if stage == "existing" and answer not in ("keep", "new"):
            raise ValueError("请明确选择是否重新校准")
        if stage == "middle" and answer != "ready":
            raise ValueError("请确认中位")
        return "c" if answer == "new" else ""

    def poll():
        if not poll.requested:
            poll.requested = True
            print("@prompt range", flush=True)
        return command("range", wait=False) == "finish"

    poll.requested = False
    original = motors_bus.SerialMotorsBus.record_ranges_of_motion

    def ranges(bus, motors=None, **kwargs):
        kwargs["display_values"] = False
        return original(bus, motors, **kwargs)

    prefix = "robot" if role == "follower" else "teleop"
    sys.argv = [sys.argv[0], f"--{prefix}.type={kind}", f"--{prefix}.port={port}", f"--{prefix}.id={name}"]
    builtins.input = prompt
    motors_bus.enter_pressed = poll
    motors_bus.SerialMotorsBus.record_ranges_of_motion = ranges
    lerobot_calibrate.main()


if __name__ == "__main__":
    if sys.argv[1:2]==["--inspect"]:
        inspect_devices()
    else:
        main()
