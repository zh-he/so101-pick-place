"""SO-101 dual-camera inference over SSH. Offline check by default."""
import argparse
import os
import base64
from contextlib import contextmanager
import io
import json
from pathlib import Path
import queue
import shlex
import subprocess
import sys
import threading
import time
from fractions import Fraction
from multiprocessing.shared_memory import SharedMemory

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE / "so101_pick_place_top_wrist_clean50"
JOINTS = ("shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos")
from settings import python_path, ssh_alias, value

HOST = value("ssh_host", "so101-gpu")
COTRAIN = "pi05-R2S2R-20k"
ACT = "ACT-trim-100k"
TRIM = "DP-trim-100k-DDIM16"
SSH_ENDPOINT = "ssh://" + HOST
FAST = "SO101-DP-60k-DDIM16"
ORIGINAL = "SO101-DP-60k-DDPM100"
LOCAL_ENDPOINT = "local://cuda"
LOCAL = "SO101-DP-100k-4060-DDIM16"
LOCAL8 = "SO101-DP-100k-4060-DDIM8"
PI05 = "SO101-PI05-10k-4090"
PI05_TASK = "pick up the object and put it in the storage box"
IMAGE_SHAPE = (2, 2, 480, 640, 3)


def encode(obs, fast=False):
    packet = {"state": [float(obs[j]) for j in JOINTS]}
    for cam in ("top", "wrist"):
        img = Image.fromarray(obs[cam])
        if img.size != (640, 480):
            raise ValueError(f"{cam} 图像尺寸错误：{img.size}")
        if fast:
            img = img.resize((320, 240), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=84 if fast else 90)
        packet[cam] = base64.b64encode(buf.getvalue()).decode("ascii")
    return packet


def recorded_pair():
    import av
    import pyarrow.parquet as pq
    states = pq.read_table(next((DATA / "data").rglob("*.parquet")), columns=["observation.state"])
    frames = [dict(zip(JOINTS, states["observation.state"][i].as_py())) for i in range(2)]
    for cam in ("top", "wrist"):
        with av.open(str(next((DATA / "videos" / ("observation.images." + cam)).rglob("*.mp4")))) as clip:
            for obs, frame in zip(frames, clip.decode(video=0)):
                obs[cam] = frame.to_ndarray(format="rgb24")
    return frames


def encode_fast_pair(pair):
    """One independently decodable two-frame clip; top camera occupies the upper half."""
    import av
    encoder = av.CodecContext.create("libx264", "w")
    encoder.width, encoder.height = 320, 480
    encoder.pix_fmt = "yuv420p"
    encoder.time_base = Fraction(1, 30)
    encoder.thread_count = 1
    encoder.options = {"preset": "veryfast", "tune": "zerolatency", "crf": "18", "bf": "0"}
    packets = []
    states = []
    for i, obs in enumerate(pair):
        views = []
        for cam in ("top", "wrist"):
            image = Image.fromarray(obs[cam])
            if image.size != (640, 480):
                raise ValueError(f"{cam} 图像尺寸错误：{image.size}")
            views.append(np.asarray(image.resize((320, 240), Image.Resampling.BILINEAR)))
        frame = av.VideoFrame.from_ndarray(np.concatenate(views, axis=0), format="rgb24")
        frame.pts = i
        packets.extend(encoder.encode(frame))
        states.append([float(obs[j]) for j in JOINTS])
    packets.extend(encoder.encode(None))
    return {"clip": base64.b64encode(b"".join(bytes(p) for p in packets)).decode("ascii"), "states": states}


@contextmanager
def connect_policy(fast, stopped=lambda: False, *, local=False, ddim_steps=16, rtc=False, output_steps=8, pi05=False, act=False, trim=False, cotrain=False):
    limit = 50 if pi05 else 15
    if type(output_steps) is not int or not 1 <= output_steps <= limit:
        raise ValueError(f"有效动作数须在 1–{limit} 之间")
    if (pi05 and local) or (act and (not local or rtc or trim)) or (trim and not local) or (cotrain and not pi05):
        raise ValueError("策略、推理位置或 RTC 配置不匹配。")
    if not local:
        script = "cotrain_worker.py" if cotrain else "pi05_worker.py" if pi05 else "dp60k_worker.py"
        payload = base64.b64encode((HERE / script).read_bytes()).decode("ascii")
        code = f"import base64;exec(base64.b64decode('{payload}'))"
        host = ssh_alias(value("cotrain_host", HOST) if cotrain else HOST)
        python = value("remote_python", "python3")
        env = ["env", "HF_HUB_OFFLINE=1", "TOKENIZERS_PARALLELISM=false"]
        if cotrain:
            python = value("cotrain_python", python)
            if value("cotrain_pythonpath"):
                env.append("PYTHONPATH=" + value("cotrain_pythonpath"))
        cmd = [*env, python, "-u", "-c", code, "--output-steps", str(output_steps)]
        if cotrain:
            cmd += ["--checkpoint", value("cotrain_checkpoint", "~/so101-models/pi05-cotrain-20k")]
        elif pi05 and value("pi05_checkpoint"):
            cmd += ["--checkpoint", value("pi05_checkpoint")]
        if fast and not pi05:
            cmd.append("--fast")
        if rtc:
            cmd.append("--rtc")
        opts = ["-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]
        args = ["ssh", *opts, host, shlex.join(cmd)]
        if cotrain and value("cotrain_via"):
            args = ["ssh", *opts, ssh_alias(value("cotrain_via")), shlex.join(args)]
    shared = None
    if local:
        python = python_path()
        shared = SharedMemory(create=True, size=int(np.prod(IMAGE_SHAPE)))
        frames = np.ndarray(IMAGE_SHAPE, dtype=np.uint8, buffer=shared.buf)
        args = [str(python), "-u", str(HERE / ("act_worker.py" if act else "dp60k_worker.py")), "--fast", "--shared", shared.name]
        args.extend(["--output-steps", str(output_steps)])
        if trim:
            args.append("--trim")
        if ddim_steps == 8:
            args.append("--ddim8")
        if rtc:
            args.append("--rtc")
    try:
        proc = subprocess.Popen(args,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr, text=True,
                            encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except BaseException:
        if shared is not None:
            shared.close()
        raise
    messages = queue.Queue()
    def reader():
        try:
            for line in proc.stdout:
                if line.startswith("{"):
                    messages.put(json.loads(line))
                else:
                    print(line.rstrip())
        finally:
            messages.put(None)
    threading.Thread(target=reader, daemon=True).start()
    def receive(timeout):
        until = time.monotonic() + timeout
        while True:
            if stopped():
                raise InterruptedError("已结束本批")
            try:
                msg = messages.get(timeout=.1)
                break
            except queue.Empty:
                if time.monotonic() >= until:
                    raise TimeoutError("模型推理响应超时。")
        if msg is None:
            raise RuntimeError("推理进程已退出，请检查连接、环境和权重目录。")
        return msg
    sequence = 0
    def predict(pair, timeout, prefix=()):
        nonlocal sequence
        sequence += 1
        if len(pair) != 2 or not all(np.isfinite([obs[k] for k in JOINTS]).all() for obs in pair):
            raise ValueError("观测帧或关节状态无效。")
        if local:
            for i, obs in enumerate(pair):
                for j, cam in enumerate(("top","wrist")):
                    if obs[cam].shape != IMAGE_SHAPE[2:] or obs[cam].dtype != np.uint8:
                        raise ValueError(f"{cam} 图像规格错误")
                    frames[i,j] = obs[cam]
            payload = {"states": [[float(obs[k]) for k in JOINTS] for obs in pair]}
        elif pi05:
            payload = {"observation": encode(pair[-1]), "task": PI05_TASK}
        else:
            payload = encode_fast_pair(pair) if fast else {"pair": [encode(obs) for obs in pair]}
        proc.stdin.write(json.dumps({"id": sequence, "prefix": list(prefix), **payload}) + "\n")
        proc.stdin.flush()
        reply = receive(timeout)
        if reply.get("id") != sequence:
            raise RuntimeError("预测动作与当前观测不匹配。")
        result = np.asarray(reply["actions"], dtype=float)
        if result.shape != (output_steps, 6) or not np.isfinite(result).all():
            raise ValueError("模型返回了无效动作。")
        # Guided flow uses soft constraints. The executor skips the overlap and
        # sends only the new suffix after the committed commands have finished.
        if pi05 and rtc and reply.get("guided_prefix_steps") != len(prefix):
            raise ValueError("π₀.₅ RTC 未确认本次交接的动作数。")
        if not pi05 and len(prefix) and not np.allclose(result[:len(prefix)], prefix, atol=.01, rtol=0):
            raise ValueError("RTC 返回的动作前缀不一致。")
        return result
    try:
        info = receive(180)
        if not info.get("ready") or bool(info.get("rtc")) != rtc:
            raise RuntimeError("推理服务未就绪")
        yield predict, info
    finally:
        try:
            proc.stdin.close()
            proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
            proc.wait()
        proc.stdout.close()
        if shared is not None:
            shared.close()


def run(live):
    with connect_policy(False) as (predict, _):
        demo = recorded_pair()
        predict(demo, 45)
        start = time.monotonic()
        sample = predict(demo, 10)
        print(f"4090 离线校验通过：{sample.shape}，预热后往返 {time.monotonic()-start:.2f} 秒。")
        if not live:
            return
        from lerobot.cameras.opencv import OpenCVCameraConfig
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        cameras = {key: OpenCVCameraConfig(index_or_path=i, backend=700, fourcc="MJPG", width=640,
                                           height=480, fps=30) for i, key in enumerate(("top", "wrist"), 1)}
        limits = {j.removesuffix(".pos"): 10.0 for j in JOINTS}
        robot = SO101Follower(SO101FollowerConfig(port="COM5", id="follower_v4", cameras=cameras,
                                                  use_degrees=True, max_relative_target=limits))
        robot.connect(calibrate=False)
        try:
            run_live(robot, predict)
        finally:
            robot.disconnect()


def run_live(robot, predict):
    if not robot.is_calibrated:
        raise RuntimeError("从臂标定不匹配。")
    input("从臂摆在示范起点，摆好方块并让手离开。按 Enter 开始一轮，Ctrl+C 停止。")
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        pair = [robot.get_observation()]
        time.sleep(1/30)
        pair.append(robot.get_observation())
        observed = time.monotonic()
        actions = predict(pair, 6.0)
        if time.monotonic() - observed > 6.0:
            raise RuntimeError("动作返回超时，已停止本轮。")
        current = robot.get_observation()
        if any(abs(current[j] - pair[-1][j]) > 3 for j in JOINTS):
            raise RuntimeError("等待推理期间从臂位置发生变化，已停止本轮。")
        for action in actions:
            if time.monotonic() >= deadline:
                break
            tick = time.monotonic()
            robot.send_action(dict(zip(JOINTS, action.tolist())))
            time.sleep(max(0, tick + 1/30 - time.monotonic()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    run(parser.parse_args().live)
