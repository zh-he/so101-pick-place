"""SO-101 • 双 USB 相机几何标定。平移采用米。只读从臂，永不发送目标关节位置。"""
import os
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
from types import SimpleNamespace
import re
import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime
from contextlib import ExitStack
from itertools import combinations
import json
import shutil
import tempfile
from pathlib import Path
import sys
import time
import uuid

import cv2
import numpy as np


STAGES = ("top-intr", "wrist-intr", "top-ref", "wrist-hand", "top-check", "wrist-check")
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
# Fixed joint origins of the stock follower, rounded only below 1e-7.
# Source: TheRobotStudio/SO-ARM100 / Simulation/SO101/so101_new_calib.urdf
# Each of the five motor axes is local +Z. The last entry is a fixed tool frame.
ORIGINS = [
    ((.0388353, 0, .0624), (3.14159, 0, -3.14159)),
    ((-.0303992, -.0182778, -.0542), (-1.5708, -1.5708, 0)),
    ((-.11257, -.028, 0), (0, 0, 1.5708)),
    ((-.1349, .0052, 0), (0, 0, -1.5708)),
    ((0, -.0611, .0181), (1.5708, .0486795, 3.14159)),
    ((-.0079, -.000218121, -.0981274), (0, 3.14159, 0)),
]


def transform(rotation, translation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = np.asarray(translation).reshape(3)
    return result


def axis_rotation(axis, angle):
    vector = np.zeros(3)
    vector[axis] = angle
    return cv2.Rodrigues(vector)[0]


def forward_kinematics(degrees, mount):
    count = 4 if mount == "wrist_link" else 6
    result = np.eye(4)
    for i, (xyz, (roll, pitch, yaw)) in enumerate(ORIGINS[:count]):
        rotation = axis_rotation(2, yaw) @ axis_rotation(1, pitch) @ axis_rotation(0, roll)
        if i < len(JOINTS):
            rotation = rotation @ axis_rotation(2, np.deg2rad(degrees[i]))
        result = result @ transform(rotation, xyz)
    return result


PATTERN = "chessboard_12x9"
COLS, ROWS = 11, 8
TOTAL = COLS*ROWS
SQUARE = 20.0
LABEL = "普通棋盘   12 × 9 格    /    11 × 8 内角点"
def board_points(square_mm):
    points = np.zeros((TOTAL, 3), np.float32)
    points[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1,2) * (square_mm/1000)
    return points


def order_corners(gray, raw):
    # Use the board's parity to remove the 180-degree ambiguity across cameras.
    # First row runs from the edge with black end squares toward the white edge.
    p = raw.reshape(ROWS,COLS,2)
    u, v = p[0,-1]-p[0,0], p[-1,0]-p[0,0]
    if u[0]*v[1]-u[1]*v[0] < 0:
        p = p[:,::-1]
    # The cell between (0,0) and (1,1) is black when the outer top-left cell is black.
    xy = (p[:-1,:-1] + p[:-1,1:] + p[1:,:-1] + p[1:,1:])/4
    x, y = np.rint(xy).astype(int).transpose(2,0,1)
    values = gray[y,x].astype(float)
    even = np.indices(values.shape).sum(0)%2==0
    contrast = np.median(values[~even])-np.median(values[even])
    if abs(contrast)<25:
        return None
    if contrast < 0:
        p = p[::-1,::-1]
        values = values[::-1,::-1]
    if np.mean((values[even] < np.median(values[~even])-8)) < .8:
        return None
    return np.ascontiguousarray(p.reshape(-1,2),dtype=np.float32)


def detect(frame, precise=False):
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ACCURACY if precise else 0
    found, raw = cv2.findChessboardCornersSB(gray, (COLS,ROWS), flags=flags)
    if not found:
        return None
    return order_corners(gray, raw)


def draw(frame, points):
    if points is None:
        return
    for pt in np.rint(points).astype(int):
        cv2.circle(frame,tuple(pt),3,(32,41,29),-1,cv2.LINE_AA)
        cv2.circle(frame,tuple(pt),2,(76,242,170),-1,cv2.LINE_AA)
    origin = tuple(np.rint(points[0]).astype(int))
    cv2.circle(frame,origin,6,(0,140,255),2,cv2.LINE_AA)
    cv2.arrowedLine(frame,origin,tuple(np.rint(points[2]).astype(int)),(0,140,255),2,cv2.LINE_AA)


def open_reader(args, stack):
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    robot = SO101Follower(SO101FollowerConfig(port=args.port, id=args.robot_id,
                                               use_degrees=True, cameras={}, disable_torque_on_disconnect=False))
    bus = robot.bus
    bus.connect()
    stack.callback(bus.disconnect, disable_torque=False)
    if not robot.calibration or not bus.is_calibrated:
        raise ValueError("从臂标定文件缺失或与舵机不匹配。请核对 --robot-id 和关节标定。")

    def read():
        positions = robot.bus.sync_read("Present_Position", JOINTS)
        return np.array([positions[name] for name in JOINTS], dtype=float)

    if any(bus.sync_read("Torque_Enable",normalize=False).values()):
        raise ValueError("从臂仍有舵机上力。不要强推关节，请先按原工作站的流程安全结束控制。")
    read()
    return read


def matches_camera(role, key):
    """The original station stored just the USB instance component of its HD cameras."""
    expected = str(DEVICE_MATCH.get(role) or "").lower()
    key = str(key).lower()
    if not expected or not key:
        return False
    if key == expected:
        return True
    parts = expected.split("#")
    return (len(parts) == 4 and parts[1] == "vid_1e45&pid_8022&mi_00"
            and parts[2] == key and re.fullmatch(r"[0-9a-f]+(?:&[0-9a-f]+){3}", key) is not None)


def import_session(source, parent):
    """Validate the local archive, then publish a new working copy without changing its source."""
    source, parent = Path(source).resolve(), Path(parent).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / stamp()
    with tempfile.TemporaryDirectory(dir=parent, prefix=".import-") as scratch:
        batch = Path(scratch) / "copy"
        batch.mkdir()
        count = 0
        for stage in STAGES:
            folder = source / stage
            samples = sorted(folder.glob("*.npz"))
            if not samples:
                continue
            target = batch / stage
            target.mkdir()
            for sample in samples:
                if not sample.resolve().is_relative_to(source):
                    raise ValueError("标定照片位于所选批次之外。")
                with np.load(sample,allow_pickle=False) as row:
                    if "camera_key" not in row or "pattern" not in row:
                        raise ValueError(f"{sample.name} 缺少相机标识或棋盘规格。")
                    if stage in ("wrist-hand","wrist-check") and str(row["robot_id"]) != ROBOT_ID:
                        raise ValueError("腕部样本与当前从臂 ID 不符。")
                shutil.copyfile(sample,target/sample.name)
                count += 1
            load_stage(target,board_points(SQUARE),1)
        if not count:
            raise ValueError("请选择包含 top-intr、top-check 等样本子目录的批次。")
        for name in ("calibration.json","check.json","top-intr.json","wrist-intr.json"):
            f=source/name
            if not f.is_file() or not f.resolve().is_relative_to(source):
                continue
            data=json.loads(f.read_text(encoding="utf-8-sig"))
            if name=="calibration.json":
                if data.get("pattern")!=PATTERN or data.get("robot_id")!=ROBOT_ID:
                    raise ValueError("标定文件的棋盘或从臂 ID 不匹配。")
                for role in ("top","wrist"):
                    key=data[role].get("camera_key")
                    if key and not matches_camera(role,key):
                        raise ValueError("标定结果与当前相机绑定不匹配。")
            shutil.copyfile(f,batch/name)
        batch.rename(dest)
    return dest


def load_stage(folder, board_points, minimum):
    records = []
    role = folder.name.split("-")[0]
    for file in sorted(folder.glob("*.npz")):
        with np.load(file, allow_pickle=False) as data:
            if "pattern" in data and str(data["pattern"]) != PATTERN:
                raise ValueError("本批次的棋盘规格不一致。")
            if "camera_key" in data and not matches_camera(role,data["camera_key"]):
                raise ValueError(f"{role} 设备与本批次不符，请恢复原绑定或新建批次。")
            records.append(dict(stamp=file.stem, obj=board_points[data["ids"]], img=data["pixels"],
                                size=tuple(int(n) for n in data["size"]), q=data["q_deg"],
                                robot_id=str(data["robot_id"])))
    if len(records) < minimum:
        raise ValueError(f"{folder} 需要至少 {minimum} 组，当前有 {len(records)} 组。")
    if len({r["size"] for r in records}) != 1:
        raise ValueError(f"{folder} 混入不同分辨率，请分开数据。")
    return records


def board_pose(record, K, D):
    obj, img = record["obj"], record["img"]
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("标定板 PnP 求解失败。")
    rotation = cv2.Rodrigues(rvec)[0]
    if np.min((obj @ rotation.T + tvec.ravel())[:, 2]) <= 0:
        raise ValueError("检测到角点位于相机后方，请重新检查该批样本。")
    projected = cv2.projectPoints(obj, rvec, tvec, K, D)[0].reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((projected - img) ** 2, axis=1))))
    return transform(rotation, tvec), rms


def split(records):
    return ([r for i, r in enumerate(records) if i % 5 != 4],
            [r for i, r in enumerate(records) if i % 5 == 4])


def intrinsics(records):
    train, check = split(records)
    rms, K, D, _, _ = cv2.calibrateCamera([r["obj"] for r in train], [r["img"] for r in train],
                                          train[0]["size"], None, None)
    validation = [board_pose(r, K, D)[1] for r in check]
    return K, D, dict(size=train[0]["size"], K=K.tolist(), D=D.ravel().tolist(),
                      fit_rms_px=rms, heldout_rms_px=validation)


def mean_pose(poses):
    rotations = np.stack([p[:3, :3] for p in poses])
    u, _, vh = np.linalg.svd(rotations.mean(axis=0))
    sign = np.diag([1., 1., np.linalg.det(u @ vh)])
    return transform(u @ sign @ vh, np.mean([p[:3, 3] for p in poses], axis=0))


def hand_eye(arms, boards):
    motions = [cv2.Rodrigues(a[:3, :3].T @ b[:3, :3])[0].ravel()
               for a, b in combinations(arms, 2)]
    singular = np.linalg.svd(np.asarray(motions), compute_uv=False)
    if singular[1] < 1e-3 or singular[1] < 0.03 * singular[0]:
        raise ValueError("姿态变化接近单轴。增加俯仰、侧向观察和翻腕组合后重新采集。")
    R, t = cv2.calibrateHandEye([a[:3, :3] for a in arms], [a[:3, 3] for a in arms],
                                [b[:3, :3] for b in boards], [b[:3, 3] for b in boards],
                                method=cv2.CALIB_HAND_EYE_PARK)
    if not np.isfinite(R).all() or not np.isfinite(t).all() or abs(np.linalg.det(R) - 1) > 1e-5:
        raise ValueError("手眼求解无有效旋转，请检查角度单位、末端安装位置和采样姿态。")
    return transform(R, t)


def refine_hand_eye(arms, records, camera, hand, board):
    """Fit both unknown rigid poses to the original wrist image corners."""
    def pack(T):
        return np.r_[cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3]]

    def unpack(x):
        return transform(cv2.Rodrigues(x[:3])[0], x[3:])

    def residuals(x):
        inv_hand = np.linalg.inv(unpack(x[:6]))
        base_board = unpack(x[6:])
        residuals_px = []
        for mount_base, record in zip(inverse_arms, records):
            T = inv_hand @ mount_base @ base_board
            pixel, _ = cv2.projectPoints(record["obj"].astype(float),
                                         cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], *camera)
            residuals_px.append((pixel.reshape(-1, 2) - record["img"]).ravel())
        return np.concatenate(residuals_px)

    inverse_arms = [np.linalg.inv(T) for T in arms]
    x = np.r_[pack(hand), pack(board)]
    residual = residuals(x)
    step = 1e-6
    damping = 1e-3
    for _ in range(35):
        jac = np.column_stack([(residuals(x + d) - residual) / step for d in np.eye(12)*step])
        gram = jac.T @ jac
        regularizer = np.diag(np.maximum(1, gram.diagonal()))
        delta = np.linalg.solve(gram + damping * regularizer, -jac.T @ residual)
        candidate = residuals(x + delta)
        if candidate @ candidate < residual @ residual:
            x += delta
            residual = candidate
            damping = max(1e-9, damping / 3)
            if np.linalg.norm(delta) < 1e-8:
                break
        else:
            damping *= 10
            if damping > 1e8:
                break
    return unpack(x[:6]), unpack(x[6:])


def solve(args):
    obj = board_points(args.square_mm)
    params = {}
    data = {}
    result = {"pattern": PATTERN, "units": "metre", "transform_convention": "T_A_B maps points from B to A",
              "mount_link": args.mount, "square_mm": args.square_mm}
    for role, stage, minimum in [("top", "top-ref", 3), ("wrist", "wrist-hand", 15)]:
        images = load_stage(args.data / (role + "-intr"), obj, 15)
        data[role] = load_stage(args.data / stage, obj, minimum)
        if images[0]["size"] != data[role][0]["size"]:
            raise ValueError(f"{role} 内参与外参图像尺寸不一致。")
        K, D, result[role] = intrinsics(images)
        result[role]["camera_key"] = DEVICE_MATCH.get(role)
        params[role] = K, D
        print(role, "内参留出图像 RMS (px):", np.round(result[role]["heldout_rms_px"], 2))
    if len({r["robot_id"] for r in data["wrist"]}) != 1:
        raise ValueError("wrist-hand 数据包含不同的 robot-id。")
    train, check = split(data["wrist"])
    arms = [forward_kinematics(r["q"], args.mount) for r in train]
    wrist_boards = [board_pose(r, *params["wrist"])[0] for r in train]
    X = hand_eye(arms, wrist_boards)
    base_board = mean_pose([a @ X @ b for a, b in zip(arms, wrist_boards)])
    X, base_board = refine_hand_eye(arms, train, params["wrist"], X, base_board)
    top_board = mean_pose([board_pose(r, *params["top"])[0] for r in data["top"]])
    base_top = base_board @ np.linalg.inv(top_board)
    errors = []
    for record in check:
        seen, _ = board_pose(record, *params["wrist"])
        predicted = forward_kinematics(record["q"], args.mount) @ X @ seen
        delta = np.linalg.inv(base_board) @ predicted
        mm = 1000 * np.linalg.norm(delta[:3, 3])
        deg = np.rad2deg(np.linalg.norm(cv2.Rodrigues(delta[:3, :3])[0]))
        errors.append([float(mm), float(deg)])
    result.update(T_mount_wristcam=X.tolist(), T_base_topcam=base_top.tolist(),
                  T_base_board=base_board.tolist(), robot_id=train[0]["robot_id"],
                  wrist_heldout_board_error_mm_deg=errors)
    print("腕部留出姿态中，标定板原点及朝向相对拟合值的偏差 [mm, deg]:")
    print(np.round(errors, 2))
    file = args.data / "calibration.json"
    tmp = args.data / f".calibration-{uuid.uuid4().hex}.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(file)
    print("结果已保存到", file.resolve())
    return result


def group_checks(top, wrist):
    """Each run of top observations followed by wrist observations is one board placement."""
    events = [(r["stamp"], role, r) for role, records in (("top", top), ("wrist", wrist)) for r in records]
    if not all(re.fullmatch(r"\d{8}_\d{6}_\d{6}", t) for t, _, _ in events):
        if len(top) != 1:
            raise ValueError("验收照片缺少采集时间，无法区分板位。请按板位分开数据。")
        return [(top, wrist)]
    if len({t for t, _, _ in events}) != len(events):
        raise ValueError("验收时间重复，无法确认采集顺序。请核对数据。")
    groups = []
    for _, role, sample in sorted(events, key=lambda e:e[0]):
        if role == "top":
            if not groups or groups[-1][1]:
                groups.append(([], []))
            refs = groups[-1][0]
            if refs:
                # Reject a moved board within an uninterrupted burst of top images.
                shift = np.linalg.norm(sample["img"] - refs[0]["img"], axis=1)
                if np.median(shift) > 2.0:
                    raise ValueError(f"板位 {len(groups)} 的顶部参考图不一致。请核对第 5 步，避免在同组内挪板。")
            refs.append(sample)
        elif not groups:
            raise ValueError("有腕部验收照片早于第一张顶部参考。每个板位请先拍第 5 步，再拍第 6 步。")
        else:
            groups[-1][1].append(sample)
    if not groups or not groups[-1][1]:
        raise ValueError("最新板位还没有腕部验收样本。请保持棋盘不动，完成第 6 步。")
    return groups


def check_calibration(args):
    solved = json.loads((args.data / "calibration.json").read_text(encoding="utf-8"))
    obj = board_points(solved["square_mm"])
    boards = {}
    for role in ("top", "wrist"):
        intr = solved[role]
        if intr.get("camera_key") and not matches_camera(role,intr["camera_key"]):
            raise ValueError(f"{role} 相机已更换，需要重新标定。")
        K, D = np.array(intr["K"]), np.array(intr["D"])
        boards[role] = []
        for sample in load_stage(args.data / (role + "-check"), obj, 1):
            if sample["size"] != tuple(intr["size"]):
                raise ValueError(f"{role} 验收图像的分辨率与标定值不同。")
            camera_board, _ = board_pose(sample, K, D)
            if role == "top":
                base_camera = np.array(solved["T_base_topcam"])
            else:
                if sample["robot_id"] != solved["robot_id"]:
                    raise ValueError("验收数据与标定时的 robot-id 不同。")
                mount = forward_kinematics(sample["q"], solved["mount_link"])
                base_camera = mount @ np.array(solved["T_mount_wristcam"])
            boards[role].append(dict(stamp=sample["stamp"],img=sample["img"],T=base_camera @ camera_board))
    rows = []
    groups = group_checks(boards["top"], boards["wrist"])
    for group_id, (refs, views) in enumerate(groups, 1):
        board_from_base = np.linalg.inv(mean_pose([r["T"] for r in refs]))
        for wrist in views:
            i = len(rows)+1
            delta = board_from_base @ wrist["T"]
            error = np.linalg.norm(obj @ delta[:3, :3].T + delta[:3, 3] - obj, axis=1)
            deg = np.rad2deg(np.linalg.norm(cv2.Rodrigues(delta[:3, :3])[0]))
            row = dict(pose=i, median_mm=float(1000*np.median(error)), max_mm=float(1000*max(error)), angle_deg=float(deg))
            if len(groups)>1:
                row["board_group"] = group_id
            rows.append(row)
            print(f"板位 {group_id} · 姿态 {i}    中位 {row['median_mm']:.1f} mm    最大 {row['max_mm']:.1f} mm    角差 {deg:.2f}°")
    return rows


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "calib_data"
sys.path.insert(0, str(ROOT.parent / "station"))
from camera_pair import KEYS as DEVICE_MATCH, camera_indices
from studio_i18n import Button, Label, Checkbutton, Choice, tr
from settings import value
PORT, ROBOT_ID = value("follower_port","COM5"), value("follower_id","follower_v4")
STEPS = {
    "top-intr": ("顶部内参", 20, "手持板，整板入镜。先拍中央，再拍四角，交替改变远近、左右和前后倾斜。"),
    "wrist-intr": ("腕部内参", 20, "相机保持原安装，拉开距离。让棋盘避开夹爪，换角度和位置，保持清晰。"),
    "top-ref": ("顶部参考", 4, "把板固定在工作区，拍 3–5 张。从现在到腕部手眼采完，板、顶部相机与底座都不能动。"),
    "wrist-hand": ("腕部手眼", 20, "只读从臂。板不动，托稳从臂，从不同方向看板，改变俯仰与侧向角度，停稳再拍。"),
    "top-check": ("顶部验收", 2, "每次换板位都先拍 1–3 张顶部图，保持棋盘不动，再拍第 6 步。"),
    "wrist-check": ("腕部验收", 4, "停稳后拍 3–5 个姿态。若移动棋盘，请回第 5 步拍新参考图，程序会按板位分组。")
}
MOUNTS = {"跟随夹爪翻腕": "gripper_frame_link", "固定在腕壳": "wrist_link"}


def camera_index(role):
    return camera_indices()[role]


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def connect_camera(role, stack):
    idx = camera_index(role)
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    stack.callback(cap.release)
    if not cap.isOpened():
        raise ValueError("打开 USB 相机失败，请先关闭录制、策略测试及其他相机预览窗口，再点击左侧步骤。")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    cap.set(cv2.CAP_PROP_FPS,30)
    if camera_index(role) != idx:
        raise ValueError("打开期间相机编号变化，请重新连接。")
    return idx,cap


def read_frame(cap):
    ok, frame=cap.read()
    if not ok or frame is None or frame.shape[:2]!=(480,640):
        raise ValueError("相机没有返回 640 × 480 画面。检查 USB 连接，再点左侧步骤重试。")
    return frame


def write_record(data, stage, frame, points, q, device):
    for name in STAGES:
        previous = next((data/name).glob("*.npz"),None)
        if previous:
            with np.load(previous, allow_pickle=False) as sample:
                if "camera_key" in sample and not matches_camera(name.split("-")[0],sample["camera_key"]):
                    raise ValueError("该批次已绑定其他相机，请新建批次。")
                if str(sample["robot_id"]) not in ("", ROBOT_ID):
                    raise ValueError("该批次的从臂 ID 已改变，请新建批次。")
    folder=data/stage
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/(stamp()+".npz")
    temp=file.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.savez(handle,ids=np.arange(TOTAL,dtype=np.int32),pixels=points,size=[640,480],
                 q_deg=q,robot_id=ROBOT_ID if len(q) else "",device=device,
                 camera_key=DEVICE_MATCH[stage.split("-")[0]],pattern=PATTERN,
                 image_png=cv2.imencode(".png",frame)[1])
    temp.replace(file)
    return file


def run_intr(data, stage, mm):
    records=load_stage(data/stage, board_points(mm),15)
    _,_,res=intrinsics(records)
    res.update(square_mm=mm,pattern=PATTERN,n=len(records),camera_key=DEVICE_MATCH[stage.split("-")[0]])
    write_json(data/(stage+".json"),res)
    return res


def errors(res):
    return "拟合 RMS %.3f px，留出图中位 RMS %.3f px" % (res["fit_rms_px"],np.median(res["heldout_rms_px"]))


def run_solve(data,mount,mm):
    result=solve(SimpleNamespace(data=data,mount=mount,square_mm=mm))
    val=np.array(result["wrist_heldout_board_error_mm_deg"])
    return ("顶部   "+errors(result["top"])+"\n腕部   "+errors(result["wrist"])+
            "\n\n腕部留出姿态中，板原点误差中位数 %.1f mm，最大 %.1f mm。\n朝向偏差中位数 %.2f°。\n\n已写入 calibration.json。请换板位完成第 5、6 步验收。" %
            (np.median(val[:,0]),val[:,0].max(),np.median(val[:,1])))


def format_checks(rows):
    lines=[]
    for group_id in sorted({r.get("board_group",1) for r in rows}):
        subset=[r for r in rows if r.get("board_group",1)==group_id]
        med=np.median([r["median_mm"] for r in subset])
        peak=max(r["max_mm"] for r in subset)
        lines.append(f"板位 {group_id} · 姿态 {subset[0]['pose']}–{subset[-1]['pose']}    中位 {med:.2f} mm    最大 {peak:.2f} mm")
        if len(rows)<=16:
            lines.extend(f"姿态 {r['pose']}    中位 {r['median_mm']:.1f} mm    最大 {r['max_mm']:.1f} mm    角差 {r['angle_deg']:.2f}°" for r in subset)
    return "\n".join(lines)+"\n\n逐姿态结果已写入 check.json。双相机一致性不能代替实际抓取精度。"


def run_check(data):
    rows=check_calibration(SimpleNamespace(data=data))
    write_json(data/"check.json",rows)
    return format_checks(rows)


class Studio:
    from studio_theme import WHITE as BG, VIEW_BG, INK, ACCENT, MUTED

    def __init__(self, win, data, start=True):
        from studio_theme import PAPER, panel, set_theme, icon
        set_theme(win._root())
        self.win,self.data=win,data
        self.stack,self.cap,self.reader=ExitStack(),None,None
        self.timer=None
        self.stage=None
        self.last_save=0
        self.busy=False
        self.data.mkdir(exist_ok=True,parents=True)
        self.log=self.data/"status.log"
        self.mm=tk.StringVar(value=str(SQUARE))
        self.mount=tk.StringVar(value="选择腕部安装方式")
        if (data/"calibration.json").is_file():
            try:
                previous=json.loads((data/"calibration.json").read_text(encoding="utf-8-sig"))
                self.mm.set(str(float(previous["square_mm"])))
                self.mount.set(next(k for k,v in MOUNTS.items() if v==previous["mount_link"]))
            except (KeyError,ValueError,StopIteration,OSError,TypeError):
                self.mount.set("选择腕部安装方式")
        self.history=tk.BooleanVar(value=False)
        self.buttons={}
        if isinstance(win, (tk.Tk, tk.Toplevel)):
            win.title(tr("SO-101   /   双相机标定    ·    "+data.name))
            win.resizable(False,False)
        win.configure(bg=PAPER)
        self.h1=("Microsoft YaHei UI",13,"bold")
        self.font=("Microsoft YaHei UI",10)
        self.small=("Microsoft YaHei UI",9)
        self.bold=("Microsoft YaHei UI",10,"bold")
        def label(parent,text,**kw):
            opts=dict(bg=self.BG,fg=self.INK,font=self.font,anchor="w",justify="left")
            opts.update(kw)
            return Label(parent,text=text,**opts)
        def button(parent,text,command,style="TButton",**kw):
            return Button(parent,text=text,command=command,style=style,cursor="hand2",**kw)
        win.rowconfigure(0,weight=1)
        win.columnconfigure(1,weight=1)
        self.embedded = not isinstance(win, (tk.Tk, tk.Toplevel))
        self.frame = None
        left,rail=panel(win,x=14,y=10)
        left.grid(row=0,column=0,sticky="ns",padx=(7,16),pady=(0,10))
        fixed = tk.Frame(rail, bg=self.BG)
        fixed.pack(side="bottom",fill="x")
        # Only the list of stages can scroll. Measurements and actions stay visible.
        scroll = ttk.Scrollbar(rail,orient="vertical")
        area = tk.Canvas(rail, bg=self.BG, width=254, height=516 if not self.embedded else 100,
                         highlightthickness=0)
        area.pack(side="left",fill="both",expand=True)
        nav = tk.Frame(area,bg=self.BG)
        nav_item = area.create_window(0,0,anchor="nw",window=nav)
        def layout(event=None):
            h = nav.winfo_reqheight()
            area.itemconfig(nav_item,width=area.winfo_width())
            area.configure(scrollregion=(0,0,area.winfo_width(),h))
            if h > area.winfo_height():
                scroll.pack(side="right",fill="y")
            else:
                scroll.pack_forget()
                area.yview_moveto(0)
        nav.bind("<Configure>",layout)
        area.bind("<Configure>",layout)
        area.configure(yscrollcommand=scroll.set,yscrollincrement=18)
        scroll.configure(command=area.yview)
        Checkbutton(nav,text="回看已存照片（不连接设备）",variable=self.history,
                        command=self.toggle_history).pack(fill="x")
        for i,s in enumerate(STAGES):
            if i%2==0:
                label(nav,("内参   ·   移动棋盘","外参   ·   固定棋盘","验收   ·   更换板位")[i//2],
                      font=self.small,fg=self.MUTED).pack(fill="x",pady=(5,1))
            b=button(nav,"",lambda st=s:self.select(st),width=26,style="Stage.TButton")
            b.configure(padding=(8,4))
            b.pack(fill="x",pady=1)
            self.buttons[s]=b
            if i==1:
                button(nav,"计算当前相机内参",self.fit_intr,style="Link.TButton").pack(fill="x",pady=1)
            if i==3:
                combo=Choice(nav,textvariable=self.mount,values=list(MOUNTS),state="readonly",width=17,font=self.small)
                combo.pack(fill="x",pady=4,ipady=2)
                button(nav,"求解双相机参数",self.fit_all,style="Link.TButton").pack(fill="x",pady=1)
        button(nav,"验收误差",self.check,style="Link.TButton").pack(fill="x",pady=1)
        def wheel(event):
            if nav.winfo_reqheight() > area.winfo_height():
                area.yview_scroll(-2 if event.delta>0 else 2,"units")
            return "break"
        for child in [area, nav, *nav.winfo_children()]:
            child.bind("<MouseWheel>",wheel)
        line=tk.Frame(fixed,bg=self.BG)
        line.pack(fill="x",pady=(6,4))
        label(line,"格长（mm）",font=self.small).pack(side="left")
        self.entry=ttk.Entry(line,textvariable=self.mm,width=8,font=self.font)
        self.entry.pack(side="right")
        button(fixed,"打开本批目录",lambda:os.startfile(self.data)).pack(fill="x",pady=(3,0))
        right,body=panel(win,x=17,y=12)
        right.grid(row=0,column=1,padx=(0,7),pady=(0,10),sticky="nsew")
        self.title=label(body,"",font=self.h1)
        self.title.pack(fill="x")
        self.note=label(body,LABEL,font=self.small,fg=self.MUTED)
        self.note.pack(fill="x",pady=(2,5))
        self.canvas=tk.Canvas(body,width=180 if self.embedded else 640,height=100 if self.embedded else 480,
                              bg=self.VIEW_BG,highlightthickness=0)
        self.image=self.canvas.create_image(0,0,anchor="center")
        self.standby=self.canvas.create_image(320,220,image=icon(win,"camera","#94A4C4",39))
        self.overlay=self.canvas.create_text(320,264,text=tr(""),fill=self.MUTED,width=564,justify="center",font=self.font)
        self.status=label(body,"",font=self.bold,wraplength=628)
        bar=tk.Frame(body,bg=self.BG)
        bar.pack(side="bottom",fill="x",pady=(1,0))
        self.status.pack(side="bottom",fill="x",pady=(5,2))
        self.canvas.pack(fill="both",expand=True)
        self.canvas.bind("<Configure>", self.resize)
        for item in (self.title,self.note,self.status):
            item.bind("<Configure>",lambda e:e.widget.configure(wraplength=max(180,e.width-4)))
        self.save_button=button(bar,"保存一张    Space",self.save,style="Primary.TButton")
        self.save_button.pack(side="left")
        self.undo_button=button(bar,"撤回上张",self.undo)
        self.undo_button.pack(side="left",padx=6)
        button(bar,"结束预览    Q",self.stop).pack(side="right")
        self.count_label=label(bar,"",font=self.bold)
        self.count_label.pack(side="left",padx=6)
        win.bind("<space>",self.key)
        win.bind("q",lambda e:self.stop())
        win.bind("<Escape>",lambda e:self.stop())
        if isinstance(win, (tk.Tk, tk.Toplevel)):
            win.protocol("WM_DELETE_WINDOW",self.close)
        self.refresh()
        self.title.config(text="标定预览")
        self.set_overlay("选择左侧步骤，打开对应相机")
        if start:
            win.after(120,lambda:self.select("top-intr"))

    def set_overlay(self,text):
        self.overlay_text = text
        self.canvas.itemconfig(self.overlay,text=tr(text))

    def relabel(self):
        self.set_overlay(self.overlay_text)

    def resize(self, event=None):
        w,h = self.canvas.winfo_width(),self.canvas.winfo_height()
        if min(w,h) < 3:
            return
        self.canvas.coords(self.image,w/2,h/2)
        self.canvas.coords(self.standby,w/2,h/2-24)
        self.canvas.coords(self.overlay,w/2,h/2+24)
        self.canvas.itemconfig(self.overlay,width=max(120,w-40))
        if self.frame is not None:
            self.render_frame(self.frame)

    def render_frame(self,frame):
        # Detection, solving and saving always use the original 640 x 480 frame.
        self.frame=frame
        h,w=frame.shape[:2]
        scale=min(self.canvas.winfo_width()/w,self.canvas.winfo_height()/h,1.0)
        view=frame if scale>=1 else cv2.resize(
            frame,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
        self.pic=tk.PhotoImage(data=cv2.imencode(".ppm",view)[1].tobytes(),format="PPM")
        self.canvas.itemconfig(self.image,image=self.pic)

    def report(self,msg,error=False):
        self.status.config(text=msg,fg="#ac3e21" if error else self.ACCENT)
        with self.log.open("a",encoding="utf-8") as handle:
            print(datetime.now().isoformat(timespec="seconds"),self.stage,msg,file=handle)

    def key(self,event):
        if self.win.focus_get()!=self.entry:
            self.save()
            return "break"

    def samples(self,stage):
        return sorted((self.data/stage).glob("*.npz"))

    def refresh(self):
        for i,(stage,b) in enumerate(self.buttons.items()):
            name,target,_=STEPS[stage]
            n=len(self.samples(stage))
            active=stage==self.stage
            b.config(text=f" {i+1}    {name}      {n:02} / {target:02}",
                     style="Selected.TButton" if active else "Stage.TButton")

    def stop(self):
        if self.timer:
            self.win.after_cancel(self.timer)
            self.timer=None
        self.reader=None
        self.cap=None
        self.stack.close()
        self.stack=ExitStack()
        self.frame=None
        self.canvas.itemconfig(self.image,image="")
        self.canvas.itemconfig(self.standby,state="normal")
        self.set_overlay("相机已释放。点击左侧步骤继续。")
        self.count_label.config(text="")
        self.report("预览已停止，已保存的样本仍在本批目录中。")

    def close(self):
        self.stop()
        self.win.destroy()

    def toggle_history(self):
        self.stop()
        if self.history.get():
            self.save_button.configure(text="上一张",command=lambda:self.browse(-1))
            self.undo_button.configure(text="下一张",command=lambda:self.browse(1))
            self.select(next((s for s in STAGES if self.samples(s)),STAGES[0]))
        else:
            self.save_button.configure(text="保存一张    Space",command=self.save)
            self.undo_button.configure(text="撤回上张",command=self.undo)
            self.title.configure(text="标定预览")
            self.note.configure(text="选择左侧步骤，打开对应相机。")

    def browse(self, step):
        if not self.history.get() or not self.stage:
            return
        files=self.samples(self.stage)
        if not files:
            self.report("本步骤还没有照片。",True)
            return
        self.photo_index=(getattr(self,"photo_index",0)+step)%len(files)
        path=files[self.photo_index]
        try:
            with np.load(path,allow_pickle=False) as row:
                frame=cv2.imdecode(row["image_png"],cv2.IMREAD_COLOR)
                if frame is None or frame.shape[:2]!=(480,640):
                    raise ValueError("图像损坏或分辨率不符")
                points=row["pixels"]
                draw(frame,points)
            self.render_frame(frame)
            self.canvas.itemconfig(self.standby,state="hidden")
            self.set_overlay("")
            self.count_label.config(text=f"{self.photo_index+1} / {len(files)}")
            self.report(f"{path.stem}    已存角点 {len(points)} 个")
        except (KeyError,ValueError,IndexError,OSError,cv2.error) as error:
            self.frame=None
            self.canvas.itemconfig(self.image,image="")
            self.report(f"无法预览照片：{error}",True)

    def select(self,stage):
        if self.busy:
            return
        if self.history.get():
            self.stop()
            self.stage, self.photo_index = stage, 0
            self.refresh()
            self.title.configure(text="历史照片    /    "+STEPS[stage][0])
            self.note.configure(text="显示拍摄时保存的角点。重新计算只更新当前批次。")
            self.browse(0)
            return
        if stage in ("wrist-hand","wrist-check"):
            if not messagebox.askokcancel(tr("读取从臂角度"),tr("此步骤会只读从臂的关节。请先退出遥控和策略测试，确保从臂有支撑。不要强扳带力的关节。继续吗？")):
                return
        self.stop()
        self.stage=stage
        self.refresh()
        self.win.focus_set()
        name,target,hint=STEPS[stage]
        self.note.config(text=hint)
        self.title.config(text=f"{name}    /    {LABEL}")
        self.set_overlay("正在连接 USB 相机…")
        self.report("相机启动中，请稍候。")
        self.win.update_idletasks()
        try:
            self.device,self.cap=connect_camera(stage.split("-")[0],self.stack)
            if stage in ("wrist-hand","wrist-check"):
                self.reader=open_reader(SimpleNamespace(port=PORT,robot_id=ROBOT_ID),self.stack)
            self.canvas.itemconfig(self.standby,state="hidden")
            self.set_overlay("")
            self.report(f"相机 {self.device} 已连接。确认视角，角点齐全后停稳按空格。橙圈标出棋盘原点。")
            self.title.config(text=f"{name}    /    USB {self.device}    ·    640 × 480    ·    {LABEL}")
            self.preview()
        except Exception as ex:
            self.failed(ex)

    def save(self):
        if self.busy or self.cap is None or time.monotonic()-self.last_save<0.75:
            return
        self.busy=True
        self.last_save=time.monotonic()
        try:
            q0=self.reader() if self.reader else np.empty(0)
            f0=read_frame(self.cap)
            for _ in range(3):
                frame=read_frame(self.cap)
            q1=self.reader() if self.reader else q0
            if len(q0) and np.max(np.abs(q0-q1))>.5:
                raise ValueError("关节仍在移动。托稳从臂再保存。")
            pts=detect(frame,True)
            p0=detect(f0)
            if pts is None or p0 is None:
                raise ValueError("未保存。请把棋盘四周都放进画面，避免反光、遮挡和虚焦。")
            if np.median(np.linalg.norm(pts-p0,axis=1))>1.8:
                raise ValueError("未保存。棋盘在移动，请停稳半秒后再按空格。")
            files=self.samples(self.stage)
            if self.stage.endswith("-intr") or self.reader:
                for file in files:
                    with np.load(file,allow_pickle=False) as d:
                        if self.reader:
                            similar=np.max(np.abs(d["q_deg"]-q0))<2
                        else:
                            similar=np.sqrt(np.mean(np.sum((d["pixels"]-pts)**2,axis=1)))<7
                        if similar:
                            raise ValueError("视角与已有样本太接近。换个位置或倾角后再保存。")
            write_record(self.data,self.stage,frame,pts,(q0+q1)/2,self.device)
            self.refresh()
            n=len(files)+1
            name,target,_=STEPS[self.stage]
            hint="继续换角度和位置。" if n<target else "已达到建议数量，可继续补拍。"
            if self.stage.endswith("intr") and n>=target:
                hint="可点击「计算当前相机内参」。"
            if self.stage.startswith("top-") and not self.stage.endswith("intr"):
                hint="请保持板不动。"
            self.report(f"已保存 {name} 第 {n} 张。"+hint)
            self.win.bell()
        except Exception as ex:
            self.report(str(ex),True)
        finally:
            self.busy=False

    def undo(self):
        if self.stage is None or self.busy or self.history.get():
            return
        files=self.samples(self.stage)
        if not files:
            return
        src=files[-1]
        dest=self.data/"withdrawn"/self.stage
        dest.mkdir(parents=True,exist_ok=True)
        src.rename(dest/src.name)
        self.refresh()
        self.report("已将最新一张移到 withdrawn 目录。请重新计算相关参数。")

    def measure(self):
        x=float(self.mm.get())
        if not np.isfinite(x) or x<=0:
            raise ValueError("请填写一个格子的实测毫米数。")
        return x

    def run(self,action):
        if self.busy:
            return
        self.busy=True
        try:
            self.report("正在计算，请稍候。")
            self.win.update_idletasks()
            result=action()
            first = result.splitlines()[0]
            self.report(("双视角角点差异    " if first.startswith("板位") else "") + first)
            messagebox.showinfo(tr("标定结果"),tr(result))
        except Exception as ex:
            self.report("计算未完成，请核对样本与设置。",True)
            messagebox.showerror(tr("无法计算"),tr(str(ex)))
        finally:
            self.busy=False

    def fit_intr(self):
        if self.stage not in STAGES[:2]:
            messagebox.showinfo(tr("内参"),tr("请先点选顶部内参或腕部内参。"))
            return
        self.run(lambda:errors(run_intr(self.data,self.stage,self.measure()))+
                 "\n结果已写入 "+self.stage+".json。请同时检查画面四周和各倾角的覆盖。")

    def fit_all(self):
        if self.mount.get() not in MOUNTS:
            messagebox.showinfo(tr("确认支架"),tr("请在左侧选择相机是否跟随夹爪翻腕。"))
            return
        self.run(lambda:run_solve(self.data,MOUNTS[self.mount.get()],self.measure()))

    def check(self):
        self.run(lambda:run_check(self.data))


    def failed(self,ex):
        self.stop()
        self.set_overlay(str(ex)[:300])
        self.report("请检查设备后重新点击左侧步骤。",True)
        with self.log.open("a",encoding="utf-8") as out:
            print(str(ex),file=out)

    def preview(self):
        self.timer=None
        if self.cap is None:
            return
        try:
            frame=read_frame(self.cap)
            p=detect(frame)
            draw(frame,p)
            seen=p is not None
            label=f"{TOTAL} / {TOTAL}  角点" if seen else "请让整板清晰入镜"
            self.count_label.config(text=label,fg=self.ACCENT if seen else "#ae481a")
            if getattr(self,"seen",None)!=seen:
                self.seen=seen
                with self.log.open("a",encoding="utf-8") as out:
                    print(datetime.now().isoformat(timespec="seconds"),self.stage,label,file=out)
            self.render_frame(frame)
            self.timer=self.win.after(28,self.preview)
        except Exception as ex:
            self.failed(ex)


def main():
    win=tk.Tk()
    win.withdraw()
    previous=sorted(d for d in DATA.glob("*") if d.is_dir() and any(d.glob("*/*.npz")))
    data=DATA/stamp()
    if previous and messagebox.askyesno(tr("继续上次采集？"),tr("要继续最近一批 "+previous[-1].name+" 吗？\n\n如更换了相机、调整过焦距或要重新采集，请点「否」新建一批。\n继续外参或验收时，同一组内的板位必须保持不变。")):
        data=previous[-1]
    Studio(win,data)
    win.deiconify()
    win.mainloop()


if __name__=="__main__":
    main()
