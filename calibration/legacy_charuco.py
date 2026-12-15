"""Calibrate two USB cameras on a stock SO-101. Run from the LeRobot environment.

Examples: python so101_calibrate.py capture top-intr --camera 0
          python so101_calibrate.py solve
All T_A_B matrices map column vectors from B to A. Lengths are metres.
"""
import argparse
from contextlib import ExitStack
from itertools import combinations
import json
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


def board_model(square_mm):
    side = square_mm / 1000
    aruco = cv2.aruco
    return aruco.CharucoBoard((7, 5), side, side * 18 / 25,
                              aruco.getPredefinedDictionary(aruco.DICT_4X4_50))


def open_reader(args, stack):
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    robot = SO101Follower(SO101FollowerConfig(port=args.port, id=args.robot_id,
                                               use_degrees=True, cameras={}))
    bus = robot.bus
    bus.connect()
    stack.callback(bus.disconnect, disable_torque=False)
    if not robot.calibration or not bus.is_calibrated:
        raise ValueError("从臂标定文件缺失或与舵机不匹配。请核对 --robot-id 和关节标定。")

    def read():
        positions = bus.sync_read("Present_Position", JOINTS)
        return np.array([positions[name] for name in JOINTS], dtype=float)

    return read


def capture(args):
    import tkinter as tk
    needs_arm = args.stage in ("wrist-hand", "wrist-check")
    if needs_arm and not (args.port and args.robot_id):
        raise ValueError(f"{args.stage} 需要 --port 和 --robot-id。")
    folder = args.data / args.stage
    folder.mkdir(parents=True, exist_ok=True)
    model = board_model(25)  # Corner IDs and the marker-to-square ratio are scale-independent.
    detector = cv2.aruco.CharucoDetector(model)
    index = int(args.camera) if args.camera.isdecimal() else args.camera
    with ExitStack() as stack:
        camera = cv2.VideoCapture(index)
        stack.callback(camera.release)
        if not camera.isOpened():
            raise ValueError(f"无法打开摄像头 {index}。检查设备号及其他占用摄像头的程序。")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        read_joints = open_reader(args, stack) if needs_arm else None
        window = tk.Tk()
        window.title(f"SO-101  |  {args.stage}  |  {index}")
        picture = tk.Label(window)
        picture.pack()
        status = tk.StringVar(value="空格保存当前样本，Q 或关闭窗口结束。")
        tk.Label(window, textvariable=status).pack()
        counter = len(list(folder.glob("*.npz")))

        def get_frame():
            ok, frame = camera.read()
            if not ok:
                raise ValueError("读取摄像头画面失败。")
            actual = (frame.shape[1], frame.shape[0])
            if actual != (args.width, args.height):
                raise ValueError(f"设备实际尺寸 {actual}，请指定支持的 --width 和 --height。")
            return frame

        def detect(frame):
            corners, ids, _, _ = detector.detectBoard(frame)
            return corners, ids

        def preview():
            try:
                frame = get_frame()
                corners, ids = detect(frame)
                if ids is not None:
                    cv2.aruco.drawDetectedCornersCharuco(frame, corners, ids)
                count = 0 if ids is None else len(ids)
                cv2.putText(frame, f"{count}/24 corners   |   {counter} saved", (12, 27),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 130, 250), 2)
                scale = min(1, 880 / frame.shape[1], 630 / frame.shape[0])
                if scale < 1:
                    frame = cv2.resize(frame, None, fx=scale, fy=scale)
                ppm = cv2.imencode(".ppm", frame)[1].tobytes()
                image = tk.PhotoImage(data=ppm, format="PPM")
                picture.configure(image=image)
                picture.image = image
                window.after(25, preview)
            except (ValueError, cv2.error) as exc:
                status.set(str(exc))

        def save(event=None):
            nonlocal counter
            try:
                before = read_joints() if read_joints else np.empty(0)
                for _ in range(4):  # Drain queued USB frames while the board and arm are stationary.
                    frame = get_frame()
                after = read_joints() if read_joints else before
                if read_joints and np.max(np.abs(after - before)) > 0.5:
                    raise ValueError("关节在曝光前后发生移动。扶稳从臂后再采。")
                corners, ids = detect(frame)
                if ids is None or len(ids) < 8 or model.checkCharucoCornersCollinear(ids):
                    raise ValueError("有效角点不足。调整距离、角度或光照，让更多格子清晰可见。")
                name = f"{time.time_ns()}-{uuid.uuid4().hex[:8]}"
                temp = folder / (name + ".tmp")
                with temp.open("wb") as handle:
                    np.savez(handle, ids=ids.ravel(), pixels=corners.reshape(-1, 2),
                             size=[args.width, args.height], q_deg=(before + after) / 2,
                             device=args.camera, robot_id=args.robot_id or "",
                             image_png=cv2.imencode(".png", frame)[1])
                temp.replace(folder / (name + ".npz"))
                counter += 1
                status.set(f"已保存 {counter} 组，识别 {len(ids)} 个角点。")
            except Exception as exc:
                status.set(str(exc))

        tk.Button(window, text="保存样本（空格）", command=save).pack()
        window.bind("<space>", save)
        window.bind("<KeyPress-q>", lambda event: window.destroy())
        window.after(0, preview)
        window.mainloop()


def load_stage(folder, board_points, minimum):
    records = []
    for file in sorted(folder.glob("*.npz")):
        with np.load(file, allow_pickle=False) as data:
            records.append(dict(obj=board_points[data["ids"]], img=data["pixels"],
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
    obj = board_model(args.square_mm).getChessboardCorners()
    params = {}
    data = {}
    result = {"units": "metre", "transform_convention": "T_A_B maps points from B to A",
              "mount_link": args.mount, "square_mm": args.square_mm}
    for role, stage, minimum in [("top", "top-ref", 3), ("wrist", "wrist-hand", 15)]:
        images = load_stage(args.data / (role + "-intr"), obj, 15)
        data[role] = load_stage(args.data / stage, obj, minimum)
        if images[0]["size"] != data[role][0]["size"]:
            raise ValueError(f"{role} 内参与外参图像尺寸不一致。")
        K, D, result[role] = intrinsics(images)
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


def check_calibration(args):
    solved = json.loads((args.data / "calibration.json").read_text(encoding="utf-8"))
    obj = board_model(solved["square_mm"]).getChessboardCorners()
    boards = {}
    for role in ("top", "wrist"):
        intr = solved[role]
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
            boards[role].append(base_camera @ camera_board)
    top = mean_pose(boards["top"])
    for i, wrist in enumerate(boards["wrist"], start=1):
        delta = np.linalg.inv(top) @ wrist
        error = np.linalg.norm(obj @ delta[:3, :3].T + delta[:3, 3] - obj, axis=1)
        deg = np.rad2deg(np.linalg.norm(cv2.Rodrigues(delta[:3, :3])[0]))
        print(f"姿态 {i} | 板上各角点的双视角三维差异："
              f"中位数 {1000*np.median(error):.1f} mm，最大 {1000*max(error):.1f} mm，"
              f"板朝向差 {deg:.2f}°")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    cap = sub.add_parser("capture", help="采集单个阶段，空格保存，Q 结束")
    cap.add_argument("stage", choices=STAGES)
    cap.add_argument("--camera", required=True, help="OpenCV 设备序号或 Linux 设备路径")
    cap.add_argument("--width", type=int, default=640)
    cap.add_argument("--height", type=int, default=480)
    cap.add_argument("--port", help="SO-101 follower 的串口")
    cap.add_argument("--robot-id", help="已有的 follower 关节标定 ID")
    fit = sub.add_parser("solve", help="求解内外参并输出留出样本的误差")
    fit.add_argument("--square-mm", type=float, default=25, help="打印后的实测格长 (mm)")
    fit.add_argument("--mount", choices=("gripper_frame_link", "wrist_link"),
                     default="gripper_frame_link", help="选择与摄像头保持刚性连接的连杆")
    check = sub.add_parser("check", help="用新板位的 top-check、wrist-check 样本验收")
    for command in (cap, fit, check):
        command.add_argument("--data", type=Path, default=Path("calib_data"),
                             help="同一次标定使用同一目录，重新布置后用新目录")
    args = parser.parse_args()
    if args.mode == "capture":
        capture(args)
    elif args.mode == "solve":
        if not np.isfinite(args.square_mm) or args.square_mm <= 0:
            parser.error("格长必须是正数。")
        solve(args)
    else:
        check_calibration(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, ImportError, OSError, cv2.error) as error:
        sys.exit(str(error))
