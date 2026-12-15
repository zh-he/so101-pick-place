# Real2Sim2Real

[首页](../README.zh.md) · [English](./README.md) · [真机结果](../docs/experiments.zh.md)

本目录从已重建的 50 个场景开始。每个场景都能独立生成仿真示范。桌面取自对应真机图像，方块和收纳杯使用 Real2Worlds2Real 重建结果。这里保留了物体资产、相机和运动学参数、数据生成器、合并与训练脚本。原始重建服务、训练视频、基础权重和集群运行环境需另备。

![第 4 号布局，按起步、张开、夹紧、搬运和释放对照](../docs/twin-04.jpg)

顶部视角在上两行，腕部在下两行。每对先真机再仿真。杯口纹理、机械臂亮度和夹爪遮挡仍有差异。

## 1. 核对几何

- [标定记录](stats/calibration.json) 和 [相机模型](so101cal.py) 使用 OpenCV 轴向、米和弧度。`T_A_B` 将 B 系坐标变换到 A 系。顶部相机在基座系下固定，腕部相机相对 `gripper_frame_link` 固定。相机内参各使用 40 张图像，两组手眼采集分别固定棋盘。独立板位验收时，先对每个姿态下双视角对应角点的三维距离取中位数，再对 4 个姿态取中位数，得到 4.46 mm。最大角点距离为 8.78 mm。指尖定位精度仍需单独验证。
- [工位设置](station_common.py) 将垫面定在原标定坐标系 z = −0.0506 m。实测垫板 415 × 295 mm。仿真翻腕角为 LeRobot 读数减 90°，腕部安装变换一起修正。[运动学校正](kinematic_correction.json) 另记录基座位姿和关节零位修正。不要把这组修正写进真机舵机。
- [场景索引](scenes/index.json) 的编号对应 [真机起点](real_start_states.json)。每个目录包含物体坐标、相机、桌面纹理及其投影范围。方块外接尺寸约 33.51 × 30.19 × 28.64 mm，杯子外接尺寸约 87.12 × 87.12 × 88.71 mm。杯子用分块碰撞体保留内部空间。[SO-101 MJCF 及许可](assets/so101/README.md) 随模型保留。
- 初始关节角加入 2° 标准差的扰动。方块和杯子的平面位置初始采样范围在每个轴上分别为 ±40 和 ±20 mm。顶部和腕部相机平移扰动标准差均为 4 mm，旋转分别为 0.6° 和 1.5°。其余采样和轨迹参数见 `gen_config` 与 `app_cfg`。

## 2. 生成仿真示范

从仓库根目录执行。建议在独立环境使用 Python 3.12、LeRobot、MuJoCo 3.4、SciPy 和 OpenCV。生成器同时处理 LeRobot 的 `vcodec` 和 `rgb_encoder` 接口。Windows 使用默认 OpenGL，Linux 无显示服务器时先设置 `MUJOCO_GL=egl` 并准备可用的 EGL 驱动。

```shell
python -m pip install -r requirements.txt mujoco==3.4.0 scipy
python tools/verify_cotrain.py
python tools/fetch.py happinessss trimmed
cd real2sim2real
python gen_station.py scenes local/smoke --only 4 --per-run 1 --workers 1 --no-merge
```

先检查 `local/smoke/gen_stats.json` 与 `local/smoke/parts/ep04/dataset` 两路视频。完整生成使用新的输出目录。`--no-merge` 保留按场景拆分的数据，供下一步直接使用。显存不足时减少并发数。

```shell
python gen_station.py scenes local/gen_v1 --per-run 10 --workers 8 --seed 0 --name so101_station_sim_v1 --no-merge
python merge_cotrain.py ../station/so101_pick_place_top_wrist_clean50_trimstart_en local/gen_v1 local/cotrain --real-copies 3
```

生成器在每个场景尝试多条轨迹，任务成功后才写入。未生成足够条数时返回错误。合并前检查两路图像键、动作、状态、频率和各分片条数。各环境的物理、渲染和编码版本可能改变尝试数与帧数，原实验以归档文件为准。

| 来源 | 独立轨迹 | 训练条目 | 帧数 | 占比 |
| --- | ---: | ---: | ---: | ---: |
| 真机裁剪集 | 50 | 150 | 48,846 | 24.26% |
| 仿真成功轨迹 | 500 | 500 | 152,484 | 75.74% |
| 合计 | 550 | 650 | 201,330 | 100% |

[生成统计](stats/gen_stats.json) 中的 934 次尝试有 390 次未命中目标，44 次未找到可达抓取，保留 500 条。53.5% 是仿真专家的生成成功比例。[合并记录](stats/cotrain_provenance.json) 中 0–149 为真机的三份副本，150–649 为仿真。各来源共用同一条英文任务、30 Hz、640 × 480 双路 RGB 和六维绝对关节目标。各副本及对应仿真场景应按原始示范 ID 分组切分，防止训练和验证重叠。

## 3. 联合训练和部署

在支持本项目 π₀.₅ 配置的 Linux CUDA 训练环境运行 [train.sh](train.sh)。需提前准备带分词器的基础模型、本地缓存和数据集。确保 `lerobot-train` 支持归档的 [训练配置](../configs/pi05-cotrain-20k/train_config.json)。环境变量 `PI05_BASE` 指向实际基础模型目录，`OUT` 指向未使用的输出路径。

```bash
export DS_ROOT="$PWD/local/cotrain"
export PI05_BASE="$HOME/so101-models/pi05-base"
export OUT="$PWD/local/run-20k"
bash train.sh
```

原实验在 RTX PRO 6000 上以批量 32 训练 20,000 步，冻结视觉编码器，使用 FP32 权重和 BF16 混合精度。顶部、腕部图像分别映射到 `base_0_rgb`、`left_wrist_0_rgb`。把导出的预训练模型目录和相匹配的 tokenizer 配到工作站的 `cotrain_checkpoint`。先从仓库根目录运行 `python tools/check_studio.py cotrain` 验证合成输入，再按 [工作台使用说明](../docs/workbench.zh.md) 核对真机。

真机部署使用 Flow-10，每次预测 50 步，最多执行 15 步，开启引导式 RTC，关闭规则起步。从仓库根目录运行 `python tools/verify_cotrain.py`，最后一段列出符合连续 10 次标准的批次。详见[真机结果和评分记录](../docs/experiments.zh.md)。
