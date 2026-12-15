# SO-101 双相机抓放工作站

让 SO-101 抓起紫色方块，放入黑色收纳杯。一个 Windows 窗口完成主从臂校准、双视角示范采集、相机标定和真机评测。策略可以在本机推理，也可以通过 SSH 在远端 GPU 上推理。

[启动工作站](SO101_Studio.cmd) · [真机示范视频](docs/SO101_demo_30_top_wrist.mp4) · [Real2Sim2Real 复现指南](real2sim2real/README.md) · [共训练逐次记录](evaluation/cotrain_trials.csv) · [历史评分](evaluation/scored_trials.csv)

![策略测试页。左侧是顶部视角及垫板轮廓，右侧是腕部视角](docs/station-test.png)

*工作站截图使用已录制的同步画面。青色虚线跟踪当前垫板，黄色轮廓表示选中的训练参考。叠加图只供观察，不写入模型输入。*

## 真机结果

**共训练 π₀.₅ 在 32 次已评分试次中成功 28 次（87.5%）。** 另有 5 次中断。评分由操作员在回放后给出，成功要求方块释放后留在杯内。复位单独记录。

| 模型与检查点 | 训练数据 | 真机执行方式 | 成功 / 已评分 |
| --- | --- | --- | ---: |
| DP 60k，历史配置 | 50 条真机 | 相对位移辅助起步，DDIM-16，前缀 RTC | 11 / 27 |
| DP 100k，历史配置 | 50 条真机 | 同上 | 8 / 12 |
| π₀.₅ 10k | 50 条裁剪示范 | 纯策略起步，Flow-10，关闭 RTC | 6 / 10 |
| π₀.₅ 10k | 同上 | 纯策略起步，Flow-10，引导式 RTC | 8 / 10 |
| π₀.₅ 20k，联合训练 | 50 条真机和 500 条仿真 | 纯策略起步，Flow-10，引导式 RTC | 28 / 32 |
| ACT Trim 100k | 50 条裁剪示范 | 本机，关闭 RTC | 待补测 |
| DP Trim 100k | 50 条裁剪示范 | 本机，DDIM-16，前缀 RTC | 待补测 |

表内各组每次执行 15 步。历史 DP 只取 `relative_success_boost` 组。测试时间、物体摆放、训练步数和起步方式有差异，表中数字无法单独证明联合训练带来了多少提升。

12 月 15 日的联合训练测试共 8 个会话。按时间分组，前三个调试会话成功 1/2、中断 3 次，移动垫板前的下一批成功 10/10，移动后四批成功 17/20、中断 2 次。三个阶段均计入总数。每次启动都计入分母时，有明确成功记录的比例为 28/37（75.7%）。

### 一次抓空和一次成功

同一批次（15:36:54）连续两轮，先找到夹爪开度接近 22% 的时刻，再各向后取 20 帧。左图夹指接近合拢，右图仍夹着方块。开度来自关节状态，只能辅助定位抓取阶段的问题，不能换算为夹持力。

| 第 1 轮，腕部第 217 帧，开度 3.1% | 第 2 轮，腕部第 236 帧，开度 19.5% |
| --- | --- |
| ![未夹住](docs/grasp-153654-1.png) | ![抓住方块](docs/grasp-153654-2.png) |

## 启动与操作

使用带 Tk 的 Windows Python 3.12 环境。下面的核对脚本只读文件。若只使用工作站，可跳过历史视频的 Git LFS 下载。

```powershell
python -m pip install -r requirements.txt
python tools/verify_cotrain.py
.\SO101_Studio.cmd
```

启动器优先使用 `SO101_STATION_PYTHON`，其次使用用户目录中名为 `lerobot` 的 Anaconda 环境，最后尝试当前 Python。打开界面只枚举设备。连接机械臂可能使能电机，先确认工作区、关节方向、校准文件和现场断电条件。软件停止键不能替代硬件断电。

| 页面 | 操作 |
| --- | --- |
| [设备校准](docs/station-devices.png) | 核对两组串口和设备 ID，绑定顶部、腕部两台 USB 相机并保存。按需分别校准主臂和从臂。已有校准在重做前自动备份。未找到绑定设备时停止连接。 |
| [示范采集](docs/station-collect.png) | 先实时预览，确认两路视角。设置目标条数，对齐主从臂，逐条示教、回放和保留或重录。输出到 `station/datasets/`。 |
| [相机标定](docs/station-camera.png) | 使用 12 × 9 格普通棋盘，11 × 8 个内角点，实测格长 20 mm。分开采集两台内参。外参采集期间固定棋盘。每换一个验收板位都先拍顶部参考，再拍腕部。结果写入 `station/camera_sessions/`。 |
| [策略测试](docs/station-test.png) | 在下拉框选本机或远程策略。设置执行步数、RTC 和辅助起步，核对画面后连接。点击开始本轮才执行。回放评分后按结果复位。录像、轨迹、评分写入 `station/rollouts/`。 |

旧版 [7 × 5 ChArUco 命令行程序](calibration/legacy_charuco.py) 与 [A4 模板](calibration/so101_board_A4.pdf) 单独保留，不适用于当前普通棋盘流程。新标定批次不会自动覆盖仿真相机参数。

### 模型与计算位置

设备页将绑定写入本机的 `station/station.local.json`。可参照 [配置示例](station/station.example.json) 补充路径和 SSH 别名，保留已保存的相机字段。重启后生效。路径也可用对应的 `SO101_` 大写环境变量覆盖。SSH 使用本机已有的密钥和已核验的主机记录。远程推理会把双视角图像和关节状态发往选中的服务器，控制程序仍在采集机运行。

| 选项 | 权重或服务位置 |
| --- | --- |
| 本机 ACT / DP Trim | `model_dir` 下的 `act_trimstart_100k/pretrained_model`、`dp_trimstart_100k/pretrained_model` |
| 本机原版 DP | `legacy_model_dir/so101_dp_100k/pretrained_model`。两个模型根目录默认均为 `station/models` |
| 远程真机 π₀.₅ / DP 60k | `ssh_host` 上用 `remote_python` 运行。π₀.₅ 用 `pi05_checkpoint`，DP 60k 用远端 `~/so101-models/dp-60k` |
| 远程联合训练 π₀.₅ | `cotrain_host`、`cotrain_python`、`cotrain_checkpoint`。按需填写跳板机 `cotrain_via` 和 `cotrain_pythonpath`。权重目录需含配套处理器和 tokenizer |

部署时把模型目录指向包含权重、配置和处理器的完整检查点。仓库中的 JSON 只描述训练和预处理。新训练的 ACT、DP Trim 和联合训练模型需要另备权重。本机推理解释器可用 `dp_python` 指定。

```powershell
# 只测试已配置的模型。使用合成观测，无需相机和串口
python tools/check_studio.py act dp legacy
python tools/check_studio.py pi05 cotrain
python tools/check_studio.py dp60
```

## Real2Sim2Real

依据 50 条示范分别重建桌面布局，使用 Real2Worlds2Real 的物体网格与 MuJoCo 生成双视角抓放。934 次规划和物理执行尝试保留 500 条成功轨迹。每条真机示范在合并时出现 3 次，得到 650 个训练条目，共 201,330 帧，其中真机帧占 24.26%。

![第 4 号场景的真实与仿真抓放过程](docs/twin-04.jpg)

*从上到下为顶部真机、顶部仿真、腕部真机、腕部仿真。各列按动作阶段对齐，非逐帧同步。*

[50 组场景](real2sim2real/scenes) · [生成与训练命令](real2sim2real/README.md) · [标定与数据构成](real2sim2real/stats) · [联合训练配置](configs/pi05-cotrain-20k)

## 数据和模型

采集、清洗、两个公开数据版本和 π₀.₅ 推理统一使用下面的任务指令。请保留小写和空格，末尾无标点。ACT 和 DP 只接收图像和关节状态。

```text
pick up the object and put it in the storage box
```

| 项目 | 版本 | 内容 |
| --- | --- | --- |
| 训练数据 | [main](https://huggingface.co/datasets/happinessss/so101-pick-place) | 同一批 50 条示范，去除末尾过长的静止段后共 18,221 帧 |
| π₀.₅ 训练视图 | [pi05-trimstart-en](https://huggingface.co/datasets/happinessss/so101-pick-place/tree/pi05-trimstart-en) | 在上面 50 条的基础上裁去开头等待段，按部署提示词重建英文任务标签，共 16,282 帧 |
| Diffusion Policy | [100k 权重](https://huggingface.co/happinessss/so101-pick-place-dp) 和[配套规则](https://huggingface.co/happinessss/so101-pick-place-dp/tree/main/rules) | 2 帧观测、16 步预测窗口，真机运行时使用 DDIM-16、15 步动作窗口和 RTC |
| π₀.₅ | [10k](https://huggingface.co/happinessss/so101-pick-place-pi05) | 单帧观测、50 步预测窗口、冻结视觉编码器 |

两个训练视图共享同一批示范，不要跨视图拆分训练集和测试集。每个时间步包含 640 × 480 的 top 和 wrist 两路 RGB 图像，频率 30 Hz。状态与绝对位置目标依次为 shoulder_pan、shoulder_lift、elbow_flex、wrist_flex、wrist_roll 和 gripper。前五维单位为度，夹爪单位为开合百分比。示范中记录的动作在执行时可能受每步限幅影响。

训练配置保存在 [configs](configs)。其中的模型、数据和输出路径已改成可移植写法。历史中间检查点仅保留相关配置、程序和评测记录。这里未保存权重、优化器、随机数状态、私钥、令牌或工作站网络地址。

## 下载与离线检查

先安装 Git LFS 并拉取本仓库的视频。在包含 LeRobot 与 Feetech 支持的 Python 环境中运行。采集机的 LeRobot 版本为 0.7.0，不同版本中的 RTC 和 π₀.₅ 接口可能有差异。

```powershell
git lfs pull
python -m pip install -r requirements.txt
python tools/verify_archive.py
```

数据与权重由 Hugging Face 分发。先下载训练集，再执行需要示范初始姿态的离线测试。下列测试不会启动机械臂。

```powershell
python tools/fetch.py happinessss data
python tools/fetch.py happinessss dp-100k
python tests/test_studio.py
python tests/test_home_gate.py
python tests/test_reverse_return.py
python tests/test_trial_reset.py
```

运行 `python tools/fetch.py happinessss trimmed` 获取 π₀.₅ 使用的裁剪视图。在推理机上运行 `python tools/fetch.py happinessss pi05-10k` 下载到该机用户目录下的 `so101-models/`。也可用 `--dest` 指定目录。

在含 Diffusion Policy 依赖的推理环境中运行 `python tools/check_dp.py`，可用两帧真实观测检查本机 100k 模型。这个检查保留权重配置中的 8 步输出窗口，用 DDIM-16 验证 8 × 6 输出。需复现真机的 15 步设置时，请按下面的方式运行权重包内的测试。

```powershell
Push-Location station/models/so101_dp_100k/pretrained_model
python -m rules.check_policy --data ../../../so101_pick_place_top_wrist_clean50
python -m rules.check_rules --data ../../../so101_pick_place_top_wrist_clean50
Pop-Location
```

早期带规则的 DP 100k 评测从本轮实测收起姿态开始，叠加一段成功起步的相对位移，随后由 DP 接管。RTC 通过前缀约束衔接两次预测。每轮结束后先由人评分，成功则合爪、抬高、后撤并收臂，失败则沿本轮实测路径倒放，最后恢复夹爪。推理与复位代码、起步参考轨迹及测试随模型一起下载。

在支持 π₀.₅ 的推理环境中，以下命令用裁剪版第一帧和上面的英文指令检查分词、相机映射、权重加载和输出。脚本按照全精度权重预留 22 GiB 空闲 CUDA 显存。原推理环境使用 LeRobot 0.6.2、PyTorch 2.7.1 和 Transformers 5.5.4。

```shell
python tools/fetch.py happinessss trimmed
python tools/fetch.py happinessss pi05-10k
python tools/check_pi05.py --data station/so101_pick_place_top_wrist_clean50_trimstart_en
```

[清洗脚本](tools/clean_dual.py) 接收原始数据和一个尚不存在的输出目录，按末段稳定性裁剪、重建元数据并逐帧验证。已有真机数据可通过环境变量 `SO101_REAL_DATA` 指定给复位测试和单独的抓取复位示教功能。

## 早期真机测试归档

[evaluation/runs](evaluation/runs) 保留了 20 个有评分的会话及其原始视频分片、Parquet 和经过脱敏的评分文件。83 条落盘轨迹中有 75 条带结果，39 次成功、36 次失败。仅 [scored_trials.csv](evaluation/scored_trials.csv) 中的记录参与统计。表内的 session 和 episode_index 共同定位一条轨迹。部分批次包含中断或未评分的片段。

测试覆盖多种起步方式、采样参数和延迟补偿配置。做策略比较前应按这些条件分组。原始测试记录仅限本私有仓库，未混入公开训练集。

12 月 15 日的 [联合训练评分表](evaluation/cotrain_trials.csv) 单独保存了去除设备地址后的逐次结果、动作窗口、推理时间和复位状态。该批原视频和本机连接配置未上传。
