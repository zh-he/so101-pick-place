# SO-101 双相机抓取与放置

用 SO-101 从桌垫上抓起方块，放入收纳容器。这里保存了双相机采集与审核程序、Diffusion Policy 和 π₀.₅ 的推理代码、训练参数，以及真机试验的轨迹与人工评分。采集和试验界面使用 Windows、Tkinter 和 LeRobot。

| 俯视相机 | 腕部相机 |
| --- | --- |
| ![俯视](docs/episode24_top_native.png) | ![腕部](docs/episode24_wrist_native.png) |

[示范视频](docs/SO101_demo_30_top_wrist.mp4) · [测试记录](evaluation/scored_trials.csv) · [相机标定脚本](calibration/so101_calibrate.py)

## 数据和模型

采集、清洗、两个公开数据版本和 π₀.₅ 推理统一使用下面的任务指令。请保留小写和空格，末尾无标点。DP 只接收图像和关节状态。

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

## 离线检查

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

100k 评测从本轮实测收起姿态开始，叠加一段成功起步的相对位移，随后由 DP 接管。RTC 通过前缀约束衔接两次预测。每轮结束后先由人评分，成功则合爪、抬高、后撤并收臂，失败则沿本轮实测路径倒放，最后恢复夹爪。推理与复位代码、起步参考轨迹及测试随模型一起下载。

在支持 π₀.₅ 的推理环境中，以下命令用裁剪版第一帧和上面的英文指令检查分词、相机映射、权重加载和输出。脚本按照全精度权重预留 22 GiB 空闲 CUDA 显存。原推理环境使用 LeRobot 0.6.2、PyTorch 2.7.1 和 Transformers 5.5.4。

```shell
python tools/fetch.py happinessss trimmed
python tools/fetch.py happinessss pi05-10k
python tools/check_pi05.py --data station/so101_pick_place_top_wrist_clean50_trimstart_en
```

## 工作站

- [采集与审核](station/so101_review_gui.py) 支持逐条回看、接受或重录。相机、串口、机器人 ID、每步限幅在 [record_so101.py](station/record_so101.py) 和 [so101_follow_trial.py](station/so101_follow_trial.py) 中。录制数据留在本地。
- [数据清洗](tools/clean_dual.py) 接收原始 50 条双相机数据目录与一个尚不存在的目标目录。它按末段稳定性裁剪、重建元数据并逐帧验证。
- [策略推理](station/so101_dp60k.py) 支持本机 DP 和 SSH 工作站。若本机 DP 使用另一套环境，用 `SO101_DP_PYTHON` 指定其 Python 可执行文件。远端需提供 Python 和兼容的 LeRobot，设置 `SO101_SSH_HOST` 为自己的 SSH 别名，`SO101_REMOTE_PYTHON` 为远端解释器。模型通过远程进程加载。
- [标定工具](calibration) 包含 A4 标定板与双相机标定代码。运行 `python calibration/so101_calibrate.py --help` 查看采集流程。文件不含这台机器的实测内外参。
- 采集与评测前，请在当前硬件上确认串口、关节方向、相机顺序、标定和工作区。复位轨迹属于原工作站的特定布局。切勿直接将其应用到未经核对的设备。

## 真机测试归档

[evaluation/runs](evaluation/runs) 保留了 20 个有评分的会话及其原始视频分片、Parquet 和经过脱敏的评分文件。83 条落盘轨迹中有 75 条带结果，39 次成功、36 次失败。仅 [scored_trials.csv](evaluation/scored_trials.csv) 中的记录参与统计。表内的 session 和 episode_index 共同定位一条轨迹。部分批次包含中断或未评分的片段。

测试覆盖多种起步方式、采样参数和延迟补偿配置。做策略比较前应按这些条件分组。原始测试记录仅限本私有仓库，未混入公开训练集。
