# 模型与真机结果

[首页](../README.zh.md) · [English](./experiments.md) · [工作台使用说明](./workbench.zh.md) · [Real2Sim2Real](../real2sim2real/README.zh.md)

## 抓放测试

操作者回放双相机录像后评分。夹爪释放后，方块留在杯内即为成功。复位结果单独记录。下表只统计同一配置下连续完成 10 次评分的批次。短会话不拼接。每次预测后最多执行 15 步。

| 检查点 | 起步 | 采样 | RTC | 各批成功次数 | 合计 |
|---|---|---|---|---|---|
| DP 60k | 规则辅助 | DDIM-16 | 固定前缀 | 4/10、4/10 | 8/20 |
| DP 100k | 规则辅助 | DDIM-16 | 固定前缀 | 7/10 | 7/10 |
| DP Trim 100k | 策略自主 | DDIM-16 | 固定前缀 | 5/10 | 5/10 |
| π₀.₅ 10k，仅真机 | 策略自主 | Flow-10 | 关闭 | 6/10 | 6/10 |
| π₀.₅ 10k，仅真机 | 策略自主 | Flow-10 | 引导式 | 8/10 | 8/10 |
| π₀.₅ 20k，真机与仿真联合训练 | 策略自主 | Flow-10 | 引导式 | 10/10、8/10、10/10 | **28/30** |

早期 DP 的训练示范保留了开头的停顿帧，真机测试时机械臂有时会停在原地。因此，早期测试用成功示范的相对位移辅助起步。DP Trim 使用同一批示范，裁掉开头等待段后重新训练。评分成功后，机械臂抬高并收回。评分失败后，沿本轮实测轨迹返回。

联合训练的 π₀.₅ 在这些批次中成功率最高。各组训练步数、物体摆位和测试条件有差异，仅凭这些结果无法单独估计仿真数据的贡献。ACT 和 RUA 暂无可按相同条件比较的完整批次。

### π₀.₅ 20k 逐次结果（28/30）

28/30 来自真机与仿真数据联合训练的检查点，部署时标记为 `pi05-R2S2R-20k`。下方链接的纯真机 π₀.₅ 10k 权重是另一个检查点；本文档未提供 20k 权重链接。

每行按第 1 到第 10 次尝试排列。`S` 为成功，`F` 为失败。

| 批次 | 会话 | 逐次结果 | 原始记录 |
|---|---|---|---|
| 1 | `rollout_so101_20261215_151022_986681` | `SSSSSSSSSS` | [联合训练记录](../evaluation/cotrain_trials.csv) |
| 2 | `rollout_so101_20261215_154346_640756` | `SSSFSSSFSS` | [联合训练记录](../evaluation/cotrain_trials.csv) |
| 3 | `rollout_so101_20261215_203315_829575` | `SSSSSSSSSS` | [后续评分](../evaluation/additional_trials.csv) |

### 复算结果

从仓库根目录运行 `python tools/verify_cotrain.py`。最后一段会列出 9 个完整批次。前面输出的是按历史归档范围汇总的结果。

- [早期评分](../evaluation/scored_trials.csv)包含 20 个会话、75 条已评分轨迹。[归档目录](../evaluation/runs)共保存 83 条轨迹。
- [早期联合训练记录](../evaluation/cotrain_trials.csv)包含 8 个会话，保留了调试和中断记录，尚未包含最后一批完整测试，因此统计范围与上表不同。
- [后续评分](../evaluation/additional_trials.csv)补充 DP Trim 和联合训练各一批，仅保留评分和配置等必要字段。

以下两帧来自一个短会话中相邻两轮的腕部录像，可用于观察抓取过程。夹爪开度不能直接换算为夹持力。

| 抓空，开度 3.1% | 夹住方块，开度 19.5% |
|---|---|
| ![夹指间没有方块](./grasp-153654-1.png) | ![方块位于夹指之间](./grasp-153654-2.png) |

## 数据和模型

| 资源 | 内容 |
|---|---|
| [主数据集](https://huggingface.co/datasets/happinessss/so101-pick-place) | 50 条示范，去除末尾静止段后共 18,221 帧 |
| [裁剪版数据集](https://huggingface.co/datasets/happinessss/so101-pick-place/tree/pi05-trimstart-en) | 同一批 50 条示范，再裁去开头等待段后共 16,282 帧 |
| [DP 100k](https://huggingface.co/happinessss/so101-pick-place-dp)与[配套规则](https://huggingface.co/happinessss/so101-pick-place-dp/tree/main/rules) | 2 帧观测，预测 16 步 |
| [π₀.₅ 10k](https://huggingface.co/happinessss/so101-pick-place-pi05) | 单帧观测，预测 50 步，冻结视觉编码器 |
| [训练配置](../configs) | ACT、DP Trim 和联合训练 π₀.₅ 的权重需另备 |

划分训练集和验证集时，请按原始示范编号分组，避免不同版本的同一轨迹跨集合出现。顶部和腕部 RGB 图像均为 640 × 480，频率 30 Hz。状态与绝对动作顺序为 `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`。前五维单位为度，最后一维为夹爪开度百分比。

数据集和 π₀.₅ 使用指令 `pick up the object and put it in the storage box`。ACT 和 DP 只接收图像与状态。[清洗脚本](../tools/clean_dual.py)裁掉末尾静止段、重建元数据并验证输出。

## 下载与检查

安装[依赖](../requirements.txt)后从仓库根目录运行。测试使用 Tk、历史观测和模拟运动。可通过 `SO101_REAL_DATA` 为复位测试指定已有数据集。

```powershell
python -m unittest discover -s tests -q
python tools/fetch.py happinessss data
python tests/test_reverse_return.py
python tests/test_trial_reset.py
```

历史视频使用 [Git LFS](https://git-lfs.com/)。如需核对早期归档，依次运行 `git lfs pull` 和 `python tools/verify_archive.py`。只使用工作台可以跳过历史视频。

### 模型验证

请在与检查点兼容的推理环境中运行。DP 检查使用两帧历史观测，验证权重配置中的 8 × 6 输出。配套规则中的测试用于检查真机部署时的 15 步设置。

```powershell
python tools/fetch.py happinessss dp-100k
python tools/check_dp.py
Push-Location station/models/so101_dp_100k/pretrained_model
python -m rules.check_policy --data ../../../so101_pick_place_top_wrist_clean50
python -m rules.check_rules --data ../../../so101_pick_place_top_wrist_clean50
Pop-Location
```

π₀.₅ 检查使用裁剪版首帧，验证 50 × 6 输出。原推理环境使用 LeRobot 0.6.2、PyTorch 2.7.1 和 Transformers 5.5.4。脚本要求 CUDA 空闲显存至少 22 GiB。

```shell
python tools/fetch.py happinessss trimmed
python tools/fetch.py happinessss pi05-10k
python tools/check_pi05.py --data station/so101_pick_place_top_wrist_clean50_trimstart_en
```

下载时可用 `--dest` 指定目录。运行 `python tools/check_studio.py cotrain` 可用合成观测检查预设。参数可换为本机的 `act`、`dp`、`legacy`，或通过 SSH 运行的 `pi05`、`cotrain`、`dp60`。该检查会加载模型，无需机械臂。

直连联合训练服务器时，在[本机配置](../station/station.example.json)中填写 `cotrain_host` 主机别名，`cotrain_via` 留空。设置 `cotrain_python`、`cotrain_checkpoint`，按需填写 `cotrain_pythonpath`。把 `default_policy` 设为 `cotrain` 可默认选中联合训练，也可运行 `.\SO101_Studio.cmd --policy-test --cotrain`。
