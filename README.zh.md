# SO-101 Pick and Place

[English README](./README.md)

用 SO-101 机械臂抓起紫色方块，放入黑色收纳杯。在 Windows 工作台上，通过顶部和腕部两台相机采集示范、测试策略。

[演示视频](./docs/SO101_demo_30_top_wrist.mp4) · [工作台截图](./docs/station-test.png) · [数据集](https://huggingface.co/datasets/happinessss/so101-pick-place)

## 功能

- 校准主从臂，标定顶部和腕部相机
- 以 30 fps 采集双视角示范，支持逐帧回放与筛选
- 在本机或 SSH 服务器上运行 ACT、扩散策略（DP）或 π₀.₅
- 使用 Robot-Use Agent（RUA）生成末端目标，逐段预览和确认
- 在 MuJoCo 中生成仿真示范，用于 Real2Sim2Real 联合训练

## 快速开始

使用 Windows 和带 Tk 的 Python 3.12 环境。

```powershell
git clone https://github.com/zh-he/so101-pick-place.git
cd so101-pick-place
python -m pip install -r requirements.txt
$env:SO101_STATION_PYTHON = (Get-Command python).Source
.\SO101_Studio.cmd
```

右上角可切换中文和 English，工作台会记住上次选择。

先在「设备校准」中填写串口和设备 ID，用「预览与互换」核对双路画面，再保存配置。「策略测试」中加载模型后会使能从臂，评分后会自动复位。

## 真机结果

用 50 条真机示范和 500 条仿真轨迹联合训练的 π₀.₅，在三个完整批次中分别成功 10/10、8/10 和 10/10，合计 **28/30**。各批次的物体摆位和测试条件有差异。

[工作台使用说明](./docs/workbench.zh.md) · [模型与实验结果](./docs/experiments.zh.md) · [Real2Sim2Real](./real2sim2real/README.zh.md)
