# SO-101 Pick and Place

[中文 README](./README.zh.md)

Train and test an SO-101 robot arm to pick up a purple block and drop it into a black cup. The Windows app uses an overhead camera and a wrist camera.

[Demo](./docs/SO101_demo_30_top_wrist.mp4) · [Screenshot](./docs/en/station-test.png) · [Dataset](https://huggingface.co/datasets/happinessss/so101-pick-place)

## Features

- Calibrate both arms and cameras
- Record two views at 30 fps and review them frame by frame
- Run ACT, Diffusion Policy (DP) or π₀.₅ locally or over SSH
- Preview and confirm end-effector targets with a Robot-Use Agent (RUA)
- Generate simulated demonstrations in MuJoCo for Real2Sim2Real co-training

## Quick Start

Use Windows with Python 3.12 and Tk.

```powershell
git clone https://github.com/zh-he/so101-pick-place.git
cd so101-pick-place
python -m pip install -r requirements.txt
$env:SO101_STATION_PYTHON = (Get-Command python).Source
.\SO101_Studio.cmd
```

Select **English** in the top right. The app remembers your language.

Open **Devices** to set the ports and IDs. Check the two views with **Preview & swap**, then save. In **Policies**, loading a model enables the follower. Scoring a trial starts the return motion.

## Results

π₀.₅ trained on 50 real and 500 simulated demonstrations succeeded in **28 of 30** hardware trials across three complete batches (10/10, 8/10, 10/10). Object positions and test conditions varied.

[User guide](./docs/workbench.md) · [Models and results](./docs/experiments.md) · [Real2Sim2Real](./real2sim2real/README.md)
