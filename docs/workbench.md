# SO-101 Workbench

[Home](../README.md) · [中文](./workbench.zh.md) · [Checkpoints and tests](./experiments.md)

Use the [Windows launcher](../SO101_Studio.cmd) from the repository root. It tries `SO101_STATION_PYTHON`, the current user's `anaconda3\envs\lerobot` environment, then `python`. The interface is in Chinese. The screenshots show recorded camera frames and example settings.

## Before connecting

Opening the app lists devices. Keep the workspace clear and power cutoff within reach whenever the motors are enabled. Esc can stop commands while the motors still hold torque.

| Tab | What to do |
|---|---|
| [设备校准 · Devices](./station-devices.png) | Enter both COM ports and device IDs. Bind the two USB cameras and save. |
| [示范采集 · Collection](./station-collect.png) | Select the target count and output directory in [批次设置](./station-collection-settings.png). Preview both views, align the arms and record. Review each take before keeping or discarding it. |
| [相机标定 · Camera calibration](./station-camera.png) | Capture intrinsics, solve extrinsics and check a new board position. Import an old session for offline review. |
| [策略测试 · Policy testing](./station-test.png) | Choose a policy and verify the views. Connecting enables the follower after model warm-up. Start each trial separately. [Grading a replay](./station-review.png) triggers the return motion. |
| [RUA · End-effector control](./station-rua.png) | Review recorded observations or generate, preview and approve one segment at a time. |

The overhead view is on the left, the wrist view on the right. Two cameras can have the same display name. Windows may change their USB indices, so the app stores device paths. Use **实时预览** on the collection or testing page to check the assignment.

### Device settings and joint calibration

- On leaving the device page with edits, [保存](./station-unsaved.png) saves them, **放弃** keeps the previous settings and **取消** stays on the page. If validation or writing fails, the draft stays open.
- **格式通过** means that a JSON file passed format checks. [管理](./station-joint-files.png) lets you choose a file or save a shortcut by name. **核对实机** reads IDs, offsets and ranges from both arms after confirmation. It does not enable motors or write calibration.
- Collection and testing use each device ID's calibration file. Changing a read-only selection has no effect on either. After a hardware change, use a fresh ID, support the arm and choose **校准主臂** or **校准从臂** to recalibrate.

### Camera calibration

Use a plain 12 × 9 checkerboard with 11 × 8 inner corners. Measure the squares first. The original board used 20 mm squares. Vary distance and tilt for each camera's intrinsics. Keep the board fixed during each extrinsic sequence. After moving it for validation, take new overhead reference images before collecting wrist views.

**导入历史批次** copies a session into `station/camera_sessions/`. It checks the camera and follower identities where available. The corner discrepancy measures agreement between views. Check fingertip placement separately. The [older ChArUco utility](../calibration/legacy_charuco.py) and [template](../calibration/so101_board_A4.pdf) use a different board.

## Local or SSH inference

Choose **＋ 新建策略…** in the selector or **另存为新策略** in [推理设置](./station-inference.png). Give the policy a name and choose its family and location.

- [Local](./station-new-policy.png) — Select a complete `pretrained_model` folder or its parent. Include the model config, weights, processors and normalization files. π₀.₅ also needs a matching tokenizer and inference environment.
- [SSH](./station-remote.png) — Enter a trusted SSH host alias, remote Python and an absolute or `~/` checkpoint path. **高级** exposes the jump host and `PYTHONPATH`. Browsing lists directories. Inference sends the two images and joint state to that server. Robot control stays on the workstation.

**应用设置** saves a named profile. Removing a profile leaves its files intact. Trial count belongs to the batch. Built-in presets can remember a directory separately. Settings live in `station/station.local.json`, excluded from Git. See the [example](../station/station.example.json). Restart after manual edits. Environment variables such as `SO101_FOLLOWER_PORT` override the file.

| Policy | Actions per prediction | Other settings |
|---|---|---|
| ACT | 1–100, capped by the checkpoint | RTC off. Optional temporal ensembling on the local machine. |
| DP | 1–15 | DDIM steps (default 16), RTC and assisted start |
| π₀.₅ | 1–50 | Flow steps (default 10), instruction, RTC and assisted start |

The presets execute up to 15 actions before replanning. Sampling steps control the iterations per prediction. The trained horizon stays fixed. Real-time chunking (RTC) overlaps inference with execution. Assisted start replays relative motion from a demonstration before handing off to the policy.

For local ACT ensembling, open `.\SO101_Studio.cmd --policy-test --act --act-ensemble --act-steps 10` with the app closed. This opens the test tab. The controller combines overlapping forecasts for each step and clears the history between trials or on rejected predictions.

### Stored files

| Directory | Contents |
|---|---|
| `station/datasets/` | Default location for accepted demonstrations, one subdirectory per batch |
| `station/camera_sessions/` | Calibration images, parameters and validation errors |
| `station/rollouts/` | Test recordings, states, actions and `sr.json` with scores and inference settings |
| `station/rua_sessions/` | Observations, plans, feedback, `full.mp4` and `motion.mp4` with most waiting removed |

## RUA

Run `.\SO101_Studio.cmd --rua`. Use **回看观测** to open `actions.jsonl` or `obsNN.json` offline. [Replay previews](./station-rua-preview.png) have no execution button.

1. Choose a matching `calibration.json`. The [example](../real2sim2real/stats/calibration.json) describes the original mounting and lacks USB identifiers. Recalibrate if the mounting changed.
2. Enter the task and select **连接并观察**. After confirmation the app records both views and reads the follower without enabling it. The first connection saves the device bindings.
3. Use **复制给 Codex** and paste into a Codex session with local file access. This is a manual handoff. The latest `request.json` contains the task, paths to both images, state, observation ID and token.
4. Write `plan.json` alongside the request with matching `obs` and `token`, a `rate` and one to five `eef` targets. Each target gives base-frame X, Y, Z in mm, pitch and roll in degrees, then gripper opening in percent. Base Z = 0 is independent of the tabletop.
5. Select **预览 EEF**. Check the numbers, overhead and side views, and actual clearance. Only approve a segment under direct supervision. The preview cannot detect every obstacle. Observations expire after 75 seconds. Refresh and regenerate a plan when needed.
6. Each segment produces a new observation. After release, plan the return to the initial pose in segments. Support the arm before ending recording.
