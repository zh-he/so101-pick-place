# SO101 Workbench

[Home](../README.md) · [中文](./workbench.zh.md) · [Checkpoints and tests](./experiments.md)

Launch [SO101_Studio.cmd](../SO101_Studio.cmd) from the repository root. The launcher tries `SO101_STATION_PYTHON`, the current user's `anaconda3\envs\lerobot` environment, then `python`.

Use the top-right menu to switch between **中文** and **English**. The app starts in Chinese and remembers your selection. Switching preserves drafts, policy names, task input and replay position. Screenshots use recorded frames and example settings.

## Before connecting

Opening the app lists devices. Keep the workspace clear and power cutoff within reach whenever the motors are enabled. Esc stops commands during a run. The motors may still hold torque.

| Tab | What to do |
|---|---|
| [Devices](./en/station-devices.png) | Enter both ports and device IDs. Check the two USB views, then save. |
| [Demos](./en/station-collect.png) | Choose the target count and output folder in [Batch settings](./en/station-collection-settings.png). Preview both views, align the arms and record. Review each take before keeping or discarding it. |
| [Calibration](./en/station-camera.png) | Measure intrinsics, solve extrinsics and check a new board position. Import previous sessions for offline review. |
| [Policies](./en/station-test.png) | Select the model and verify the views. **Load model & enable follower** enables the arm after warm-up. **Start trial** runs the policy. Scoring triggers a return motion. |
| [RUA](./en/station-rua.png) | Replay observations or review and approve a new end-effector trajectory one segment at a time. |

### Devices and joint calibration

- USB indices may change and camera names can be identical. Select two devices and open [Preview & swap](./en/station-pair.png). Look for the table on the left and the gripper on the right. Use **Swap views** if needed. **Use this order** updates the draft. **Save settings** stores the device paths. The preview leaves both arms disconnected.
- When leaving with edits, [Save](./en/station-unsaved.png) applies the draft, **Discard** keeps the previous settings and **Cancel** stays on the page. Validation or write errors leave the draft open.
- **File OK** means the JSON passed format checks. [Manage](./en/station-joint-files.png) lets you choose a file or save a named shortcut. After confirmation, **Check arms** compares motor IDs, offsets and limits against both arms without enabling the motors or writing calibration.
- Recording and testing use the calibration for each device ID. File selections are for inspection only. After a hardware change, use a new ID, support the arm and choose **Calibrate leader** or **Calibrate follower**.

### Camera calibration

Use a plain 12 × 9 checkerboard with 11 × 8 inner corners. Measure the squares first. The original board used 20 mm squares. Vary distance and tilt for each camera's intrinsics. Keep the board fixed during each extrinsic sequence. After moving it for validation, take new overhead reference images before collecting wrist views.

**Import session** copies a session into `station/camera_sessions/` and checks recorded camera and follower identities. In a small window, scroll the step list on the left. Results and photo controls stay below the image. The corner discrepancy measures agreement between views. Check fingertip placement separately. The [older ChArUco utility](../calibration/legacy_charuco.py) and [template](../calibration/so101_board_A4.pdf) use a different board.

## Local or SSH inference

On **Policies**, click [＋ New policy](./en/station-new-policy.png) or open [Inference](./en/station-inference.png) and choose **Save a copy**. Give the policy a name, select a model type and choose where to run it.

- **Local**. Select a complete `pretrained_model` folder or its parent. Include the config, weights, processors and normalization files. π₀.₅ also needs a matching tokenizer and inference environment.
- **Remote SSH**. Enter a trusted SSH alias, remote Python and an absolute or `~/` checkpoint path. **Advanced** exposes the jump host and `PYTHONPATH`. [Browse SSH](./en/station-remote.png) checks the remote directory without loading weights. Inference sends both images and joint state to the server. Robot control stays on the workstation.

**Apply** saves the profile. Check the host and checkpoint shown under the task before connecting. Removing a profile leaves its files intact. Trial count belongs to the batch. Built-in presets can remember a directory separately. Settings live in `station/station.local.json`, excluded from Git. See the [example](../station/station.example.json). Restart after manual edits. Environment variables such as `SO101_FOLLOWER_PORT` override the file.

| Policy | Actions per prediction | Other settings |
|---|---|---|
| ACT | 1–100, capped by the checkpoint | RTC off. Optional temporal ensembling on the local machine. |
| DP | 1–15 | DDIM steps (default 16), RTC and assisted start |
| π₀.₅ | 1–50 | Flow steps (default 10), instruction, RTC and assisted start |

The presets execute up to 15 actions before replanning. Sampling steps control the iterations per prediction. The trained horizon stays fixed. Real-time chunking (RTC) overlaps inference with execution. Assisted start replays relative motion from a demonstration before handing off to the policy.

For local ACT ensembling, open `.\SO101_Studio.cmd --policy-test --act --act-ensemble --act-steps 10` with the app closed. This opens the test tab. The controller combines overlapping forecasts for each step and clears the history between trials or on rejected predictions.

### Review and scoring

Use the [replay controls](./en/station-review.png) in **Demos** or **Policies**. Press Space to pause or play. Drag the timeline or press ← and → to move through the recording. **Overhead** and **Wrist** enlarge one view. **Both** restores the pair.

- **Full res** uses the original 640 × 480 frames. At 30 fps, two cameras use about 3.1 GiB of temporary space per minute of the current take. The workbench releases the cache after review.
- **Sampled preview** shows one frame in six when the cache is unavailable, full or too slow. The saved dataset keeps its original recording rate.
- In **Policies**, scoring starts motion. **Success · Fold arm** closes the gripper, lifts and retracts. **Failure · Retrace path** follows the measured trajectory in reverse, then restores the gripper opening.

### Stored files

| Directory | Contents |
|---|---|
| `station/datasets/` | Default location for accepted demonstrations, one subdirectory per batch |
| `station/camera_sessions/` | Calibration images, parameters and validation errors |
| `station/rollouts/` | Test recordings, states, actions and `sr.json` with scores and inference settings |
| `station/rua_sessions/` | Observations, plans, feedback, `full.mp4` and `motion.mp4` with most waiting removed |

## RUA

Run `.\SO101_Studio.cmd --rua`. Select **Replay** to open `actions.jsonl` or `obsNN.json` offline. The [recorded trajectory](./en/station-rua-preview.png) has no execution button. **Exit replay & connect** starts the separate connection flow.

1. Choose a matching `calibration.json`. The [example](../real2sim2real/stats/calibration.json) describes the original mounting and lacks USB identifiers. Recalibrate if the mounting changed.
2. Enter the task and select **Connect & observe**. After confirmation the app records both views and reads the follower without enabling it. The first connection saves the device bindings.
3. Select **Copy for Codex** and paste into a Codex session with local file access. The latest `request.json` contains the task, paths to both images, state, observation ID and token.
4. Have Codex write `plan.json` alongside the request with matching `obs` and `token`, a `rate` and one to five `eef` targets. Each target gives base-frame X, Y, Z in mm, pitch and roll in degrees, then gripper opening in percent. Base Z = 0 is independent of the tabletop.
5. The workbench shows the plan status and a 75-second countdown. **Ready to preview** indicates a matching file. It never starts execution. On expiry, select **Observe again** and request a fresh plan.
6. Select **Preview EEF**. Check the values, overhead and side views, and physical clearance. The preview cannot detect every obstacle. **Execute segment** requires confirmation under direct supervision.
7. Each segment produces a new observation. After release, plan the return in segments. Support the arm before ending recording.
