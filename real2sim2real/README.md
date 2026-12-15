# Real2Sim2Real

[Home](../README.md) · [中文](./README.zh.md) · [Hardware results](../docs/experiments.md)

Recreate 50 recorded SO-101 setups in MuJoCo, generate pick-and-place trajectories, then train π₀.₅ on real and simulated demonstrations. This folder starts from reconstructed scenes. It includes the Real2Worlds2Real object meshes, tabletop textures, camera and kinematic parameters, generation scripts and training recipe. Supply the real dataset, base checkpoint and training environment separately.

![Real and simulated views of layout 4 from approach to release](../docs/twin-04.jpg)

Each column shows the same task phase. From top to bottom, the rows show real overhead, simulated overhead, real wrist and simulated wrist images. Differences remain in the cup rim, arm lighting and gripper occlusion.

## Geometry

- [Calibration](./stats/calibration.json) and the [camera model](./so101cal.py) use OpenCV axes, metres and radians. `T_A_B` maps points from B to A. The overhead camera is fixed to the base frame and the wrist camera to `gripper_frame_link`. Each camera used 40 intrinsic images. The board stayed fixed within each hand-eye sequence.
- For a separate board position, the median of four per-pose median 3D corner discrepancies was 4.46 mm. The largest discrepancy was 8.78 mm. These values measure agreement between views. Fingertip accuracy needs a separate test.
- The [station settings](./station_common.py) place the 415 × 295 mm mat at z = −0.0506 m in the original frame. Simulated wrist roll subtracts 90° from LeRobot's reading and adjusts the camera mount accordingly. The [kinematic corrections](./kinematic_correction.json) belong to simulation only. Never write them to the servos.
- The [scene index](./scenes/index.json) matches the [initial states](./real_start_states.json). Approximate bounding boxes are 33.51 × 30.19 × 28.64 mm for the block and 87.12 × 87.12 × 88.71 mm for the cup. Separate colliders leave the cup hollow. See the [SO-101 model and license](./assets/so101/README.md).
- Initial joint noise has a standard deviation of 2°. The block and cup start within ±40 mm and ±20 mm per horizontal axis respectively. Camera translation noise has a standard deviation of 4 mm. Rotation noise is 0.6° overhead and 1.5° at the wrist.

## Generate demonstrations

Start at the repository root in a separate Python 3.12 environment. Windows uses the default OpenGL backend. On headless Linux, configure EGL and set `MUJOCO_GL=egl`.

```shell
python -m pip install -r requirements.txt mujoco==3.4.0 scipy
python tools/verify_cotrain.py
python tools/fetch.py happinessss trimmed
cd real2sim2real
python gen_station.py scenes local/smoke --only 4 --per-run 1 --workers 1 --no-merge
```

Check `local/smoke/gen_stats.json` and both videos under `local/smoke/parts/ep04/dataset`. Use a fresh output directory for the full run. Reduce the worker count if GPU memory is limited.

```shell
python gen_station.py scenes local/gen_v1 --per-run 10 --workers 8 --seed 0 --name so101_station_sim_v1 --no-merge
python merge_cotrain.py ../station/so101_pick_place_top_wrist_clean50_trimstart_en local/gen_v1 local/cotrain --real-copies 3
```

Only successful trajectories are saved. `--no-merge` keeps the per-scene datasets for the co-training merge. The generator fails if a scene falls short. Rendering, physics and encoder versions can affect counts.

| Source | Unique trajectories | Training entries | Frames | Frame share |
|---|---:|---:|---:|---:|
| Trimmed real data | 50 | 150 | 48,846 | 24.26% |
| Successful simulation runs | 500 | 500 | 152,484 | 75.74% |
| Total | 550 | 650 | 201,330 | 100% |

The [generator](./stats/gen_stats.json) made 934 attempts, missed the target 390 times and found no reachable grasp 44 times. Its 53.5% success rate describes the simulated expert. The [merged dataset](./stats/cotrain_provenance.json) stores the three copies of real demonstrations at indices 0–149 and simulation at 150–649. Group all copies and corresponding scenes by source demonstration when splitting the data.

## Train and deploy

Run [train.sh](./train.sh) from this folder on a Linux CUDA system with a compatible `lerobot-train`, cached tokenizer and local base model. Check the [training config](../configs/pi05-cotrain-20k/train_config.json) and use a new output path.

```bash
export DS_ROOT="$PWD/local/cotrain"
export PI05_BASE="$HOME/so101-models/pi05-base"
export OUT="$PWD/local/run-20k"
bash train.sh
```

The original RTX PRO 6000 run used 20,000 steps, batch size 32, a frozen vision encoder, FP32 weights and BF16 mixed precision. The overhead and wrist views map to `base_0_rgb` and `left_wrist_0_rgb` respectively.

Point `cotrain_checkpoint` at the exported checkpoint with its matching tokenizer. From the repository root, run `python tools/check_studio.py cotrain` with synthetic observations before following the [workbench guide](../docs/workbench.md). Hardware trials used Flow-10, a 50-step horizon, up to 15 executed steps, guided RTC and a policy-only start. See [scores and evaluation criteria](../docs/experiments.md).
