# Models and hardware results

[Home](../README.md) · [中文](./experiments.zh.md) · [User guide](./workbench.md) · [Real2Sim2Real](../real2sim2real/README.md)

## Pick and place

An operator reviewed both camera feeds after each trial. A success means the block stayed in the cup after release. Reset is recorded separately. The table includes whole sessions of ten consecutive scored trials with unchanged settings. Partial sessions are never combined. All rows used 15 actions per prediction.

| Checkpoint | Start | Sampler | RTC | Successful trials per batch | Total |
|---|---|---|---|---|---|
| DP 60k | Assisted | DDIM-16 | Fixed prefix | 4/10, 4/10 | 8/20 |
| DP 100k | Assisted | DDIM-16 | Fixed prefix | 7/10 | 7/10 |
| DP Trim 100k | Policy | DDIM-16 | Fixed prefix | 5/10 | 5/10 |
| π₀.₅ 10k, real only | Policy | Flow-10 | Off | 6/10 | 6/10 |
| π₀.₅ 10k, real only | Policy | Flow-10 | Guided | 8/10 | 8/10 |
| π₀.₅ 20k, real + sim | Policy | Flow-10 | Guided | 10/10, 8/10, 10/10 | **28/30** |

The original DP demonstrations included an initial pause. The policy sometimes stayed still, so early tests used relative motion from a successful demonstration to start. DP Trim used the same demonstrations with the initial wait removed. A successful trial triggers a lift and return. A failed trial retraces the measured path.

The co-trained model had the most successes per ten trials. Training duration, object placement and test conditions varied. The scores cannot isolate the effect of simulated data. ACT and RUA have no comparable complete batch here.

### Trial-by-trial results for π₀.₅ 20k (28/30)

The 28/30 result comes from the real + sim co-trained checkpoint, deployed as `pi05-R2S2R-20k`. The linked real-only π₀.₅ 10k weights are a separate checkpoint; the 20k weights are not linked here.

Each sequence is ordered from trial 1 to trial 10. `S` = success; `F` = failure.

| Batch | Session | Outcomes | Trial log |
|---|---|---|---|
| 1 | `rollout_so101_20261215_151022_986681` | `SSSSSSSSSS` | [Co-training trials](../evaluation/cotrain_trials.csv) |
| 2 | `rollout_so101_20261215_154346_640756` | `SSSFSSSFSS` | [Co-training trials](../evaluation/cotrain_trials.csv) |
| 3 | `rollout_so101_20261215_203315_829575` | `SSSSSSSSSS` | [Additional trials](../evaluation/additional_trials.csv) |

### Reproduce the counts

From the repository root, run `python tools/verify_cotrain.py`. The final section prints the nine complete sessions. Earlier sections describe separate historical snapshots.

- [Early trials](../evaluation/scored_trials.csv) cover 75 scored trajectories in 20 sessions. [Archived files](../evaluation/runs) include 83 saved trajectories.
- [First eight co-training sessions](../evaluation/cotrain_trials.csv) include short debugging runs and interruptions. That snapshot predates the last complete batch. Its denominator differs from the table above.
- [Later trials](../evaluation/additional_trials.csv) add one DP Trim session and one co-training session. Only selected score and configuration fields are included.

The two wrist frames below come from consecutive trials in a short session. They illustrate a missed grasp and a successful grasp. Jaw opening helps locate the grasp in a recording but does not measure force.

| Missed grasp, 3.1% open | Holding the block, 19.5% open |
|---|---|
| ![Closed gripper without the block](./grasp-153654-1.png) | ![Block between the fingers](./grasp-153654-2.png) |

## Data and checkpoints

| Resource | Contents |
|---|---|
| [Main dataset](https://huggingface.co/datasets/happinessss/so101-pick-place) | 50 demonstrations, 18,221 frames after trimming the end |
| [Trimmed dataset](https://huggingface.co/datasets/happinessss/so101-pick-place/tree/pi05-trimstart-en) | Same 50 demonstrations, 16,282 frames after also trimming the start |
| [DP 100k](https://huggingface.co/happinessss/so101-pick-place-dp) and [rules](https://huggingface.co/happinessss/so101-pick-place-dp/tree/main/rules) | Two observations, 16-step prediction horizon |
| [π₀.₅ 10k](https://huggingface.co/happinessss/so101-pick-place-pi05) | One observation, 50-step horizon, frozen vision encoder |
| [Training configs](../configs) | ACT, DP Trim and co-trained π₀.₅ weights must be supplied separately |

Split by original episode to avoid sharing examples across training and validation. Each sample contains overhead and wrist RGB frames at 640 × 480 and 30 Hz. State and absolute action order is `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`. The first five values are degrees, the last is percent open.

The dataset and π₀.₅ use `pick up the object and put it in the storage box`. ACT and DP consume images and state. [clean_dual.py](../tools/clean_dual.py) trims trailing pauses, rebuilds metadata and checks the output.

## Download and check

Run these from the repository root after installing the [station dependencies](../requirements.txt). The tests use Tk, recorded observations and simulated movement. `SO101_REAL_DATA` can point the reset tests at an existing dataset.

```powershell
python -m unittest discover -s tests -q
python tools/fetch.py happinessss data
python tests/test_reverse_return.py
python tests/test_trial_reset.py
```

[Git LFS](https://git-lfs.com/) is needed for historical video files. Use `git lfs pull` and `python tools/verify_archive.py` to verify the early archive. The station can run without those videos.

### Model checks

Use an inference environment compatible with the chosen checkpoint. The DP check reads a pair of recorded frames and checks the saved 8 × 6 output. The separate rules package tests the 15-step deployment settings.

```powershell
python tools/fetch.py happinessss dp-100k
python tools/check_dp.py
Push-Location station/models/so101_dp_100k/pretrained_model
python -m rules.check_policy --data ../../../so101_pick_place_top_wrist_clean50
python -m rules.check_rules --data ../../../so101_pick_place_top_wrist_clean50
Pop-Location
```

The π₀.₅ check uses the first trimmed frame and checks a 50 × 6 output. The original inference environment used LeRobot 0.6.2, PyTorch 2.7.1 and Transformers 5.5.4. The script checks for 22 GiB of free CUDA memory.

```shell
python tools/fetch.py happinessss trimmed
python tools/fetch.py happinessss pi05-10k
python tools/check_pi05.py --data station/so101_pick_place_top_wrist_clean50_trimstart_en
```

Use `--dest` on a download to override its location. For a configured preset, run `python tools/check_studio.py cotrain` with synthetic observations. Choose `act`, `dp` or `legacy` for local presets, `pi05`, `cotrain` or `dp60` for SSH. This test loads the model and needs no robot.

For direct SSH co-training inference, set `cotrain_host` to a trusted alias and leave `cotrain_via` empty. Set `cotrain_python`, `cotrain_checkpoint`, optional `cotrain_pythonpath` and `default_policy` = `cotrain` in the [local configuration](../station/station.example.json). Start with `.\SO101_Studio.cmd --policy-test --cotrain`.
