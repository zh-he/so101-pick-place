"""Offline smoke test using the first pair of paired-camera observations. No robot access."""
import argparse
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
import av
import pyarrow.parquet as pq
import torch
from diffusers import DDIMScheduler
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors

STATION = Path(__file__).resolve().parents[1] / "station"


def load_pair(data):
    states = pq.read_table(data / "data", columns=["observation.state"])
    frames = [
        {"observation.state": torch.tensor(states["observation.state"][i].as_py(), dtype=torch.float32)}
        for i in range(2)
    ]
    for name in ("observation.images.top", "observation.images.wrist"):
        with av.open(str(next((data / "videos" / name).rglob("*.mp4")))) as stream:
            for obs, frame in zip(frames, stream.decode(video=0)):
                rgb = torch.from_numpy(frame.to_ndarray(format="rgb24"))
                obs[name] = rgb.permute(2, 0, 1).float().div_(255)
    return frames


def check(data, checkpoint):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = DiffusionPolicy.from_pretrained(str(checkpoint), device=device).to(device).eval()
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    policy.diffusion.noise_scheduler = DDIMScheduler.from_config(policy.diffusion.noise_scheduler.config)
    policy.diffusion.num_inference_steps = 16
    prepared = [pre(obs) for obs in load_pair(data)]
    batch = {
        key: torch.stack([frame[key] for frame in prepared], dim=1)
        for key in policy.config.input_features
    }
    with torch.inference_mode():
        chunk = policy.predict_action_chunk(batch)
        result = torch.stack([post(action[None])[0] for action in chunk[0]]).cpu()
    assert result.shape == (8, 6) and torch.isfinite(result).all()
    print("DDIM-16", device, tuple(result.shape), "finite actions")


if __name__ == "__main__":
    torch.set_num_threads(4)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=STATION / "so101_pick_place_top_wrist_clean50")
    cli.add_argument("--checkpoint", type=Path, default=STATION / "models/so101_dp_100k/pretrained_model")
    args = cli.parse_args()
    check(args.data, args.checkpoint)
