"""Offline pi0.5 load and inference check. Reads one paired frame, never contacts hardware."""
import argparse
from dataclasses import fields
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import av
import draccus
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_model
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
import lerobot.policies.pi05.processor_pi05  # register the state tokenizer


def example(data):
    first = next(iter(sorted((data / "data").rglob("*.parquet"))))
    sample = next(pq.ParquetFile(first).iter_batches(batch_size=1, columns=["observation.state"]))
    state = sample.column(0)[0].as_py()
    frame = {
        "task": "pick up the object and put it in the storage box",
        "observation.state": torch.tensor(state, dtype=torch.float32),
    }
    for cam in ("top", "wrist"):
        key = f"observation.images.{cam}"
        path = next(iter(sorted((data / "videos" / key).rglob("*.mp4"))))
        with av.open(str(path)) as stream:
            rgb = next(stream.decode(video=0)).to_ndarray(format="rgb24")
        assert rgb.shape == (480, 640, 3)
        frame[key] = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255)
    return frame


def check(checkpoint, data):
    torch.set_num_threads(2)
    torch.manual_seed(101)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 22 * 2**30:
        raise RuntimeError("This full-precision offline check expects at least 22 GiB of free CUDA memory")
    frame = example(data)
    settings = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    assert settings.pop("type") == "pi05"
    settings["pretrained_path"] = None
    if "text_tokenizer_name" not in {f.name for f in fields(PI05Config)}:
        settings.pop("text_tokenizer_name", None)
    config = draccus.decode(PI05Config, settings)
    assert (config.n_obs_steps, config.chunk_size, config.num_inference_steps) == (1, 50, 10)
    pre, post = make_pre_post_processors(
        config, pretrained_path=str(checkpoint),
        preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": str(checkpoint / "tokenizer")}},
    )
    batch = pre(frame)
    assert {"observation.images.base_0_rgb", "observation.images.left_wrist_0_rgb"} <= set(batch)
    print("PASS dual camera processor and tokenizer")
    model = PI05Policy(config)
    load_model(model, str(checkpoint / "model.safetensors"), strict=True)
    print("PASS strict weight load")
    model.to("cuda").eval().requires_grad_(False)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        actions = model.predict_action_chunk(batch)
    result = post(actions[0].float().clone()).cpu()
    assert result.shape == (50, 6) and torch.isfinite(result).all()
    print("PASS pi0.5", tuple(result.shape), "finite denormalized actions")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, default=Path.home() / "so101-models/pi05-10k")
    cli.add_argument("--data", type=Path, required=True, help="Trimmed pi05-trimstart-en dataset root")
    args = cli.parse_args()
    check(args.checkpoint.resolve(), args.data.resolve())
