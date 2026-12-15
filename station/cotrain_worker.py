"""One-observation joint-training SO-101 pi0.5, over the training SSH transport."""
import time
import base64
import io
import json
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import draccus
from safetensors.torch import load_model
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.rtc.configuration_rtc import RTCConfig
import lerobot.policies.pi05.processor_pi05  # noqa: F401 - register the checkpoint's state tokenizer

checkpoint = Path(sys.argv[sys.argv.index("--checkpoint") + 1]).expanduser()
steps = int(sys.argv[sys.argv.index("--output-steps") + 1])
if not (checkpoint / "config.json").is_file() and (checkpoint / "pretrained_model").is_dir():
    checkpoint = checkpoint / "pretrained_model"
settings = json.loads((checkpoint / "config.json").read_text())
if settings.pop("type") != "pi05":
    raise ValueError("Expected a pi05 checkpoint")
# Older LeRobot builds configure the tokenizer entirely through the processor.
if "text_tokenizer_name" not in {field.name for field in fields(PI05Config)}:
    settings.pop("text_tokenizer_name", None)
if "--inference-steps" in sys.argv:
    settings["num_inference_steps"] = int(sys.argv[sys.argv.index("--inference-steps") + 1])
    if not 1 <= settings["num_inference_steps"] <= 100:
        raise ValueError("Invalid flow step count")
config = draccus.decode(PI05Config, settings)
rtc = "--rtc" in sys.argv
if rtc:
    config.rtc_config = RTCConfig(enabled=True, mode="guided")
joints = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
if (config.action_feature_names != joints or config.use_relative_actions or config.n_obs_steps != 1
        or not 1 <= steps <= config.chunk_size):
    raise ValueError("Unexpected pi0.5 observation or action configuration")
torch.set_num_threads(2)
policy = PI05Policy(config)
load_model(policy, str(checkpoint / "model.safetensors"), strict=True)
policy.to("cuda").eval().requires_grad_(False)
pre, post = make_pre_post_processors(config, pretrained_path=str(checkpoint),
    preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": str(checkpoint / "tokenizer")}})
print(json.dumps(dict(ready=True, rtc=rtc, rtc_mode="guided" if rtc else "off",
                      gpu=torch.cuda.get_device_name(), checkpoint=str(checkpoint),
                      sampler=f"flow-{config.num_inference_steps}", horizon=config.chunk_size)), flush=True)
# Guided flow sampling enables gradients locally on its noisy action tensor.
previous_actions = previous_commands = None
with torch.no_grad():
    for line in sys.stdin:
        begin = time.perf_counter()
        request = json.loads(line)
        frame = request["observation"]
        batch = {"observation.state": torch.tensor(frame["state"], dtype=torch.float32), "task": request["task"]}
        for cam in ("top", "wrist"):
            rgb = np.array(Image.open(io.BytesIO(base64.b64decode(frame[cam]))).convert("RGB"))
            batch["observation.images." + cam] = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.)
        prefix = request.get("prefix", [])
        overlap = len(prefix)
        guidance = {}
        if overlap:
            offset = steps - overlap
            committed = np.asarray(prefix, dtype=float)
            if (not rtc or previous_commands is None or offset < 1 or committed.shape != (overlap, 6)
                    or not np.allclose(previous_commands[offset:], committed, atol=.01, rtol=0)):
                raise ValueError("RTC queue does not match the previous prediction")
            # The queue is in servo units. Guide the model in its original normalized space,
            # including a fading tail beyond the committed commands when available.
            remaining = previous_actions[:, offset:]
            guidance = dict(prev_chunk_left_over=remaining, inference_delay=overlap,
                            execution_horizon=min(remaining.shape[1], max(overlap, config.rtc_config.execution_horizon)))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            actions = policy.predict_action_chunk(pre(batch), **guidance)
        result = post(actions[0, :steps].float().clone()).cpu()
        if result.shape != (steps, 6) or not torch.isfinite(result).all():
            raise ValueError("Invalid pi0.5 output")
        if rtc:
            previous_actions = actions.detach()
            previous_commands = result.numpy()
        print(json.dumps({"id": request["id"], "actions": result.tolist(), "guided_prefix_steps": overlap,
                          "server_ms": (time.perf_counter()-begin)*1000}), flush=True)
