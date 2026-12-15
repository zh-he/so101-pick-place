"""ACT per-observation replanning. Use the full checkpoint without downloading a backbone."""
import argparse
import json
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import sys
import time

import numpy as np
import torch
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.configs.policies import PreTrainedConfig

parser = argparse.ArgumentParser()
parser.add_argument("--shared", required=True)
parser.add_argument("--fast", action="store_true")
parser.add_argument("--output-steps", type=int, required=True)
args = parser.parse_args()
from settings import local_model
checkpoint = local_model("act_trimstart_100k")
torch.set_num_threads(2)
config = PreTrainedConfig.from_pretrained(str(checkpoint))
if config.type != "act" or config.n_obs_steps != 1 or not 1 <= args.output_steps <= config.chunk_size:
    raise ValueError("Incompatible ACT configuration")
config.pretrained_backbone_weights = None
policy = ACTPolicy.from_pretrained(str(checkpoint), config=config, strict=True).to("cuda").eval()
pre, post = make_pre_post_processors(config, pretrained_path=str(checkpoint))
memory = SharedMemory(name=args.shared)
images = np.ndarray((2,2,480,640,3), dtype=np.uint8, buffer=memory.buf)
print(json.dumps(dict(ready=True, checkpoint=str(checkpoint), gpu=torch.cuda.get_device_name(),
                      sampler="ACT", horizon=config.chunk_size, rtc=False, rtc_mode="off")), flush=True)
try:
    with torch.inference_mode():
        for line in sys.stdin:
            began = time.perf_counter()
            request = json.loads(line)
            if request.get("prefix"):
                raise ValueError("ACT does not use RTC")
            state = torch.tensor(request["states"][-1], dtype=torch.float32)
            if state.shape != (6,) or not torch.isfinite(state).all():
                raise ValueError("Invalid robot state")
            batch = {"observation.state": state}
            for cam, rgb in zip(("top","wrist"), images[-1], strict=True):
                batch["observation.images."+cam] = torch.from_numpy(rgb).permute(2,0,1).float().div_(255)
            chunk = policy.predict_action_chunk(pre(batch))
            result = post(chunk[0,:args.output_steps].clone()).cpu()
            if result.shape != (args.output_steps,6) or not torch.isfinite(result).all():
                raise ValueError("Invalid ACT output")
            print(json.dumps(dict(id=request["id"], actions=result.tolist(),
                                  server_ms=(time.perf_counter()-began)*1000)), flush=True)
finally:
    memory.close()
