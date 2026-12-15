"""Run through the workstation's SSH client. Standard output carries JSON replies."""
import base64
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from PIL import Image
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors

checkpoint = Path.home() / "so101-models/dp-60k"
local_frames = None
if "--shared" in sys.argv:
    from multiprocessing.shared_memory import SharedMemory
    from settings import local_model
    checkpoint = local_model("dp_trimstart_100k" if "--trim" in sys.argv else "so101_dp_100k")
    memory = SharedMemory(name=sys.argv[sys.argv.index("--shared") + 1])
    local_frames = np.ndarray((2,2,480,640,3), dtype=np.uint8, buffer=memory.buf)
if "--checkpoint" in sys.argv:
    checkpoint = Path(sys.argv[sys.argv.index("--checkpoint") + 1]).expanduser()
    if not (checkpoint / "config.json").is_file() and (checkpoint / "pretrained_model").is_dir():
        checkpoint = checkpoint / "pretrained_model"
    settings = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    names = [s+".pos" for s in ("shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll","gripper")]
    if (settings.get("type") != "diffusion" or settings.get("n_obs_steps") != 2
            or (settings.get("action_feature_names") and settings["action_feature_names"] != names)
            or {k:v["shape"] for k,v in settings["input_features"].items()} !=
               {"observation.state":[6],"observation.images.top":[3,480,640],"observation.images.wrist":[3,480,640]}
            or settings.get("use_relative_actions") or settings["output_features"]["action"]["shape"] != [6]):
        raise ValueError("Expected a two-observation SO-101 diffusion policy")
torch.set_num_threads(2)
policy = DiffusionPolicy.from_pretrained(str(checkpoint)).to("cuda").eval()
output_steps = int(sys.argv[sys.argv.index("--output-steps")+1]) if "--output-steps" in sys.argv else 8
if not 1 <= output_steps <= policy.config.horizon - policy.config.n_obs_steps + 1:
    raise ValueError("Requested actions exceed the usable prediction window")
policy.config.n_action_steps = output_steps
fast = "--fast" in sys.argv
if fast:
    from diffusers import DDIMScheduler
    assert tuple(policy.config.resize_shape) == (240, 320)
    policy.diffusion.noise_scheduler = DDIMScheduler.from_config(policy.diffusion.noise_scheduler.config)
    samples = (int(sys.argv[sys.argv.index("--inference-steps") + 1]) if "--inference-steps" in sys.argv
               else 8 if "--ddim8" in sys.argv else 16)
    if not 1 <= samples <= policy.config.num_train_timesteps:
        raise ValueError("DDIM step count exceeds training schedule")
    policy.diffusion.num_inference_steps = samples
pre, post = make_pre_post_processors(policy.config, pretrained_path=str(checkpoint))


class PrefixInpainter:
    """Keep committed targets at the scheduler's current noise level throughout sampling."""
    def __init__(self, policy):
        from safetensors.torch import load_file
        stats = load_file(str(next(checkpoint.glob("*unnormalizer*.safetensors"))), device="cuda")
        self.minimum = stats["action.min"]
        self.span = (stats["action.max"] - self.minimum).clamp_min(1e-8)
        self.model = policy.diffusion
        self.offset = policy.config.n_obs_steps - 1
        self.targets = torch.zeros(1, policy.config.horizon, 6, device="cuda")
        self.mask = torch.zeros_like(self.targets, dtype=torch.bool)

    def set_prefix(self, prefix):
        self.mask.zero_()
        if not prefix:
            return
        values = np.asarray(prefix, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 6 or not 1 <= len(values) < 8 or not np.isfinite(values).all():
            raise ValueError("Invalid RTC action prefix")
        part = slice(self.offset, self.offset + len(values))
        self.targets[:,part] = 2 * (torch.as_tensor(values, device="cuda") - self.minimum) / self.span - 1
        self.mask[:,part] = True

    def sample(self, batch_size, global_cond=None, generator=None, noise=None):
        assert batch_size == 1
        model = self.model
        sched = model.noise_scheduler
        seed = torch.randn(self.targets.shape, device="cuda", generator=generator) if noise is None else noise
        x = seed
        sched.set_timesteps(model.num_inference_steps)
        for t in sched.timesteps:
            alpha = float(sched.alphas_cumprod[int(t)])
            known = alpha**0.5 * self.targets + (1-alpha)**0.5 * seed
            x = torch.where(self.mask, known, x)
            step = torch.full((1,), int(t), dtype=torch.long, device=x.device)
            eps = model.unet(x, step, global_cond=global_cond)
            x = sched.step(eps, t, x, generator=generator).prev_sample
        return torch.where(self.mask, self.targets, x)


rtc = PrefixInpainter(policy) if "--rtc" in sys.argv else None
if rtc is not None:
    policy.diffusion.conditional_sample = rtc.sample


class LocalDenoiser:
    """Replay the fixed-shape DDIM graph with fresh observations and noise on CUDA."""
    def __init__(self):
        self.graph = None
        self.enabled = True

    def __call__(self, batch, noise=None):
        if not self.enabled:
            return policy.predict_action_chunk(batch, noise=noise)
        if self.graph is None:
            self.inputs = {key: value.clone() for key,value in batch.items()}
            self.noise = torch.randn((1, policy.config.horizon, 6), device="cuda")
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    policy.predict_action_chunk(self.inputs, noise=self.noise)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    self.result = policy.predict_action_chunk(self.inputs, noise=self.noise)
            except RuntimeError as error:
                print(f"CUDA graph unavailable: {error}", file=sys.stderr)
                self.enabled = False
                return policy.predict_action_chunk(batch, noise=noise)
            self.graph = graph
        for key,value in batch.items():
            self.inputs[key].copy_(value)
        if noise is None:
            self.noise.normal_()
        else:
            self.noise.copy_(noise)
        self.graph.replay()
        return self.result


predict_chunk = LocalDenoiser() if local_frames is not None else policy.predict_action_chunk
def observations(request):
    if local_frames is not None:
        yield from zip(request["states"], local_frames, strict=True)
    elif "clip" in request:
        import av
        with av.open(io.BytesIO(base64.b64decode(request["clip"])), format="h264") as clip:
            for state, frame in zip(request["states"], clip.decode(video=0), strict=True):
                assert (frame.width, frame.height) == (320, 480)
                rgb = frame.to_ndarray(format="rgb24")
                yield state, (rgb[:240], rgb[240:])
    else:
        for obs in request["pair"]:
            rgb = []
            for cam in ("top", "wrist"):
                image = Image.open(io.BytesIO(base64.b64decode(obs[cam]))).convert("RGB")
                assert image.size == ((320, 240) if fast else (640, 480))
                rgb.append(np.array(image))
            yield obs["state"], rgb


print(json.dumps({"ready": True, "checkpoint": str(checkpoint),
                  "horizon": policy.config.horizon,
                  "rtc": rtc is not None,
                  "gpu": torch.cuda.get_device_name(),
                  "sampler": f"DDIM-{policy.diffusion.num_inference_steps}" if fast else "DDPM-100"}), flush=True)
with torch.inference_mode():
    for line in sys.stdin:
        began = time.monotonic()
        request = json.loads(line)
        if rtc is not None:
            rtc.set_prefix(request.get("prefix", []))
        prepared = []
        for state, images in observations(request):
            frame = {"observation.state": torch.tensor(state, dtype=torch.float32)}
            for cam, rgb in zip(("top", "wrist"), images, strict=True):
                frame["observation.images." + cam] = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255)
            prepared.append(pre(frame))
        assert len(prepared) == policy.config.n_obs_steps == 2
        batch = {key: torch.stack([item[key] for item in prepared], dim=1) for key in policy.config.input_features}
        actions = predict_chunk(batch)
        result = torch.stack([post(action[None])[0] for action in actions[0]]).cpu()
        assert result.shape == (output_steps, 6) and torch.isfinite(result).all()
        print(json.dumps({"id": request["id"], "actions": result.tolist(),
                          "server_ms": (time.monotonic()-began)*1000}), flush=True)
