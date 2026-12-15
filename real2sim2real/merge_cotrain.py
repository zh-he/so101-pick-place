"""One LeRobot dataset for co-training: the real recordings (repeated REAL_COPIES times, to set their share of the
samples) followed by the simulated per-twin parts. Run with the training environment's lerobot.

usage: python merge_cotrain.py REAL_ROOT SIM_GEN_DIR OUT_ROOT [--real-copies 3] [--name so101_cotrain_v1]
"""
import argparse, json, shutil
from pathlib import Path
from lerobot.datasets.aggregate import aggregate_datasets

ap = argparse.ArgumentParser(); ap.add_argument("real"); ap.add_argument("sim"); ap.add_argument("out")
ap.add_argument("--real-copies", type=int, default=3); ap.add_argument("--name", default="so101_cotrain_v1")
a = ap.parse_args()
real = Path(a.real); out = Path(a.out)
parts = []
for d in sorted(Path(a.sim).glob("parts/ep*/dataset")):
    info = json.loads((d / "meta/info.json").read_text())
    if info["total_episodes"] > 0: parts.append((d, info))
rinfo = json.loads((real / "meta/info.json").read_text())
roots = [real] * a.real_copies + [d for d, _ in parts]
ids = [f"local/real_copy{i}" for i in range(a.real_copies)] + [f"local/{d.parent.name}" for d, _ in parts]
if out.exists(): raise FileExistsError(out)
if a.real_copies < 1 or not parts: raise ValueError("No real copies or no simulated shards")
if a.real_copies == 3 and (len(parts) != 50 or rinfo["total_episodes"] != 50 or any(i["total_episodes"] != 10 for _, i in parts)):
    raise ValueError("The 3x benchmark needs 50 demos and 10 episodes per scene for all 50 scenes")
for path, meta in parts:
    if meta['fps'] != rinfo['fps']: raise ValueError(f"FPS mismatch: {path}")
    for field in ('action','observation.state','observation.images.top','observation.images.wrist'):
        for attr in ('dtype','shape','names'):
            if meta['features'][field].get(attr) != rinfo['features'][field].get(attr):
                raise ValueError(f"Mismatch: {path}, {field}, {attr}")
aggregate_datasets(ids, f"local/{a.name}", roots=roots, aggr_root=out)
info = json.loads((out / "meta/info.json").read_text())
n_real_ep, n_real_fr = rinfo["total_episodes"] * a.real_copies, rinfo["total_frames"] * a.real_copies
n_sim_ep, n_sim_fr = sum(i["total_episodes"] for _, i in parts), sum(i["total_frames"] for _, i in parts)
prov = {"name": a.name, "real_root": str(real), "real_copies": a.real_copies, "sim_gen_dir": str(a.sim),
        "episodes": {"real (with copies)": [0, n_real_ep - 1], "sim": [n_real_ep, n_real_ep + n_sim_ep - 1]},
        "frames": {"real (with copies)": n_real_fr, "sim": n_sim_fr, "total": info["total_frames"]},
        "real_share_of_samples": round(n_real_fr / (n_real_fr + n_sim_fr), 3),
        "sim_parts": [{"twin_of_real_episode": int(d.parent.name[2:]), "episodes": i["total_episodes"], "frames": i["total_frames"]} for d, i in parts]}
assert info["total_frames"] == n_real_fr + n_sim_fr and info["total_episodes"] == n_real_ep + n_sim_ep, (info["total_frames"], n_real_fr, n_sim_fr)
(out / "cotrain_provenance.json").write_text(json.dumps(prov, indent=1))
print({k: v for k, v in prov.items() if k != "sim_parts"})
print("tasks:", (out / "meta").glob("tasks*").__next__())
