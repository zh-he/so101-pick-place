"""Trim terminal holds in this station's dual-camera v3 dataset. Keep original H.264 packets."""
import hashlib
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
import pyarrow.parquet as pq
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset

source, dest = [Path(v).resolve() for v in sys.argv[1:]]
work = dest.parent
work.mkdir(parents=True, exist_ok=True)
assert not dest.exists()
info = json.loads((source/"meta/info.json").read_text("utf-8"))
cams = [k for k, v in info["features"].items() if v["dtype"] == "video"]
assert len(cams) == 2 and info["total_episodes"] == 50 and info["fps"] == 30
fps = info["fps"]
features = {k: {**info["features"][k], "shape":tuple(info["features"][k]["shape"])}
            for k in ("action", "observation.state", *cams)}
rows = pq.read_table(next((source/"data").rglob("*.parquet")))
episodes = pq.read_table(next((source/"meta/episodes").rglob("*.parquet"))).to_pylist()
assert pq.read_table(source/"meta/tasks.parquet").column("task_index").to_pylist() == [0]
task = "pick up the object and put it in the storage box"
action, state = [np.asarray(rows[k].to_pylist(), np.float32) for k in ("action", "observation.state")]
selected, cuts = [], []
for ep in episodes:
    start, end = ep["dataset_from_index"], ep["dataset_to_index"]
    x = np.column_stack([state[start:end], action[start:end]])
    outside = np.where(np.any(abs(x - np.median(x[-9:], axis=0)) > 1.5, axis=1))[0]
    stable_from = int(outside[-1]+1) if len(outside) else 0
    keep = stable_from + 9 if stable_from > 0 and len(x)-stable_from >= 18 else len(x)
    selected.extend(range(start, start+keep))
    cuts.append(dict(episode=ep["episode_index"], original=len(x), retained=keep, removed=len(x)-keep))
print("CUTS",len(selected), "retained,",len(rows)-len(selected),"removed",flush=True)
hashes = {k:[] for k in cams}
def video_path(root, cam):
    path, = (root/"videos"/cam).rglob("*.mp4")
    return path

with TemporaryDirectory(dir=work) as temp:
    staging = Path(temp)/dest.name
    ds = LeRobotDataset.create("local/"+dest.name, fps, features, root=staging, robot_type=info["robot_type"],
                               streaming_encoding=True, encoder_threads=2,
                               rgb_encoder=RGBEncoderConfig.from_video_info(features[cams[0]]["info"]))
    try:
        with ExitStack() as stack:
            streams = {k:iter(stack.enter_context(av.open(str(video_path(source,k)))).decode(video=0)) for k in cams}
            for ep, cut in zip(episodes, cuts, strict=True):
                for i in range(cut["original"]):
                    idx = ep["dataset_from_index"]+i
                    images = {k:next(streams[k]) for k in cams}
                    assert all(abs(v.time-(idx/fps)) < .0001 for v in images.values())
                    if i < cut["retained"]:
                        rgb = {k:v.to_ndarray(format="rgb24") for k,v in images.items()}
                        for k,v in rgb.items():
                            hashes[k].append(hashlib.blake2s(v,digest_size=12).digest())
                        ds.add_frame({**rgb,"action":action[idx],"observation.state":state[idx],"task":task})
                ds.save_episode()
                if (ep["episode_index"]+1)%10 == 0:
                    print("rebuilt",ep["episode_index"]+1,flush=True)
            assert all(next(st,None) is None for st in streams.values())
    finally:
        ds.finalize()
    by_source = {n:j for j,n in enumerate(selected)}
    for k in cams:
        target = video_path(staging,k)
        mux = staging/"verified.mp4"
        with av.open(str(video_path(source,k))) as src, av.open(str(mux),"w",options={"movflags":"+faststart"}) as out:
            si = src.streams.video[0]
            so = out.add_stream_from_template(si)
            so.time_base = si.time_base
            for i,p in enumerate(src.demux(si)):
                if i not in by_source:
                    continue
                assert p.pts == i*p.duration and (i-1 in by_source or p.is_keyframe)
                shift = (i-by_source[i])*p.duration
                p.pts -= shift
                p.dts -= shift
                p.stream = so
                out.mux(p)
        with av.open(str(mux)) as vid:
            for j,(f,h) in enumerate(zip(vid.decode(video=0),hashes[k],strict=True)):
                assert abs(f.time-j/fps)<.0001 and hashlib.blake2s(f.to_ndarray(format="rgb24"),digest_size=12).digest()==h
        mux.replace(target)
    final = pq.read_table(next((staging/"data").rglob("*.parquet")))
    expected = rows.take(selected)
    for k in ("action","observation.state","frame_index","episode_index","timestamp","task_index"):
        assert final[k].equals(expected[k])
    assert final["index"].to_pylist() == list(range(len(selected)))
    new_ep = pq.read_table(next((staging/"meta/episodes").rglob("*.parquet"))).to_pylist()
    for ep, cut in zip(new_ep,cuts,strict=True):
        assert ep["length"]==cut["retained"] and ep["episode_index"]==cut["episode"]
        for cam in cams:
            for t,j in (("from_timestamp","dataset_from_index"),("to_timestamp","dataset_to_index")):
                assert abs(ep[f"videos/{cam}/{t}"] - ep[j]/fps)<.0001
    updated = json.loads((staging/"meta/info.json").read_text("utf-8"))
    assert updated["total_episodes"]==50 and updated["total_frames"]==len(selected)
    assert (staging/"meta/stats.json").stat().st_size
    report = dict(source=source.name,fps=fps,original_frames=len(rows),retained_frames=len(selected),
                  terminal_band=1.5,min_terminal_frames=18,kept_terminal_frames=9,episodes=cuts)
    (staging/"cleaning.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    assert staging.resolve().is_relative_to(work) and dest.parent==work.parent/"outputs" and not dest.exists()
    staging.rename(dest)
    print("VERIFIED",dest,len(selected),flush=True)
