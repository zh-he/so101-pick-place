"""Download the camera dataset or the requested policy checkpoint. Never starts hardware."""
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download
cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument('owner',help='Hugging Face account containing the releases')
cli.add_argument('item',choices=['data','trimmed','dp-100k','pi05-10k'])
cli.add_argument('--dest',type=Path,help='Override the default local location')
args=cli.parse_args()
station=Path(__file__).resolve().parents[1]/'station'
data=station/'so101_pick_place_top_wrist_clean50'
specs={
 'data': ('dataset','so101-pick-place','main',data),
 'trimmed': ('dataset','so101-pick-place','pi05-trimstart-en',data.with_name(data.name+'_trimstart_en')),
 'dp-100k': ('model','so101-pick-place-dp','main',station/'models/so101_dp_100k/pretrained_model'),
 'pi05-10k': ('model','so101-pick-place-pi05','main',Path.home()/'so101-models/pi05-10k')
}
kind,slug,rev,folder=specs[args.item]
root=Path(snapshot_download(repo_id=f'{args.owner}/{slug}',repo_type=kind,revision=rev,local_dir=args.dest or folder))
if kind == "dataset":
    import pyarrow.parquet as pq

    task = "pick up the object and put it in the storage box"
    labels = pq.read_table(root / "meta/tasks.parquet")
    episodes = pq.read_table(root / "meta/episodes", columns=["tasks"])
    if labels.to_pydict() != {"task_index": [0], "task": [task]} or episodes.column("tasks").to_pylist() != [[task]] * 50:
        raise ValueError(f"Unexpected task metadata in {rev}")
    print(f"Verified 50 episodes in {rev} with task {task!r}")
print(root)
