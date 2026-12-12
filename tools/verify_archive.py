"""Check the private evaluation index and episode/video pairs without hardware."""
from pathlib import Path
import csv
import json
from collections import Counter
import pyarrow.parquet as pq

root=Path(__file__).resolve().parents[1]/'evaluation'
with (root/'scored_trials.csv').open(encoding='utf-8',newline='') as f:
    labels=list(csv.DictReader(f))
expected={(r['session'],int(r['episode_index'])):r['outcome'] for r in labels}
assert len(expected)==len(labels)
actual={}
episodes=0
for session in (root/'runs').glob('rollout_*'):
    report=json.loads((session/'sr.json').read_text('utf-8'))
    ep=pq.read_table(session/'meta/episodes')
    ids=set(ep['episode_index'].to_pylist())
    frames=pq.read_table(session/'data',columns=['episode_index'])
    assert ids==set(frames['episode_index'].to_pylist())
    assert sum(ep['length'].to_pylist())==frames.num_rows
    episodes+=len(ids)
    for cam in ['top','wrist']:
        for path in (session/'videos'/('observation.images.'+cam)).rglob('*.mp4'):
            with path.open('rb') as f:
                assert b'ftyp' in f.read(32), f'Check Git LFS for {path}'
        assert list((session/'videos'/('observation.images.'+cam)).rglob('*.mp4'))
    for t in report['trials']:
        if t['outcome'] not in ('success','failure'):
            continue
        assert t['episode_index'] in ids
        actual[(session.name,t['episode_index'])]=t['outcome']
assert actual==expected
print('Saved episodes',episodes,'| scored',len(labels),'|',dict(Counter(actual.values())))
