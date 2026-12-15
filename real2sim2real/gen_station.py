"""Generate simulated demonstrations for the station: a few episodes per per-episode twin (build_station_runs.py),
one process per twin, then one merged LeRobot dataset with the real recordings' keys and task sentence.

usage: MUJOCO_GL=egl python gen_station.py RUNS OUT --per-run 10 --workers 12 [--only 4 7 ...] [--no-merge]
"""
import argparse, json, os, shutil, sys, time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def one(job):
    run, out, per_run, seed, name, start = job
    import station_common as S
    from r2s2r import datagen
    from r2s2r.scene import SO101_XML
    sheet = json.loads((Path(run) / "sheet.json").read_text())
    sheet["png"] = str((Path(run) / sheet["png"]).resolve())
    cfg = S.gen_config(str(SO101_XML), sheet)
    t0 = time.time()
    try:
        st = datagen.generate(Path(run), Path(out), per_run, cfg, S.app_cfg(start), workers=1, seed=seed, name=name, log=lambda *a: None)
    except Exception as e:                                   # one bad twin must not stop the others
        return {"run": run, "error": repr(e)}
    st.update(run=run, seconds=round(time.time() - t0, 1))
    return st


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs"); ap.add_argument("out")
    ap.add_argument("--per-run", type=int, default=10); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", type=int, nargs="*", default=None); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-merge", action="store_true"); ap.add_argument("--name", default="so101_station_sim")
    a = ap.parse_args()
    import multiprocessing as mp
    idx = json.loads((Path(a.runs) / "index.json").read_text())["runs"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    starts = json.loads((Path(HERE) / "real_start_states.json").read_text())   # each twin starts where its real episode started
    jobs = [(str((Path(a.runs) / r["run"]).resolve()), str(out / "parts" / f"ep{r['episode']:02d}"), a.per_run, a.seed * 100 + r["episode"], f"{a.name}_ep{r['episode']:02d}", starts.get(str(r["episode"])))
            for r in idx if not a.only or r["episode"] in a.only]
    if not jobs or a.workers < 1 or a.per_run < 1:
        raise SystemExit("Select a valid scene and positive counts")
    stats = []
    # not multiprocessing.Pool: its workers are daemonic, and LeRobot starts a child process to encode the videos
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(min(a.workers, len(jobs)), mp_context=mp.get_context("spawn")) as pool:
        for fut in as_completed([pool.submit(one, j) for j in jobs]):
            st = fut.result()
            stats.append(st)
            print(Path(st["run"]).name, {k: st.get(k) for k in ("episodes", "attempts", "frames", "failures", "seconds", "error")}, flush=True)
    good = [s for s in stats if s.get("episodes")]
    total = {"episodes": sum(s["episodes"] for s in good), "attempts": sum(s["attempts"] for s in good), "frames": sum(s["frames"] for s in good),
             "runs_ok": len(good), "runs_failed": [s["run"] for s in stats if not s.get("episodes")], "per_run": stats}
    total["expert_success_rate"] = round(total["episodes"] / max(total["attempts"], 1), 3)
    if good and not a.no_merge:
        from lerobot.datasets.aggregate import aggregate_datasets
        final = out / "dataset"
        if final.exists(): raise FileExistsError(final)
        aggregate_datasets([s["repo_id"] for s in good], f"local/{a.name}", roots=[Path(s["dataset"]) for s in good], aggr_root=final)
        total["dataset"] = str(final)
    (out / "gen_stats.json").write_text(json.dumps(total, indent=1))
    print({k: v for k, v in total.items() if k != "per_run"})

    if len(good)!=len(jobs) or total["episodes"]!=a.per_run*len(jobs):
        raise SystemExit("Incomplete generation. See gen_stats.json")
