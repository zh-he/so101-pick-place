"""Verify the archived scene inputs, lineage and scores with the standard library."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "real2sim2real"


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path):
    return json.loads((SIM / path).read_text(encoding="utf-8"))


def trials(name):
    with (ROOT / "evaluation" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify_inputs():
    index = read("scenes/index.json")["runs"]
    stats = read("stats/gen_stats.json")
    info = read("stats/dataset_info.json")
    source = read("stats/cotrain_provenance.json")
    starts = read("real_start_states.json")
    parts = {s["run"]: s for s in stats["per_run"]}
    merged = {s["twin_of_real_episode"]: s for s in source["sim_parts"]}
    ids = set(range(50))
    check({r["episode"] for r in index} == set(merged) == ids, "scene IDs")
    check(len(index) == len(parts) == len(merged) == 50, "number of scenes")
    for r in index:
        i = r["episode"]
        path = SIM / "scenes" / r["run"]
        check(path.name == f"ep{i:02d}" and len(starts[str(i)]) == 6, path)
        scene = read(path / "scene.json")
        check(scene["task"]["instruction"] == "pick up the object and put it in the storage box", path)
        check((path / read(path / "sheet.json")["png"]).is_file(), path)
        for obj in scene["objects"]:
            mesh = (path / obj["mesh"]).resolve()
            check(mesh.parent == SIM / "assets" and any(mesh.glob("*.obj")), mesh)
        g = parts[path.name]
        check(g["episodes"] == merged[i]["episodes"] == 10 and g["frames"] == merged[i]["frames"], path)
        check(g["attempts"] == 10 + sum(g["failures"].values()), path)
    for k in ("episodes", "attempts", "frames"):
        check(sum(g[k] for g in parts.values()) == stats[k], k)
    copies = source["real_copies"]
    frames = source["frames"]
    check(copies == 3 and 16282 * copies == frames["real (with copies)"], "real copies")
    check(stats["frames"] == frames["sim"] == 152484, "sim frames")
    check(16282 * copies + stats["frames"] == info["total_frames"] == frames["total"], "training frames")
    check(info["total_episodes"] == copies * 50 + stats["episodes"] and info["fps"] == 30, "dataset")
    print("Expert", stats["episodes"], "/", stats["attempts"], "| train:", info["total_episodes"],
          "episodes,", info["total_frames"], "frames,", f"{16282*copies/info['total_frames']:.2%} real")
    val = read("stats/calibration.json")["validation"]
    print("Calibration:", len(val), "poses,", round(median(x["median_mm"] for x in val), 2),
          "mm median,", round(max(x["max_mm"] for x in val), 2), "mm max")


def verify_scores():
    print("\nHistorical snapshots, including partial sessions")
    rows = trials("cotrain_trials.csv")
    check(len({(r["session"], r["trial"]) for r in rows}) == len(rows), "duplicate trial")
    check(len({(r["session"], r["episode_index"]) for r in rows}) == len(rows), "duplicate episode")
    check(len({r["session"] for r in rows}) == 8, "session count")
    check(all((r["sampler"],r["rtc"],r["startup_mode"],r["execution_steps"],r["model_horizon"]) ==
              ("flow-10","guided","policy_only","15","50") for r in rows), "inconsistent settings")
    for phase, expected in {"setup":(1,1,3), "before":(10,0,0), "after":(17,3,2), "all":(28,4,5)}.items():
        counts = Counter(r["outcome"] for r in rows if phase == "all" or r["phase"] == phase)
        s,f,n = (counts[k] for k in ("success","failure","interrupted"))
        check((s,f,n) == expected and sum(counts.values()) == sum(expected), phase)
        print(f"{phase:>7}  {s}/{s+f} rated ({s/(s+f):.1%}), {n} interrupted")
    old = trials("scored_trials.csv")
    for deployment, rtc, startup in [("DP-60k","prefix_inpainting","relative_success_boost"),
                                      ("DP-100k","prefix_inpainting","relative_success_boost"),
                                      ("PI05-10k","off","policy_only"), ("PI05-10k","guided","policy_only")]:
        group = [r for r in old if deployment in r["deployment"] and r["rtc"] == rtc and
                 r["startup_mode"] == startup and r["execution_steps"] == "15"]
        print(deployment, rtc, startup, sum(r["outcome"] == "success" for r in group), "/", len(group))


def verify_complete_batches():
    """Count entire ten-trial sessions without stitching together partial runs."""
    groups = defaultdict(list)
    for source in ("scored_trials.csv", "cotrain_trials.csv", "additional_trials.csv"):
        for row in trials(source):
            if source == "cotrain_trials.csv":
                row["deployment"] = "pi05-R2S2R-20k"
            groups[row["session"]].append(row)

    results = []
    print("\nComplete ten-trial sessions, in chronological order")
    for session, rows in sorted(groups.items()):
        if len(rows) != 10 or any(r["outcome"] not in {"success", "failure"} for r in rows):
            continue
        rows.sort(key=lambda r: int(r["trial"]))
        check([(int(r["trial"]), int(r["episode_index"])) for r in rows] ==
              [(i + 1, i) for i in range(10)], f"nonconsecutive trials in {session}")
        settings = {(r["deployment"], r["sampler"], r["rtc"], r["startup_mode"],
                     r["execution_steps"]) for r in rows}
        check(len(settings) == 1 and rows[0]["execution_steps"] == "15", session)
        name, sampler, rtc, start, _ = settings.pop()
        count = sum(r["outcome"] == "success" for r in rows)
        print(session, name, sampler, rtc, start, f"{count}/10")
        results.append((name, rtc, count))
    check(len(results) == 9, "unexpected number of ten-trial sessions")
    cotrain = [n for name, rtc, n in results if name == "pi05-R2S2R-20k" and rtc == "guided"]
    check(cotrain == [10, 8, 10], "unexpected co-training batches")
    print(f"Co-trained pi0.5: {sum(cotrain)}/{10 * len(cotrain)} in {len(cotrain)} complete sessions")


if __name__ == "__main__":
    verify_inputs()
    verify_scores()
    verify_complete_batches()
