"""Paired development experiment for job-arrival curricula."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from .policy import Policy
from .policy_report import measure, summarize

SEEDS = (23, 41, 67)
UPDATES = 384
SCHEDULES = {"constant": (3, 3, 3), "curriculum": (9, 6, 3)}
MILESTONES = (0, 128, 256, 384)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def weight_file(folder, step):
    return folder / ("policy.npz" if step == UPDATES else f"update-{step:03d}.npz")


def validate_training(folder, seed, intervals):
    run = read_json(folder / "training.json")
    if (run["seed"], run["updates"], tuple(run["intervals"]), run["environments"], run["robots"],
        run["rollout_steps"], run["robot_decisions"]) != (seed, UPDATES, intervals, 6, 4, 32, 294912):
        raise ValueError(f"training protocol mismatch in {folder}")
    recorded = [(row["update"], row["interval"]) for row in run["curve"]]
    expected = [(i + 1, intervals[i // 128]) for i in range(UPDATES)]
    if recorded != expected or not all(weight_file(folder, k).is_file() for k in MILESTONES):
        raise ValueError(f"missing training stage in {folder}")


def fit_all(folder):
    from .train import train

    folder.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for arm, intervals in SCHEDULES.items():
            path = folder / f"{arm}-{seed}"
            if not path.exists():
                train(seed, UPDATES, path, intervals=intervals, save_stages=True)
            validate_training(path, seed, intervals)


def compare(folder, baseline):
    cases = [r for r in baseline["episodes"] if r["controller"] == "reserved"]
    keys = [(r["layout"], r["robots"], r["interval"], r["seed"]) for r in cases]
    if len(keys) != 40 or len(set(keys)) != 40:
        raise ValueError("expected 40 distinct development planner episodes")
    probe = {"episodes": [r for r in cases if r["seed"] in (0, 1)]}
    if len(probe["episodes"]) != 8:
        raise ValueError("expected eight fixed learning-curve workloads")
    trials = []
    for seed in SEEDS:
        for arm, intervals in SCHEDULES.items():
            path = folder / f"{arm}-{seed}"
            validate_training(path, seed, intervals)
            points = []
            for step in MILESTONES:
                file = weight_file(path, step)
                final = step == UPDATES
                rows = measure(Policy.load(file), baseline if final else probe)
                probe_rows = [r for r in rows if r["seed"] in (0, 1)]
                points.append(dict(update=step, checkpoint_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                                   delivered=summarize(probe_rows)["delivered"],
                                   trace_sha256=[r["trace_sha256"] for r in probe_rows]))
            trials.append(dict(seed=seed, arm=arm, intervals=list(intervals), curve=points,
                               summary=summarize(rows), episodes=rows))
    deltas = []
    for seed in SEEDS:
        flat, staged = [r for r in trials if r["seed"] == seed]
        if flat["curve"][0] != staged["curve"][0]:
            raise ValueError("paired arms did not start from identical weights and actions")
        if [r["scenario_sha256"] for r in flat["episodes"]] != [r["scenario_sha256"] for r in staged["episodes"]]:
            raise ValueError("unpaired final workloads")
        deltas.append(staged["summary"]["delivered"] - flat["summary"]["delivered"])
    return dict(protocol="arrival-curriculum-v1", training_seeds=list(SEEDS), robot_decisions_per_trial=294912,
                planner=summarize(cases), trials=trials, paired_delivery_differences=deltas,
                mean_paired_delivery_difference=round(mean(deltas), 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "verify"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("results/development.json"))
    args = parser.parse_args()
    if args.action == "train":
        fit_all(args.folder)
    report = compare(args.folder, read_json(args.baseline))
    path = args.folder / "comparison.json"
    if args.action == "verify":
        if read_json(path) != report:
            raise SystemExit("Curriculum replay differs from saved comparison")
    else:
        path.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    for trial in report["trials"]:
        print(trial["arm"], trial["seed"], trial["summary"]["delivered"], "/", trial["summary"]["offered"])
    print("Paired delivery differences:", report["paired_delivery_differences"])


if __name__ == "__main__":
    main()
