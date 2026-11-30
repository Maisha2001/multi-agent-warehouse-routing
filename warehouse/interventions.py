"""Paired development tests of traffic supervision and training rewards."""
import argparse
import hashlib
import json
from pathlib import Path

from .curriculum import SEEDS, UPDATES, read_json
from .evaluate import episode
from .policy import Policy
from .policy_report import measure, summarize
from .supervision import TrafficSupervisor

CONTROL = Path("results/arrival-curriculum-v1")
ABLATIONS = ("no_pickup", "no_distance", "deliveries_only")


def fit(folder):
    from .train import train

    for seed in SEEDS:
        for reward in ABLATIONS:
            dest = folder / f"{reward}-{seed}"
            if not dest.exists():
                train(seed, UPDATES, dest, intervals=(3, 3, 3), reward=reward)
            run = read_json(dest/"training.json")
            if (run["reward"], run["seed"], run["robot_decisions"], run["intervals"]) != (
                    reward, seed, 294912, [3, 3, 3]):
                raise ValueError("unexpected ablation training configuration")


def supervised_runs(actor, cases, recover):
    runs = []
    for case in cases:
        seed = case["seed"]
        supervisor = TrafficSupervisor(recover=recover)
        row = episode(case["layout"], case["robots"], case["interval"], seed, "supervised-actor",
                      policy=actor.controller(7000 + seed), supervisor=supervisor)
        if row["scenario_sha256"] != case["scenario_sha256"]:
            raise ValueError("unpaired development scenario")
        if row["rejected_robot_moves"] or row["wall_attempts"]:
            raise AssertionError("supervisor emitted an invalid joint move")
        runs.append(row)
    return runs


def compare(folder, control=CONTROL):
    previous = read_json(control/"comparison.json")
    baseline = read_json(Path("results/development.json"))
    trials = []
    for source in previous["trials"]:
        if source["arm"] != "constant":
            continue
        seed = source["seed"]
        path = control / f"constant-{seed}" / "policy.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["curve"][-1]["checkpoint_sha256"]:
            raise ValueError("frozen control weights differ")
        actor = Policy.load(path)
        runs = {"full": source["episodes"]}
        for reward in ABLATIONS:
            runs[reward] = measure(Policy.load(folder/f"{reward}-{seed}"/"policy.npz"), baseline)
        for label, recover in (("constrained", False), ("recovery", True)):
            runs[label] = supervised_runs(actor, source["episodes"], recover)
        for label, rows in runs.items():
            if [r["scenario_sha256"] for r in rows] != [r["scenario_sha256"] for r in source["episodes"]]:
                raise ValueError("workload mismatch")
            summary = summarize(rows)
            trials.append(dict(seed=seed, condition=label, summary=summary,
                               delivery_difference=summary["delivered"]-source["summary"]["delivered"],
                               episodes=rows if label != "full" else []))
    if sorted(t["seed"] for t in trials if t["condition"]=="full") != sorted(SEEDS):
        raise ValueError("incomplete control seeds")
    return dict(protocol="motion-reward-v1", control=str((control/"comparison.json").as_posix()),
                trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "verify"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.mode == "train":
        fit(args.folder)
    report = compare(args.folder)
    path = args.folder/"comparison.json"
    if args.mode == "verify":
        if report != read_json(path):
            raise SystemExit("Intervention replay differs")
    else:
        path.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    for t in report["trials"]:
        print(t["condition"], t["seed"], t["summary"]["delivered"])


if __name__ == "__main__":
    main()
