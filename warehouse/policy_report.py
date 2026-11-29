"""Replay a saved actor against the recorded development workloads."""
import argparse
import hashlib
import json
from pathlib import Path

from .evaluate import episode
from .policy import Policy


def measure(policy, baseline):
    rows = []
    for case in baseline["episodes"]:
        if case["controller"] != "reserved":
            continue
        seed = case["seed"]
        run = episode(case["layout"], case["robots"], case["interval"], seed, "shared-actor",
                      policy=policy.controller(7000 + seed))
        if run["scenario_sha256"] != case["scenario_sha256"]:
            raise ValueError("workload fingerprint differs from paired planner episode")
        rows.append(run)
    if not rows:
        raise ValueError("no development scenarios supplied")
    return rows


def summarize(rows):
    delivered = sum(r["delivered"] for r in rows)
    ticks = sum(r["ticks"] for r in rows)
    spans = [r["makespan"] for r in rows if r["makespan"] is not None]
    return dict(episodes=len(rows), offered=sum(r["offered"] for r in rows), delivered=delivered,
                ticks=ticks, deliveries_per_100_ticks=round(100 * delivered / ticks, 4),
                completed=len(spans), mean_makespan_completed=round(sum(spans)/len(spans), 3) if spans else None,
                collisions=sum(r["collisions"] for r in rows),
                rejected_robot_moves=sum(r["rejected_robot_moves"] for r in rows),
                stall_episodes=sum(r["longest_stall"] >= 8 for r in rows))


def report(checkpoint, baseline_file):
    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
    runs = measure(Policy.load(checkpoint), baseline)
    return dict(protocol="development-v1", checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                planner_report_sha256=hashlib.sha256(baseline_file.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                action_seed_rule="7000 + scenario seed", summary=summarize(runs), episodes=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("results/development.json"))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path)
    group.add_argument("--verify", type=Path)
    args = parser.parse_args()
    result = report(args.checkpoint, args.baseline)
    if args.verify and json.loads(args.verify.read_text(encoding="utf-8")) != result:
        raise SystemExit("Policy replay differs from the saved result")
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"]))


if __name__ == "__main__":
    main()
