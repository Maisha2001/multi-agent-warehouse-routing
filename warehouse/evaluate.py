"""Evaluate matched planning controllers on seeded development workloads."""
import argparse
import hashlib
import json
from pathlib import Path

from .env import Warehouse
from .layout import DEVELOPMENT_LAYOUTS
from .planners import CONTROLLERS


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def episode(layout, robots, interval, seed, controller, *, policy=None, supervisor=None):
    env = Warehouse(layout, robots=robots, interval=interval)
    observation, _ = env.reset(seed=seed)
    scenario = fingerprint([env.homes, [(j.id, j.release, j.pickup, j.dropoff) for j in env._schedule]])
    conflicts = walls = collisions = stalled = longest = 0
    trace = []
    picked, delivered = set(), set()
    while not env.finished:
        previous = env.positions.copy()
        busy = env.released > env.delivered
        actions = CONTROLLERS[controller](env) if policy is None else policy(observation)
        if supervisor is not None:
            actions = supervisor.actions(env, actions)
        observation, _, terminated, _, info = env.step(actions)
        after = env.positions
        collisions += len(after) - len(set(after))
        collisions += sum(previous[i] == after[j] and previous[j] == after[i]
                          for i in range(robots) for j in range(i))
        if any(not env.layout.open(cell) for cell in after):
            raise AssertionError("robot outside traversable floor")
        for job_id in info["picked"]:
            if job_id in picked:
                raise AssertionError("duplicate pickup")
            picked.add(job_id)
        for job_id in info["delivered"]:
            if job_id not in picked or job_id in delivered:
                raise AssertionError("invalid delivery")
            delivered.add(job_id)
        conflicts += info["rejected_robot_moves"]
        walls += info["wall_attempts"]
        stationary = previous == after and not (info["picked"] or info["delivered"])
        stalled = stalled + 1 if busy and stationary else 0
        longest = max(longest, stalled)
        trace.append([actions, after.copy(), info["picked"], info["delivered"], env.released])
    if collisions or len(delivered) != env.delivered:
        raise AssertionError("trajectory audit failed")
    result = dict(layout=layout, robots=robots, interval=interval, seed=seed, controller=controller,
                scenario_sha256=scenario, trace_sha256=fingerprint(trace), ticks=env.tick,
                offered=env.jobs, released=env.released, delivered=env.delivered, collisions=collisions,
                rejected_robot_moves=conflicts, wall_attempts=walls, longest_stall=longest,
                makespan=env.tick if terminated else None)
    if supervisor is not None:
        result["supervision"] = supervisor.stats.copy()
        result["unfinished"] = dict(unreleased=env.jobs-env.released, queued=len(env.pending),
                                    to_pickup=sum(j is not None and not loaded
                                                  for j, loaded in zip(env.assignments, env.loaded)),
                                    in_transit=sum(env.loaded))
        if sum(result["unfinished"].values()) + env.delivered != env.jobs:
            raise AssertionError("job accounting differs from offered workload")
    return result


def evaluate():
    rows = [episode(layout, robots, interval, seed, controller)
            for layout in DEVELOPMENT_LAYOUTS for robots, interval in [(2, 5), (4, 3)]
            for seed in range(10) for controller in CONTROLLERS]
    summary = {}
    for name in CONTROLLERS:
        run = [r for r in rows if r["controller"] == name]
        spans = [r["makespan"] for r in run if r["makespan"] is not None]
        jobs = sum(r["delivered"] for r in run)
        ticks = sum(r["ticks"] for r in run)
        summary[name] = dict(episodes=len(run), offered=sum(r["offered"] for r in run),
                             delivered=jobs, completed=len(spans), ticks=ticks,
                             deliveries_per_100_ticks=round(100 * jobs / ticks, 4),
                             mean_makespan_completed=round(sum(spans) / len(spans), 3) if spans else None,
                             collisions=sum(r["collisions"] for r in run),
                             rejected_robot_moves=sum(r["rejected_robot_moves"] for r in run),
                             stall_episodes=sum(r["longest_stall"] >= 8 for r in run))
    return dict(protocol="development-v1", summary=summary, episodes=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--output", type=Path)
    output.add_argument("--verify", type=Path)
    args = parser.parse_args()
    result = evaluate()
    if args.verify and result != json.loads(args.verify.read_text(encoding="utf-8")):
        raise SystemExit("Development replay differs from the saved result")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
