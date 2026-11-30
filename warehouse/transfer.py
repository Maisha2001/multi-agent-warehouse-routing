"""Run or audit the fixed transfer-validation protocol."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import time

import numpy as np

from .evaluate import fingerprint
from .planners import reserved
from .policy import Policy
from .stress import StressWarehouse
from .supervision import TrafficSupervisor

PROTOCOL = Path("protocols/transfer-v1.json")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2)+"\n", encoding="utf-8", newline="\n")


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def scenarios(protocol):
    return product(protocol["layouts"], protocol["generators"], protocol["loads"],
                   protocol["seeds"], (False, True))


def controller_names(protocol):
    return ["reserved"] + [f"{mode}-{seed}" for seed in protocol["actors"]
                           for mode in ("actor", "recovery")]


def run_case(spec, name, actor, timings):
    layout, generator, load, seed, outage = spec
    env = StressWarehouse(layout, generator, load, outage)
    obs, _ = env.reset(seed=seed)
    signature = fingerprint([env.homes, [(j.id,j.release,j.pickup,j.dropoff) for j in env._schedule]])
    act = actor.controller(7000+seed) if actor is not None else None
    supervisor = TrafficSupervisor(recover=True) if name.startswith("recovery-") else None
    trace = []
    pickups, drops = set(), set()
    conflicts = wall_hits = down_ticks = stationary = longest = 0
    while not env.finished:
        before = env.positions.copy()
        down = env.disabled_robots()
        busy = env.released > env.delivered
        owners = env.assignments.copy()
        start = time.perf_counter_ns()
        actions = reserved(env) if act is None else act(obs)
        if supervisor:
            actions = supervisor.actions(env, actions)
        timings.append(time.perf_counter_ns()-start)
        obs, _, _, _, info = env.step(actions)
        after = env.positions
        if len(set(after)) != env.robots or any(not env.layout.open(c) for c in after):
            raise AssertionError("invalid occupied cell")
        for i, (old, new) in enumerate(zip(before,after)):
            if abs(old[0]-new[0])+abs(old[1]-new[1]) > 1:
                raise AssertionError("invalid step")
            if any(old == after[j] and new == before[j] for j in range(i)):
                raise AssertionError("head-on swap")
        for i in down:
            if before[i] != after[i] or (owners[i] is not None and owners[i] != env.assignments[i]):
                raise AssertionError("offline robot moved or relinquished its job")
        down_ticks += bool(down)
        for j in info["picked"]:
            if j in pickups:
                raise AssertionError("duplicate pickup")
            pickups.add(j)
        for j in info["delivered"]:
            if j not in pickups or j in drops:
                raise AssertionError("invalid delivery")
            drops.add(j)
        conflicts += info["rejected_robot_moves"]
        wall_hits += info["wall_attempts"]
        stagnant = before == after and not (info["picked"] or info["delivered"])
        stationary = stationary+1 if busy and stagnant else 0
        longest = max(longest, stationary)
        trace.append([actions, after.copy(), info["picked"], info["delivered"], env.released])
    pending = len(env.pending)
    carried = sum(env.loaded)
    assigned = sum(j is not None for j in env.assignments)
    if len(drops) != env.delivered or env.released != env.delivered+pending+assigned:
        raise AssertionError("job ledger mismatch")
    return dict(layout=layout,generator=generator,load=load,seed=seed,outage=outage,controller=name,
                scenario_sha256=signature,trace_sha256=fingerprint(trace),ticks=env.tick,
                offered=env.jobs, delivered=env.delivered,unreleased=env.jobs-env.released,
                queued=pending,to_pickup=assigned-carried,in_transit=carried,down_ticks=down_ticks,
                collisions=0,rejected_moves=conflicts,wall_attempts=wall_hits,longest_stall=longest,
                makespan=env.tick if env.jobs==env.delivered else None)


def groups(rows):
    result = []
    for group in ("all", "layout", "generator", "load", "outage"):
        buckets = defaultdict(list)
        for row in rows:
            buckets[row["controller"], str(row.get(group, "all"))].append(row)
        for (name, level), cases in sorted(buckets.items()):
            ticks = sum(r["ticks"] for r in cases)
            jobs = sum(r["delivered"] for r in cases)
            spans = [r["makespan"] for r in cases if r["makespan"] is not None]
            result.append(dict(controller=name,group=group,level=level,episodes=len(cases),delivered=jobs,
                               offered=sum(r["offered"] for r in cases),ticks=ticks,
                               deliveries_per_100_ticks=round(jobs*100/ticks,4),completed=len(spans),
                               mean_completed_makespan=round(sum(spans)/len(spans),2) if spans else None,
                               stalled_episodes=sum(r["longest_stall"]>=8 for r in cases),
                               rejected_moves=sum(r["rejected_moves"] for r in cases)))
    return result


def audit(folder):
    protocol = read(PROTOCOL)
    receipt = read(folder/"receipt.json")
    if digest(PROTOCOL) != receipt["protocol_sha256"]:
        raise ValueError("protocol differs")
    for name, checksum in receipt["sha256"].items():
        if digest(folder/name) != checksum:
            raise ValueError(f"changed artifact: {name}")
    rows = read(folder/"episodes.json")
    expected = {(*spec,name) for spec in scenarios(protocol) for name in controller_names(protocol)}
    seen = set()
    signatures = {}
    for r in rows:
        key = tuple(r[k] for k in ("layout","generator","load","seed","outage","controller"))
        if key in seen or key not in expected:
            raise ValueError("duplicate or unexpected episode")
        seen.add(key)
        if signatures.setdefault(key[:4], r["scenario_sha256"]) != r["scenario_sha256"]:
            raise ValueError("workload differs between paired runs")
        counts = [r[k] for k in ("delivered","unreleased","queued","to_pickup","in_transit")]
        if min(counts)<0 or sum(counts)!=r["offered"] or r["offered"]!=24 or r["collisions"]!=0:
            raise ValueError("invalid workload accounting")
        failure_ticks = max(0, min(r["ticks"],68)-48) if r["outage"] else 0
        if r["down_ticks"] != failure_ticks or not 0 < r["ticks"] <= 160:
            raise ValueError("incorrect episode duration or outage")
    if seen != expected or read(folder/"summary.json") != groups(rows):
        raise ValueError("incomplete or inconsistent result")
    return len(rows)


def run(folder):
    protocol = read(PROTOCOL)
    actors = {}
    for seed, src in protocol["actors"].items():
        if digest(src["path"]) != src["sha256"]:
            raise ValueError("frozen actor mismatch")
        actors[seed] = Policy.load(src["path"])
    for name, checksum in protocol["sources"].items():
        content = Path(name).read_bytes().replace(b"\r\n", b"\n")
        if sha256(content).hexdigest() != checksum:
            raise ValueError(f"run from the frozen transfer source revision: {name}")
    folder.mkdir(parents=True, exist_ok=False)
    timings = defaultdict(list)
    rows = []
    started = time.perf_counter()
    for spec in scenarios(protocol):
        for name in controller_names(protocol):
            actor = None if name=="reserved" else actors[name.split("-")[1]]
            rows.append(run_case(spec, name, actor, timings[name]))
    seconds = time.perf_counter()-started
    profiles = {}
    for name,samples in timings.items():
        values = np.asarray(samples)/1000
        profiles[name] = dict(decisions=len(samples),median_us=round(float(np.median(values)),3),
                              p95_us=round(float(np.percentile(values,95)),3))
    save(folder/"episodes.json", rows)
    save(folder/"summary.json", groups(rows))
    save(folder/"profile.json", dict(wall_seconds=round(seconds,3),controller_latency=profiles))
    save(folder/"receipt.json", dict(protocol_sha256=digest(PROTOCOL),sha256={
        name:digest(folder/name) for name in ("episodes.json","summary.json","profile.json")}))
    print("Audited episodes:", audit(folder))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run","audit"))
    parser.add_argument("folder", type=Path)
    args=parser.parse_args()
    if args.mode=="run":
        run(args.folder)
    else:
        print("Audited episodes:",audit(args.folder))


if __name__=="__main__":
    main()
