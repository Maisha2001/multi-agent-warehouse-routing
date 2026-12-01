"""Run the preregistered warehouse release scenarios or verify their recorded results."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from .dispatch import Job
from .env import Warehouse
from .evaluate import fingerprint
from .layout import Layout
from .planners import reserved
from .policy import Policy
from .supervision import TrafficSupervisor
from .transfer import controller_names, digest, groups, read, save

PROTOCOL = Path("protocols/final-v1.json")
KEYS = ("layout", "generator", "load", "seed", "outage")


class ReleaseWarehouse(Warehouse):
    def __init__(self, protocol, layout, generator, load, outage):
        self.generator = generator
        self.failure = protocol["outage_ticks"] if outage else ()
        robots, interval = protocol["loads"][load]
        super().__init__(Layout(tuple(protocol["layouts"][layout])), robots,
                         protocol["jobs"], interval, protocol["horizon"])

    def disabled_robots(self):
        if self.failure and self.failure[0] <= self.tick < self.failure[1]:
            return (self.robots - 1,)
        return ()

    def make_jobs(self):
        # Both maps have three northern and three southern docks.
        north = self.layout.stations[:3]
        south = self.layout.stations[3:]
        schedule = []
        release = 0
        for number in range(self.jobs):
            if self.generator == "shift":
                inbound = number < self.jobs // 2
                origin, dest = (north, south) if inbound else (south, north)
                pickup = origin[int(self.np_random.integers(3))]
                dropoff = dest[int(self.np_random.integers(3))]
                increment = int(self.np_random.integers(1, 2 * self.interval))
            elif self.generator == "exchange":
                if number % 2 == 0:
                    pickup = north[int(self.np_random.integers(3))]
                    dropoff = south[int(self.np_random.integers(3))]
                else:
                    previous = schedule[-1]
                    pickup, dropoff = previous.dropoff, previous.pickup
                increment = 0 if number % 2 == 0 else 2 * self.interval
            else:
                raise ValueError("Unknown release workload")
            schedule.append(Job(number, release, pickup, dropoff))
            release += increment
        return schedule


def cases(protocol):
    return product(protocol["layouts"], protocol["generators"], protocol["loads"],
                   protocol["seeds"], (False, True))


def episode(protocol, spec, name, policies):
    layout, generator, load, seed, outage = spec
    env = ReleaseWarehouse(protocol, layout, generator, load, outage)
    observation, _ = env.reset(seed=seed)
    signature = fingerprint([env.layout.rows, env.homes,
                             [(j.id, j.release, j.pickup, j.dropoff) for j in env._schedule]])
    actor = None if name == "reserved" else policies[name.split("-")[1]].controller(7000 + seed)
    supervisor = TrafficSupervisor(recover=True) if name.startswith("recovery-") else None
    pickups, deliveries = set(), set()
    trace = []
    rejected = stationary = longest = down_ticks = 0
    while not env.finished:
        before = env.positions.copy()
        offline = env.disabled_robots()
        busy = env.delivered < env.released
        proposals = reserved(env) if actor is None else actor(observation)
        actions = supervisor.actions(env, proposals) if supervisor else proposals
        observation, _, _, _, info = env.step(actions)
        after = env.positions
        edges = set(zip(before, after))
        if len(set(after)) != env.robots:
            raise ValueError("Robots occupy the same cell")
        for old, new in edges:
            distance = sum(abs(a - b) for a, b in zip(old, new))
            if distance > 1 or not env.layout.open(new) or (old != new and (new, old) in edges):
                raise ValueError("Illegal movement")
        if any(after[i] != before[i] for i in offline):
            raise ValueError("An offline robot moved")
        for event in info["picked"]:
            if event in pickups:
                raise ValueError("Duplicate pickup")
            pickups.add(event)
        for event in info["delivered"]:
            if event not in pickups or event in deliveries:
                raise ValueError("Delivery without one prior pickup")
            deliveries.add(event)
        idle = before == after and not (info["picked"] or info["delivered"])
        stationary = stationary + 1 if busy and idle else 0
        longest = max(longest, stationary)
        down_ticks += bool(offline)
        rejected += info["rejected_robot_moves"]
        trace.append([actions, after.copy(), info["picked"], info["delivered"], env.released])
    assigned = sum(job is not None for job in env.assignments)
    if len(deliveries) != env.delivered or len(pickups - deliveries) != sum(env.loaded):
        raise ValueError("Event log and cargo counts disagree")
    return dict(zip(KEYS, spec), controller=name, scenario_sha256=signature,
                trace_sha256=fingerprint(trace), offered=env.jobs, delivered=env.delivered,
                ticks=env.tick, makespan=env.tick if env.delivered == env.jobs else None,
                unreleased=env.jobs-env.released, queued=len(env.pending),
                to_pickup=assigned-sum(env.loaded), in_transit=sum(env.loaded),
                rejected_moves=rejected, longest_stall=longest, collisions=0, down_ticks=down_ticks)


def audit(protocol, rows):
    expected = {(*spec, name) for spec in cases(protocol) for name in controller_names(protocol)}
    observed = Counter()
    signatures = {}
    for row in rows:
        spec = tuple(row[key] for key in KEYS)
        observed[(*spec, row["controller"])] += 1
        if signatures.setdefault(spec[:-1], row["scenario_sha256"]) != row["scenario_sha256"]:
            raise ValueError("Matched controllers or outages received different workloads")
        ticks = row["ticks"]
        completed = row["delivered"] == protocol["jobs"]
        start, end = protocol["outage_ticks"]
        down_ticks = max(0, min(end, ticks) - start) if row["outage"] else 0
        counts = [row[key] for key in ("delivered", "unreleased", "queued", "to_pickup", "in_transit")]
        if row["offered"] != protocol["jobs"] or min(counts) < 0 or sum(counts) != row["offered"]:
            raise ValueError("Jobs do not balance")
        if (row["collisions"] or row["down_ticks"] != down_ticks or not 0 < ticks <= protocol["horizon"]
                or (not completed and ticks != protocol["horizon"])
                or row["makespan"] != (ticks if completed else None)):
            raise ValueError("Invalid episode accounting")
    if observed != Counter(expected):
        raise ValueError("Incomplete or duplicate release scenarios")


def score(protocol):
    policies = {seed: Policy.load(actor["path"]) for seed, actor in protocol["actors"].items()}
    rows = [episode(protocol, spec, name, policies) for spec in cases(protocol)
            for name in controller_names(protocol)]
    audit(protocol, rows)
    return {"protocol_sha256": digest(PROTOCOL), "summary": groups(rows), "episodes": rows}


def checked_protocol():
    protocol = read(PROTOCOL)
    for actor in protocol["actors"].values():
        if digest(actor["path"]) != actor["sha256"]:
            raise ValueError("Frozen policy differs")
    for path, expected in protocol["sources"].items():
        from hashlib import sha256
        if sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Frozen evaluation source differs: {path}")
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("score", "reproduce", "audit"))
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    protocol = checked_protocol()
    if args.mode == "score":
        if args.report.exists():
            parser.error("Choose a new report path")
        save(args.report, score(protocol))
        return
    report = read(args.report)
    audit(protocol, report["episodes"])
    if report["protocol_sha256"] != digest(PROTOCOL) or report["summary"] != groups(report["episodes"]):
        raise ValueError("Release report does not match its protocol or episodes")
    if args.mode == "reproduce" and score(protocol) != report:
        raise ValueError("Fresh replay differs from recorded results")
    print(f"Verified {len(report['episodes'])} episodes ({args.mode})")


if __name__ == "__main__":
    main()
