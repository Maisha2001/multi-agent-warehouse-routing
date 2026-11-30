"""Generate paired, bounded demo episodes using development layouts."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .env import Warehouse
from .evaluate import fingerprint
from .layout import DEVELOPMENT_LAYOUTS, Layout
from .planners import reserved
from .policy import Policy
from .supervision import TrafficSupervisor

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT/"results/arrival-curriculum-v1/constant-23/policy.npz"
LABELS = {"actor": "Local policy", "recovery": "Policy + recovery", "reserved": "Reservation planner"}


@dataclass(frozen=True)
class Scenario:
    layout: str = "parallel"
    load: str = "busy"
    policy: str = "recovery"
    seed: int = 1081
    outage: bool = False
    closure: bool = False

    def __post_init__(self):
        if self.layout not in DEVELOPMENT_LAYOUTS or self.load not in ("quiet","busy"):
            raise ValueError("Unknown layout or traffic level")
        if self.policy not in ("actor","recovery") or not 1000 <= self.seed <= 1999:
            raise ValueError("Choose a valid controller and a seed from 1000 to 1999")


class DemoWarehouse(Warehouse):
    def __init__(self, spec):
        rows=list(DEVELOPMENT_LAYOUTS[spec.layout])
        self.closure_cell=None
        if spec.closure:
            r,c = (4,4) if spec.layout=="parallel" else (3,6)
            if rows[r][c]!=".":
                raise ValueError("closure must be an aisle")
            rows[r]=rows[r][:c]+"#"+rows[r][c+1:]
            self.closure_cell=(r,c)
        self.outage=spec.outage
        robots,interval=(2,5) if spec.load=="quiet" else (4,3)
        super().__init__(Layout(tuple(rows)),robots,jobs=18,interval=interval,horizon=140)

    def disabled_robots(self):
        return (0,) if self.outage and 48 <= self.tick < 68 else ()


def frame(env, rejected, events, returning):
    phases = ["Offline" if i in env.disabled_robots() else
              "Returning" if job is None else "Delivering" if env.loaded[i] else "Collecting"
              for i,job in enumerate(env.assignments)]
    return dict(tick=env.tick,positions=env.positions.copy(),targets=[env.target(i) for i in range(env.robots)],
                jobs=[None if j is None else j.id+1 for j in env.assignments],phases=phases,
                queued=len(env.pending),released=env.released,delivered=env.delivered,rejected=rejected,
                events=events,recovery=returning)


@lru_cache(maxsize=1)
def saved_actor():
    return Policy.load(CHECKPOINT)


def lane(env, name, seed):
    obs,_=env.reset(seed=seed)
    signature=fingerprint([env.homes, [(j.id,j.release,j.pickup,j.dropoff) for j in env._schedule]])
    actor=saved_actor().controller(7000+seed) if name!="reserved" else None
    supervisor=TrafficSupervisor(recover=True) if name=="recovery" else None
    frames=[frame(env,0,["Workload opened"],False)]
    rejected=0
    while not env.finished:
        actions=reserved(env) if actor is None else actor(obs)
        active=False
        if supervisor:
            previous=supervisor.stats["recovery_ticks"]
            actions=supervisor.actions(env,actions)
            active=supervisor.stats["recovery_ticks"]>previous
        old_released=env.released
        obs,_,_,_,info=env.step(actions)
        rejected+=info["rejected_robot_moves"]
        events=[f"Picked up job {j+1}" for j in info["picked"]]
        events += [f"Delivered job {j+1}" for j in info["delivered"]]
        if env.released>old_released:
            count=env.released-old_released
            events.append(f"Released {count} new job" + ("s" if count!=1 else ""))
        if active and not frames[-1]["recovery"]:
            events.append("Stall recovery started")
        if env.outage and env.tick in (48,68):
            events.append("Robot 1 offline" if env.tick==48 else "Robot 1 back in service")
        frames.append(frame(env,rejected,events,active))
    return dict(key=name,name=LABELS[name],workload=signature,frames=frames)


@lru_cache(maxsize=8)
def replay(spec):
    env=DemoWarehouse(spec)
    lanes=[lane(env,name,spec.seed) for name in (spec.policy,"reserved")]
    if lanes[0]["workload"]!=lanes[1]["workload"]:
        raise AssertionError("paired workloads differ")
    return dict(version=1,rows=env.layout.rows,robots=env.robots,jobs=env.jobs,closure=env.closure_cell,
                last_tick=max(s["frames"][-1]["tick"] for s in lanes),lanes=lanes)
