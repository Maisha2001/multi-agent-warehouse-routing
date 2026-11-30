"""Centralized motion constraints and bounded recovery for local policies."""
from collections import Counter
from numbers import Integral

from .layout import MOVES
from .planners import reserved


def constrain(layout, positions, proposals, tick):
    if len(positions) != len(proposals) or any(not isinstance(a, Integral) or a not in range(5)
                                              for a in proposals):
        raise ValueError("expected one valid motion proposal per robot")
    occupied = set(positions)
    claimed = set()
    actions = [0] * len(positions)
    reasons = Counter()
    for offset in range(len(positions)):
        robot = (tick + offset) % len(positions)
        action = proposals[robot]
        if action == 0:
            continue
        dr, dc = MOVES[action]
        r, c = positions[robot]
        target = r + dr, c + dc
        if not layout.open(target):
            reasons["wall"] += 1
        elif target in occupied:
            reasons["occupied"] += 1
        elif target in claimed:
            reasons["contested"] += 1
        else:
            actions[robot] = int(action)
            claimed.add(target)
    return actions, reasons


class TrafficSupervisor:
    """One instance per episode. Only current and previously observed state is used."""

    def __init__(self, *, recover, patience=8, duration=4):
        if min(patience, duration) < 1:
            raise ValueError("recovery timers must be positive")
        self.recover = recover
        self.patience = patience
        self.duration = duration
        self.remaining = 0
        self.tracking = {}
        self.stats = dict(wall=0, occupied=0, contested=0, triggers=0, recovery_ticks=0,
                          changed_actions=0)

    def _stalled(self, env):
        stalled = False
        for i, job in enumerate(env.assignments):
            if job is None:
                self.tracking.pop(i, None)
                continue
            key = (job.id, env.loaded[i])
            distance = env.layout.distances(env.target(i))[env.positions[i]]
            old_key, best, last = self.tracking.get(i, (key, distance, env.tick))
            if key != old_key or distance < best:
                best, last = distance, env.tick
            self.tracking[i] = key, best, last
            stalled |= env.tick - last >= self.patience
        return stalled

    def actions(self, env, proposals):
        if self.recover and not self.remaining and self._stalled(env):
            self.remaining = self.duration
            self.stats["triggers"] += 1
            self.tracking.clear()
        if self.remaining:
            actions = reserved(env)
            self.remaining -= 1
            self.stats["recovery_ticks"] += 1
        else:
            actions, reasons = constrain(env.layout, env.positions, proposals, env.tick)
            for reason, count in reasons.items():
                self.stats[reason] += count
        self.stats["changed_actions"] += sum(a != b for a, b in zip(actions, proposals, strict=True))
        return actions
