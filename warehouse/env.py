import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .dispatch import Job, dispatch
from .layout import DEVELOPMENT_LAYOUTS, Layout, MOVES
from .motion import resolve


class Warehouse(gym.Env):
    """Joint Gymnasium environment with per-robot observation rows."""

    def __init__(self, layout="parallel", robots=4, jobs=18, interval=4, horizon=140):
        self.layout = layout if isinstance(layout, Layout) else Layout(DEVELOPMENT_LAYOUTS[layout])
        if not 1 <= robots <= len(self.layout.parking) or min(jobs, interval, horizon) < 1:
            raise ValueError("invalid fleet size, job count, interval or horizon")
        self.robots = robots
        self.jobs = jobs
        self.interval = interval
        self.horizon = horizon
        self.action_space = spaces.MultiDiscrete([len(MOVES)] * robots)
        bound = max(len(self.layout.rows), len(self.layout.rows[0]), 2)
        self.observation_space = spaces.Box(-bound, bound, shape=(robots, 28), dtype=np.int32)
        self.finished = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        starts = self.np_random.choice(len(self.layout.parking), self.robots, replace=False)
        self.homes = [self.layout.parking[i] for i in starts]
        self.positions = self.homes.copy()
        self._schedule = self.make_jobs()
        self.tick = self.released = self.delivered = 0
        self.pending = []
        self.assignments = [None] * self.robots
        self.loaded = [False] * self.robots
        self.finished = False
        self._release_and_dispatch()
        return self._observe(), {}

    def make_jobs(self):
        stations = self.layout.stations
        schedule = []
        release = 0
        for number in range(self.jobs):
            first, last = self.np_random.choice(len(stations), 2, replace=False)
            schedule.append(Job(number, release, stations[first], stations[last]))
            release += int(self.np_random.integers(1, self.interval * 2))
        return schedule

    def disabled_robots(self):
        return ()

    def _release_and_dispatch(self):
        while self.released < self.jobs and self._schedule[self.released].release <= self.tick:
            self.pending.append(self._schedule[self.released])
            self.released += 1
        dispatch(self.layout, self.positions, self.assignments, self.pending, disabled=self.disabled_robots())

    def target(self, i):
        job = self.assignments[i]
        if job is None:
            return self.homes[i]
        return job.dropoff if self.loaded[i] else job.pickup

    def _observe(self):
        rows = []
        occupied = set(self.positions)
        for i, (r, c) in enumerate(self.positions):
            patch = []
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    cell = (r + dr, c + dc)
                    tile = -1 if not self.layout.open(cell) else int(cell in occupied and cell != (r, c))
                    patch.append(tile)
            gr, gc = self.target(i)
            phase = 0 if self.assignments[i] is None else 1 + int(self.loaded[i])
            rows.append(patch + [gr - r, gc - c, phase])
        return np.asarray(rows, dtype=np.int32)

    def step(self, action):
        if self.finished:
            raise gym.error.ResetNeeded("reset before stepping")
        action = np.asarray(action)
        if not np.issubdtype(action.dtype, np.integer) or not self.action_space.contains(action):
            raise ValueError("expected one integer action in [0, 4] per robot")
        disabled = self.disabled_robots()
        if disabled:
            action = action.copy()
            action[list(disabled)] = 0
        self.positions, conflicts, walls = resolve(self.layout, self.positions, action)
        self.tick += 1
        picked, delivered = [], []
        for i, job in enumerate(self.assignments):
            if i in disabled or job is None or self.positions[i] != self.target(i):
                continue
            if self.loaded[i]:
                self.delivered += 1
                delivered.append(job.id)
                self.assignments[i] = None
                self.loaded[i] = False
            else:
                picked.append(job.id)
                self.loaded[i] = True
        self._release_and_dispatch()
        terminated = self.delivered == self.jobs
        truncated = self.tick >= self.horizon and not terminated
        self.finished = terminated or truncated
        info = dict(rejected_robot_moves=conflicts, wall_attempts=walls, picked=picked, delivered=delivered)
        return self._observe(), float(len(delivered)), terminated, truncated, info
