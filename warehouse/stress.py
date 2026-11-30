"""Transfer workloads on original maps excluded from policy fitting."""
from .dispatch import Job
from .env import Warehouse
from .layout import Layout

TRANSFER_MAPS = {
    "islands": (
        "#############",
        "#S...S.....S#",
        "#.##...##...#",
        "#.##...##...#",
        "#.....#.....#",
        "#..##...##..#",
        "#..##...##..#",
        "#S.....S...S#",
        "#############",
    ),
    "switchback": (
        "###############",
        "#S.....S.....S#",
        "#.#######.###.#",
        "#.............#",
        "#.###.#######.#",
        "#.............#",
        "#.#######.###.#",
        "#S.....S.....S#",
        "###############",
    ),
}
LOADS = {"light": (2, 5), "crowded": (6, 2)}
GENERATORS = ("waves", "hub")


class StressWarehouse(Warehouse):
    def __init__(self, layout, generator, load, outage):
        if generator not in GENERATORS:
            raise ValueError("unknown job generator")
        self.generator = generator
        self.outage = outage
        robots, interval = LOADS[load]
        super().__init__(Layout(TRANSFER_MAPS[layout]), robots, jobs=24, interval=interval, horizon=160)

    def disabled_robots(self):
        return (0,) if self.outage and 48 <= self.tick < 68 else ()

    def make_jobs(self):
        stations = self.layout.stations
        schedule = []
        release = 0
        for i in range(self.jobs):
            if self.generator == "hub":
                # Alternate inbound and outbound traffic around one fixed corner.
                spoke = stations[int(self.np_random.integers(1, len(stations)))]
                pickup, dropoff = (stations[0], spoke) if i % 2 == 0 else (spoke, stations[0])
            else:
                a, b = self.np_random.choice(len(stations), 2, replace=False)
                pickup, dropoff = stations[a], stations[b]
            schedule.append(Job(i, release, pickup, dropoff))
            if self.generator == "hub":
                release += int(self.np_random.integers(1, 2 * self.interval))
            elif i % 4 == 3:
                release += int(self.np_random.integers(3*self.interval, 5*self.interval+1))
        return schedule
