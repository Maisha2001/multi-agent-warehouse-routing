from collections import deque
from dataclasses import dataclass
from functools import lru_cache

Cell = tuple[int, int]
MOVES = ((0, 0), (-1, 0), (0, 1), (1, 0), (0, -1))

DEVELOPMENT_LAYOUTS = {
    "parallel": (
        "###########",
        "#S...S...S#",
        "#.........#",
        "#.##.##.#.#",
        "#.........#",
        "#.##.##.#.#",
        "#.........#",
        "#S...S...S#",
        "###########",
    ),
    "crossdock": (
        "#############",
        "#S....S....S#",
        "#..###.###..#",
        "#...........#",
        "#.###...###.#",
        "#...........#",
        "#..###.###..#",
        "#S....S....S#",
        "#############",
    ),
}


@dataclass(frozen=True)
class Layout:
    rows: tuple[str, ...]

    def __post_init__(self):
        if not self.rows or not self.rows[0] or any(len(r) != len(self.rows[0]) for r in self.rows):
            raise ValueError("layout must be a nonempty rectangle")
        if any(c not in "#.S" for row in self.rows for c in row):
            raise ValueError("unknown tile")
        if len(self.stations) < 2 or not self.parking:
            raise ValueError("layout needs two stations and a parking cell")
        if len(self.distances(self.stations[0])) != len(self.floor):
            raise ValueError("all floor cells must be connected")

    @property
    def floor(self):
        return self._cells(".S")

    @property
    def stations(self):
        return self._cells("S")

    @property
    def parking(self):
        return self._cells(".")

    def _cells(self, symbols):
        return tuple((r, c) for r, row in enumerate(self.rows)
                     for c, tile in enumerate(row) if tile in symbols)

    def open(self, pos):
        r, c = pos
        return 0 <= r < len(self.rows) and 0 <= c < len(self.rows[0]) and self.rows[r][c] != "#"

    def neighbors(self, pos):
        for action, (dr, dc) in enumerate(MOVES[1:], 1):
            cell = (pos[0] + dr, pos[1] + dc)
            if self.open(cell):
                yield action, cell

    @lru_cache(maxsize=512)
    def distances(self, start):
        distances = {start: 0}
        queue = deque([start])
        while queue:
            cell = queue.popleft()
            for _, nxt in self.neighbors(cell):
                if nxt not in distances:
                    distances[nxt] = distances[cell] + 1
                    queue.append(nxt)
        return distances
