from dataclasses import dataclass

from ortools.graph.python import linear_sum_assignment

from .layout import Cell


@dataclass(frozen=True)
class Job:
    id: int
    release: int
    pickup: Cell
    dropoff: Cell


def dispatch(layout, positions, assignments, pending, *, disabled=()):
    """Assign the oldest available batch by minimum total distance to pickup."""
    free = [i for i, job in enumerate(assignments) if job is None and i not in disabled]
    count = min(len(free), len(pending))
    if not count:
        return
    jobs = pending[:count]
    solver = linear_sum_assignment.SimpleLinearSumAssignment()
    for row, robot in enumerate(free):
        distances = layout.distances(positions[robot])
        for col in range(len(free)):
            cost = distances[jobs[col].pickup] if col < count else 0
            solver.add_arc_with_cost(row, col, cost)
    if solver.solve() != solver.OPTIMAL:
        raise RuntimeError("assignment solver failed")
    for row, robot in enumerate(free):
        col = solver.right_mate(row)
        if col < count:
            assignments[robot] = jobs[col]
    del pending[:count]
