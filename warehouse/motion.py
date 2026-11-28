from collections import Counter

from .layout import MOVES


def resolve(layout, positions, actions):
    """Resolve simultaneous proposals, allowing following and cycles of length >= 3."""
    intended = [(r + MOVES[a][0], c + MOVES[a][1]) for (r, c), a in zip(positions, actions, strict=True)]
    wall = {i for i, target in enumerate(intended) if not layout.open(target)}
    targets = [positions[i] if i in wall else target for i, target in enumerate(intended)]
    occupied = {cell: i for i, cell in enumerate(positions)}
    demand = Counter(targets)
    blocked = {i for i, target in enumerate(targets) if demand[target] > 1}
    for i, target in enumerate(targets):
        j = occupied.get(target)
        if j is not None and j != i and targets[j] == positions[i]:
            blocked.update((i, j))
    stationary = blocked | {i for i, target in enumerate(targets) if target == positions[i]}
    while True:
        stranded = {i for i, target in enumerate(targets) if occupied.get(target) in stationary}
        if stranded <= stationary:
            break
        stationary.update(stranded)
    final = [cell if i in stationary else targets[i] for i, cell in enumerate(positions)]
    conflicts = sum(final[i] == pos and targets[i] != pos for i, pos in enumerate(positions))
    return final, conflicts, len(wall)
