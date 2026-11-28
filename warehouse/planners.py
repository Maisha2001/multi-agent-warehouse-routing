from collections import deque


def first_move(layout, start, goal, blocked):
    if start == goal:
        return 0
    # A temporarily occupied target may clear. Approach it, but never enter it.
    queue = deque([(start, 0)])
    visited = {start}
    while queue:
        cell, first = queue.popleft()
        for action, nxt in layout.neighbors(cell):
            if nxt in visited:
                continue
            if nxt == goal:
                return (0 if nxt in blocked else action) if cell == start else first
            if nxt in blocked:
                continue
            visited.add(nxt)
            queue.append((nxt, first or action))
    return 0


def independent(env):
    return [first_move(env.layout, cell, env.target(i), set()) for i, cell in enumerate(env.positions)]


def reserved(env):
    from .layout import MOVES

    actions = [0] * env.robots
    occupied = set(env.positions)
    reservations = set()
    for offset in range(env.robots):
        robot = (offset + env.tick) % env.robots
        cell = env.positions[robot]
        blocked = (occupied - {cell}) | reservations
        action = first_move(env.layout, cell, env.target(robot), blocked)
        dr, dc = MOVES[action]
        reservations.add((cell[0] + dr, cell[1] + dc))
        actions[robot] = action
    return actions


CONTROLLERS = {"independent": independent, "reserved": reserved}
