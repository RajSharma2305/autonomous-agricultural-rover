
import heapq
import matplotlib.pyplot as plt
import numpy as np


# =========================================================
# 1. FIELD CONFIGURATION
# =========================================================

ROWS = 20
COLS = 20

START = (1, 1)
GOAL = (1, 17)

# 0 = free cell, 1 = obstacle
GRID = np.zeros((ROWS, COLS), dtype=int)

OBSTACLES = [
    (5, 4), (6, 4),
    (12, 7),
]

for cell in OBSTACLES:
    GRID[cell] = 1

# Columns representing crop lanes
CROP_LANES = [1, 4, 7, 10, 13, 17]


# =========================================================
# 2. BASIC NAVIGATION HELPERS
# =========================================================

def in_bounds(cell):
    row, col = cell
    return 0 <= row < ROWS and 0 <= col < COLS


def traversable(cell):
    return in_bounds(cell) and GRID[cell] == 0


def neighbors(cell):
    row, col = cell

    for dr, dc in [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
    ]:
        nxt = (row + dr, col + dc)

        if traversable(nxt):
            yield nxt


def heuristic(a, b):
    """Manhattan distance for four-directional movement."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def reconstruct_path(parent, current):
    path = [current]

    while current in parent:
        current = parent[current]
        path.append(current)

    path.reverse()
    return path


# =========================================================
# 3. A* SHORTEST-PATH ALGORITHM
# =========================================================

def astar(grid, start, goal):
    if not traversable(start) or not traversable(goal):
        return []

    open_heap = [
        (heuristic(start, goal), 0, start)
    ]

    parent = {}
    g_score = {start: 0}
    closed = set()

    while open_heap:
        _, cost, current = heapq.heappop(open_heap)

        if current in closed:
            continue

        if current == goal:
            return reconstruct_path(parent, current)

        closed.add(current)

        for nxt in neighbors(current):
            new_cost = cost + 1

            if new_cost < g_score.get(nxt, float("inf")):
                g_score[nxt] = new_cost
                parent[nxt] = current

                priority = new_cost + heuristic(nxt, goal)

                heapq.heappush(
                    open_heap,
                    (priority, new_cost, nxt),
                )

    return []


# =========================================================
# 4. ROUTE VALIDATION
# =========================================================

def validate_route(route):
    if not route:
        return False

    if route[0] != START:
        return False

    for cell in route:
        if not traversable(cell):
            return False

    for current, nxt in zip(route, route[1:]):
        # Only horizontal or vertical one-cell moves allowed
        if heuristic(current, nxt) != 1:
            return False

    return True


# =========================================================
# 5. CROP-LANE CELL COLLECTION
# =========================================================

def crop_cells():
    """Return every traversable cell in the selected crop lanes."""
    return {
        (row, col)
        for col in CROP_LANES
        for row in range(ROWS)
        if traversable((row, col))
    }


# =========================================================
# 6. SERPENTINE COVERAGE PLANNER
# =========================================================

def serpentine_plan():
    route = [START]
    current = START

    for lane_index, col in enumerate(CROP_LANES):

        rows_to_visit = list(range(ROWS))

        # Alternate direction between lanes
        if lane_index % 2 == 1:
            rows_to_visit.reverse()

        for row in rows_to_visit:
            target = (row, col)

            if not traversable(target) or target == current:
                continue

            connector = astar(GRID, current, target)

            if not connector:
                continue

            route.extend(connector[1:])
            current = target

    # Finish at the designated goal
    if current != GOAL:
        connector = astar(GRID, current, GOAL)

        if connector:
            route.extend(connector[1:])

    return route


# =========================================================
# 7. COVERAGE-FIRST PLANNER
# =========================================================

def coverage_first_plan():
    """
    Choose the nearest unvisited crop-lane cell, then use A*
    to travel to it. This differs from fixed-order Serpentine.
    """

    route = [START]
    current = START
    required_cells = crop_cells()
    remaining = set(required_cells)

    while remaining:
        # Prefer the closest remaining crop cell
        candidates = sorted(
            remaining,
            key=lambda cell: (
                heuristic(current, cell),
                cell[1],
                cell[0],
            ),
        )

        target = candidates[0]
        connector = astar(GRID, current, target)

        if not connector:
            remaining.remove(target)
            continue

        route.extend(connector[1:])
        current = target

        # Remove every crop cell already visited
        remaining.difference_update(route)

    # Return to the goal after coverage
    if current != GOAL:
        connector = astar(GRID, current, GOAL)

        if connector:
            route.extend(connector[1:])

    return route


# =========================================================
# 8. ROUTE METRICS
# =========================================================

def extra_metrics(route):
    if not route:
        return {
            "moves": 0,
            "turns": 0,
            "repeated_visits": 0,
            "distance": 0,
        }

    directions = []

    for a, b in zip(route, route[1:]):
        directions.append(
            (b[0] - a[0], b[1] - a[1])
        )

    turns = sum(
        directions[i] != directions[i - 1]
        for i in range(1, len(directions))
    )

    repeated_visits = len(route) - len(set(route))

    return {
        "moves": len(route) - 1,
        "turns": turns,
        "repeated_visits": repeated_visits,
        "distance": len(route) - 1,
    }


def measure_route(route):
    required = crop_cells()
    visited = set(route)
    covered = visited.intersection(required)

    coverage = (
        100 * len(covered) / len(required)
        if required else 0
    )

    metrics = extra_metrics(route)

    return {
        "route": route,
        "valid": validate_route(route),
        "goal_reached": bool(route) and route[-1] == GOAL,
        "moves": metrics["moves"],
        "distance": metrics["distance"],
        "turns": metrics["turns"],
        "repeated_visits": metrics["repeated_visits"],
        "unique_cells": len(visited),
        "crop_covered": len(covered),
        "crop_required": len(required),
        "coverage_percent": coverage,
    }


# =========================================================
# 9. PRINT COMPARISON REPORT
# =========================================================

def print_report(name, result):
    print("\n" + "=" * 55)
    print(f"{name.upper()} PLANNER")
    print("=" * 55)

    print(f"Route valid: {result['valid']}")
    print(f"Goal reached: {result['goal_reached']}")
    print(f"Total moves: {result['moves']}")
    print(f"Travel distance: {result['distance']} grid units")
    print(f"Direction changes: {result['turns']}")
    print(f"Repeated visits: {result['repeated_visits']}")
    print(f"Unique cells visited: {result['unique_cells']}")

    print(
        f"Crop cells covered: {result['crop_covered']}/"
        f"{result['crop_required']}"
    )

    print(
        f"Crop-lane coverage: "
        f"{result['coverage_percent']:.2f}%"
    )


# =========================================================
# 10. VISUALIZE PLANNER COMPARISON
# =========================================================

def plot_results(results):
    fig, axes = plt.subplots(
        1, 3, figsize=(18, 7)
    )

    for ax, (name, result) in zip(
        axes, results.items()
    ):
        ax.imshow(GRID, cmap="Greys", origin="upper")

        # Highlight the required crop cells
        for row, col in crop_cells():
            ax.add_patch(
                plt.Rectangle(
                    (col - 0.35, row - 0.35),
                    0.7,
                    0.7,
                    facecolor="green",
                    alpha=0.25,
                )
            )

        route = result["route"]

        if route:
            xs = [cell[1] for cell in route]
            ys = [cell[0] for cell in route]

            ax.plot(
                xs, ys,
                linewidth=1.8,
                label="Rover route",
            )

            ax.scatter(
                START[1], START[0],
                marker="o",
                s=70,
                label="Start",
            )

            ax.scatter(
                GOAL[1], GOAL[0],
                marker="*",
                s=150,
                label="Goal",
            )

        ax.set_title(
            f"{name}\n"
            f"Coverage: {result['coverage_percent']:.1f}%"
            f" | Moves: {result['moves']}"
            f" | Turns: {result['turns']}"
        )

        ax.set_xlabel("Column")
        ax.set_ylabel("Row")
        ax.set_xticks(range(COLS))
        ax.set_yticks(range(ROWS))
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.show()


# =========================================================
# 11. MAIN PROGRAM
# =========================================================

def main():
    if not traversable(START):
        raise ValueError("The start cell is blocked.")

    if not traversable(GOAL):
        raise ValueError("The goal cell is blocked.")

    results = {
        "A*": measure_route(
            astar(GRID, START, GOAL)
        ),
        "Serpentine": measure_route(
            serpentine_plan()
        ),
        "Coverage-First": measure_route(
            coverage_first_plan()
        ),
    }

    for name, result in results.items():
        print_report(name, result)

    print("\n" + "=" * 55)
    print("FINAL COMPARISON")
    print("=" * 55)

    print(
        f"{'Planner':<18}"
        f"{'Coverage':>12}"
        f"{'Moves':>10}"
        f"{'Turns':>10}"
    )

    for name, result in results.items():
        print(
            f"{name:<18}"
            f"{result['coverage_percent']:>11.2f}%"
            f"{result['moves']:>10}"
            f"{result['turns']:>10}"
        )

    plot_results(results)


if __name__ == "__main__":
    main()