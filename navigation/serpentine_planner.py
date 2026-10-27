
from pathlib import Path
import heapq
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# AGRICULTURAL ROVER - SERPENTINE CROP COVERAGE PLANNER
# ============================================================

ROWS = 20
COLS = 20

# 0 = traversable cell
# 1 = obstacle
grid = np.zeros((ROWS, COLS), dtype=int)

# Obstacles: (row, column)
OBSTACLES = [
    (5, 4),
    (6, 4),
    (12, 7),
]

for row, col in OBSTACLES:
    grid[row, col] = 1

START = (1, 1)
GOAL = (1, 17)

# Crop lanes are vertical columns.
LANES = [1, 4, 7, 10, 13, 17]


def valid_cell(cell):
    """Check whether a cell is inside the grid and obstacle-free."""
    row, col = cell
    return (
        0 <= row < ROWS
        and 0 <= col < COLS
        and grid[row, col] == 0
    )


def get_neighbors(cell):
    """Return four-directional traversable neighbors."""
    row, col = cell

    candidates = [
        (row - 1, col),
        (row + 1, col),
        (row, col - 1),
        (row, col + 1),
    ]

    return [candidate for candidate in candidates if valid_cell(candidate)]


def heuristic(a, b):
    """Manhattan distance for four-directional movement."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar(start, goal):
    """Find the shortest obstacle-free path using A*."""
    if not valid_cell(start) or not valid_cell(goal):
        return None

    open_heap = [(heuristic(start, goal), 0, start)]
    came_from = {}
    g_score = {start: 0}
    closed = set()

    while open_heap:
        _, current_cost, current = heapq.heappop(open_heap)

        if current in closed:
            continue

        if current == goal:
            path = [current]

            while current in came_from:
                current = came_from[current]
                path.append(current)

            return path[::-1]

        closed.add(current)

        for neighbor in get_neighbors(current):
            new_cost = g_score[current] + 1

            if new_cost < g_score.get(neighbor, float("inf")):
                g_score[neighbor] = new_cost
                came_from[neighbor] = current

                priority = new_cost + heuristic(neighbor, goal)
                heapq.heappush(
                    open_heap,
                    (priority, new_cost, neighbor),
                )

    return None


def connect_to_cell(route, target):
    """Connect the current route endpoint to a target with A*."""
    if not route:
        return [target] if valid_cell(target) else None

    current = route[-1]
    segment = astar(current, target)

    if segment is None:
        return None

    # Do not add the starting cell of the segment twice.
    route.extend(segment[1:])
    return route


def build_serpentine_route():
    """
    Visit every traversable cell in each selected lane.
    If an obstacle blocks a lane, A* finds a detour around it.
    """
    route = [START]
    completed_lanes = []
    skipped_lanes = []

    # Alternate travel direction between lanes.
    for lane_index, col in enumerate(LANES):
        lane_cells = [
            (row, col)
            for row in range(1, ROWS - 1)
            if valid_cell((row, col))
        ]

        if lane_index % 2 == 1:
            lane_cells.reverse()

        lane_success = True

        for target in lane_cells:
            # A* connects the current rover position to the next
            # cell. This also handles obstacles in a crop lane.
            segment = astar(route[-1], target)

            if segment is None:
                lane_success = False
                break

            route.extend(segment[1:])

        if lane_success:
            completed_lanes.append(col)
        else:
            skipped_lanes.append(col)

    # Finish at the designated goal if it can be reached.
    if route[-1] != GOAL:
        segment = astar(route[-1], GOAL)

        if segment is not None:
            route.extend(segment[1:])
        else:
            print("Warning: the goal is unreachable.")

    return route, completed_lanes, skipped_lanes


def validate_route(route):
    """Check bounds, obstacles, and adjacent movement."""
    if not route:
        return False

    for cell in route:
        if not valid_cell(cell):
            return False

    for first, second in zip(route, route[1:]):
        if heuristic(first, second) != 1:
            return False

    return True


def evaluate_coverage(route):
    """Report coverage for the selected crop lanes."""
    visited = set(route)
    traversable_cells = int(np.count_nonzero(grid == 0))

    print("\n" + "=" * 52)
    print("AGRICULTURAL ROVER - COVERAGE EVALUATION")
    print("=" * 52)
    print("Route valid:", validate_route(route))
    print("Traversable cells:", traversable_cells)
    print("Unique cells visited:", len(visited))
    print(
        "Overall grid coverage: "
        f"{len(visited) / traversable_cells * 100:.2f}%"
    )

    print("\nLANE-BY-LANE VERIFICATION")
    for col in LANES:
        expected = {
            (row, col)
            for row in range(1, ROWS - 1)
            if valid_cell((row, col))
        }
        missing = sorted(expected - visited)

        print(
            f"Lane {col}: "
            f"{len(expected) - len(missing)}/{len(expected)} "
            f"cells visited - "
            f"{'COMPLETE' if not missing else 'INCOMPLETE'}"
        )
        print("  Missing cells:", missing if missing else "None")

    print("=" * 52)


def visualize_route(route, completed_lanes):
    """Draw obstacles, crop lanes, and the rover's route."""
    fig, ax = plt.subplots(figsize=(11, 10))

    # Background: traversable cells white, obstacles black.
    ax.imshow(grid, cmap="gray_r", origin="upper", vmin=0, vmax=1)

    # Show crop lanes as green vertical strips.
    for col in LANES:
        lane_rows = [
            row for row in range(1, ROWS - 1)
            if valid_cell((row, col))
        ]

        for row in lane_rows:
            ax.add_patch(
                plt.Rectangle(
                    (col - 0.45, row - 0.45),
                    0.9,
                    0.9,
                    color="green",
                    alpha=0.55,
                )
            )

    if route:
        route_rows = [cell[0] for cell in route]
        route_cols = [cell[1] for cell in route]

        ax.plot(
            route_cols,
            route_rows,
            color="dodgerblue",
            linewidth=2,
            label="Rover route",
        )

        ax.scatter(
            route_cols,
            route_rows,
            color="dodgerblue",
            s=12,
            alpha=0.6,
        )

        ax.scatter(
            START[1], START[0],
            color="limegreen", edgecolors="black",
            s=180, label="Start", zorder=5,
        )

        ax.scatter(
            GOAL[1], GOAL[0],
            color="red", marker="*",
            s=250, label="Goal", zorder=5,
        )

    ax.set_title("Agricultural Rover - Serpentine Coverage")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_xticks(range(COLS))
    ax.set_yticks(range(ROWS))
    ax.set_xticks(np.arange(-0.5, COLS, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, ROWS, 1), minor=True)
    ax.grid(which="minor", color="gray", linewidth=0.5)
    ax.legend(loc="upper right")
    plt.tight_layout()

    output_dir = Path(__file__).resolve().parent.parent / "runs"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "serpentine_coverage.png"
    plt.savefig(output_file, dpi=150)
    print(f"\nRoute visualization saved to: {output_file}")

    plt.show()


def main():
    print("=" * 52)
    print("AGRICULTURAL ROVER - SERPENTINE PLANNER")
    print("=" * 52)

    route, completed, skipped = build_serpentine_route()

    print("Completed lanes:", completed)
    print("Skipped lanes:", skipped)
    print("Route validation:", "PASSED" if validate_route(route) else "FAILED")
    print("Route cells:", len(route))
    print("Moves:", max(0, len(route) - 1))

    evaluate_coverage(route)
    visualize_route(route, completed)


if __name__ == "__main__":
    main()