
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from astar import astar

FREE = 0
CROP = 1
OBSTACLE = 3
PATH = 2


def create_field(rows=20, cols=20):
    """Create a field with crop rows and example obstacles."""
    grid = np.zeros((rows, cols), dtype=int)

    # Crop rows are vertical.
    for col in [3, 6, 9, 12, 15]:
        if col < cols:
            grid[1:rows - 1, col] = CROP

    # Example rocks / obstacles.
    for row, col in [(5, 4), (6, 4), (12, 7)]:
        if grid[row, col] == FREE:
            grid[row, col] = OBSTACLE

    return grid


def get_lanes(grid):
    """Find columns with a clear vertical lane."""
    rows, cols = grid.shape
    candidates = [1, 4, 7, 10, 13, 16, 18]

    lanes = []
    for col in candidates:
        if col >= cols:
            continue

        # Keep lanes with no crops or obstacles.
        if np.all(grid[1:rows - 1, col] == FREE):
            lanes.append(col)

    return lanes


def connect(grid, start, goal):
    """Find a path between two cells using A*."""
    return astar(grid, start, goal)


def validate_route(grid, route):
    """Check bounds, collisions and step-by-step movement."""
    if not route:
        return False

    for row, col in route:
        if not (0 <= row < grid.shape[0]
                and 0 <= col < grid.shape[1]):
            return False

        if grid[row, col] != FREE:
            return False

    for a, b in zip(route, route[1:]):
        distance = abs(a[0] - b[0]) + abs(a[1] - b[1])
        if distance != 1:
            return False

    return True


def plan_coverage(grid):
    """
    Visit lanes in alternating directions.

    Each lane is planned separately. A* connects the rover
    to the lane entrance and plans its traversal.
    """
    rows, _ = grid.shape
    top, bottom = 1, rows - 2
    lanes = get_lanes(grid)

    route = []
    completed = []
    skipped = []

    if not lanes:
        return route, completed, skipped

    current = (top, lanes[0])
    route = [current]

    for index, col in enumerate(lanes):
        entrance = (top if index % 2 == 0 else bottom, col)
        exit_point = (bottom if index % 2 == 0 else top, col)

        # Connect current position to the lane entrance.
        connector = connect(grid, current, entrance)

        # Plan the complete lane traversal.
        lane_path = connect(grid, entrance, exit_point)

        if connector is None or lane_path is None:
            skipped.append(col)
            continue

        # Add both paths without duplicating the join cell.
        route.extend(connector[1:])
        route.extend(lane_path[1:])

        completed.append(col)
        current = exit_point

    return route, completed, skipped


def visualize(grid, route):
    display = grid.copy()

    for row, col in route:
        if display[row, col] == FREE:
            display[row, col] = PATH

    cmap = ListedColormap([
        "white",        # Free space
        "forestgreen",  # Crops
        "dodgerblue",   # Route
        "black",        # Obstacles
    ])

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(display, cmap=cmap, vmin=0, vmax=3)

    if route:
        ax.scatter(
            route[0][1], route[0][0],
            color="limegreen", edgecolors="black",
            s=140, label="Start", zorder=3
        )
        ax.scatter(
            route[-1][1], route[-1][0],
            color="red", marker="*", s=220,
            label="Finish", zorder=3
        )

    ax.set_xticks(range(grid.shape[1]))
    ax.set_yticks(range(grid.shape[0]))
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_title("Agricultural Rover - Coverage-First Planner")
    ax.grid(color="gray", linewidth=0.5)
    ax.legend()
    plt.tight_layout()
    plt.show()


def main():
    grid = create_field()
    route, completed, skipped = plan_coverage(grid)

    print("=" * 45)
    print("COVERAGE-FIRST PLANNER")
    print("=" * 45)
    print("Completed lanes:", completed)
    print("Skipped lanes:", skipped)

    if not route:
        print("No route found.")
        return

    if not validate_route(grid, route):
        print("Route validation FAILED.")
        return

    print("Route validation: PASSED")
    print("Route cells:", len(route))
    print("Moves:", len(route) - 1)
    print("=" * 45)

    visualize(grid, route)


if __name__ == "__main__":
    main()