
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

    # Crop rows
    for col in [3, 6, 9, 12, 15]:
        if col < cols:
            grid[1:rows - 1, col] = CROP

    # Test obstacles in free travel lanes
    for row, col in [(5, 4), (6, 4), (12, 7)]:
        if grid[row, col] == FREE:
            grid[row, col] = OBSTACLE

    return grid


def get_lanes(grid):
    """Find lanes that are clear of crops and obstacles."""
    rows, cols = grid.shape
    candidates = [1, 4, 7, 10, 13, 16, 18]

    return [
        col for col in candidates
        if col < cols
        and np.all(grid[1:rows - 1, col] == FREE)
    ]


def find_path(grid, start, goal):
    """Use A* to find a safe route between two cells."""
    return astar(grid, start, goal)


def plan_coverage(grid):
    """
    Traverse lanes in alternating directions.
    Use A* for lane traversal and connections.
    Skip lanes that cannot be reached or traversed.
    """
    rows, _ = grid.shape
    top, bottom = 1, rows - 2
    lanes = get_lanes(grid)

    if not lanes:
        return [], [], []

    route = [(top, lanes[0])]
    completed = []
    skipped = []

    for index, col in enumerate(lanes):
        # Alternate direction through successive lanes.
        lane_start_row = top if index % 2 == 0 else bottom
        lane_end_row = bottom if index % 2 == 0 else top

        lane_start = (lane_start_row, col)
        lane_end = (lane_end_row, col)
        current = route[-1]

        # Connect to this lane's entrance.
        connector = find_path(grid, current, lane_start)

        if connector is None:
            skipped.append(col)
            continue

        # Check the whole lane can be traversed.
        lane_path = find_path(grid, lane_start, lane_end)

        if lane_path is None:
            skipped.append(col)
            continue

        # Add the connector and lane traversal.
        route.extend(connector[1:])
        route.extend(lane_path[1:])
        completed.append(col)

    return route, completed, skipped


def validate_route(grid, route):
    """Check that the route avoids obstacles and crops."""
    if not route:
        return False

    for row, col in route:
        if not (0 <= row < grid.shape[0]
                and 0 <= col < grid.shape[1]):
            return False

        if grid[row, col] != FREE:
            return False

    for current, nxt in zip(route, route[1:]):
        distance = (
            abs(current[0] - nxt[0])
            + abs(current[1] - nxt[1])
        )

        if distance != 1:
            return False

    return True


def visualize(grid, route):
    """Display crops, obstacles, and the route."""
    display = grid.copy()

    for row, col in route:
        if display[row, col] == FREE:
            display[row, col] = PATH

    cmap = ListedColormap([
        "white",        # Free space
        "forestgreen",  # Crop rows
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
    ax.set_title("Agricultural Rover - Coverage Replanning")
    ax.grid(color="gray", linewidth=0.5)
    ax.legend()
    plt.tight_layout()
    plt.show()


def main():
    grid = create_field()
    route, completed, skipped = plan_coverage(grid)

    print("=" * 45)
    print("CROP COVERAGE REPLANNING REPORT")
    print("=" * 45)
    print("Completed lanes:", completed)
    print("Skipped lanes:", skipped)

    if not route:
        print("No route could be planned.")
        return

    if not validate_route(grid, route):
        print("ERROR: Route validation failed.")
        return

    print("Route validation: PASSED")
    print("Route cells:", len(route))
    print("Moves:", len(route) - 1)
    print("=" * 45)

    visualize(grid, route)


if __name__ == "__main__":
    main()