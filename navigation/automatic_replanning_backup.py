
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from astar import astar

FREE = 0
CROP = 1
OBSTACLE = 3
PATH = 2


def create_field(rows=20, cols=20):
    """Create crop rows and test obstacles."""
    grid = np.zeros((rows, cols), dtype=int)

    # Vertical crop rows
    for col in [3, 6, 9, 12, 15]:
        if col < cols:
            grid[1:rows - 1, col] = CROP

    # Example obstacles in travel lanes
    for row, col in [(5, 4), (6, 4), (12, 7)]:
        if grid[row, col] == FREE:
            grid[row, col] = OBSTACLE

    return grid


def get_lanes(grid):
    """Return lanes that are clear of crops and obstacles."""
    rows, cols = grid.shape
    candidates = [1, 4, 7, 10, 13, 16, 18]

    lanes = []
    for col in candidates:
        if col >= cols:
            continue

        if np.all(grid[1:rows - 1, col] == FREE):
            lanes.append(col)

    return lanes


def connect_segment(grid, start, goal):
    """Use A* to connect two points safely."""
    return astar(grid, start, goal)


def plan_coverage(grid):
    """
    Cover reachable lanes in a back-and-forth pattern.
    If a lane cannot be reached, record it as skipped.
    """
    rows, _ = grid.shape
    top, bottom = 1, rows - 2

    lanes = get_lanes(grid)
    if not lanes:
        return [], [], []

    route = []
    completed = []
    skipped = []

    current = (top, lanes[0])
    route.append(current)

    # Alternate the direction of each lane.
    for index, col in enumerate(lanes):
        start_row = top if index % 2 == 0 else bottom
        end_row = bottom if index % 2 == 0 else top
        lane_start = (start_row, col)
        lane_end = (end_row, col)

        # Connect the current position to the next lane entrance.
        connector = connect_segment(grid, current, lane_start)

        if connector is None:
            skipped.append(col)
            continue

        if route:
            route.extend(connector[1:])

        # Plan the full lane traversal.
        lane_path = connect_segment(grid, lane_start, lane_end)

        if lane_path is None:
            skipped.append(col)
            current = lane_start
            continue

        route.extend(lane_path[1:])
        completed.append(col)
        current = lane_end

    return route, completed, skipped


def validate_route(grid, route):
    """Verify the route stays in free cells and moves one cell at a time."""
    if not route:
        return False

    for row, col in route:
        if not (0 <= row < grid.shape[0] and
                0 <= col < grid.shape[1]):
            return False

        if grid[row, col] != FREE:
            return False

    for a, b in zip(route, route[1:]):
        distance = abs(a[0] - b[0]) + abs(a[1] - b[1])
        if distance != 1:
            return False

    return True


def visualize(grid, route):
    """Display crop rows, obstacles and the route."""
    display = grid.copy()

    for row, col in route:
        if display[row, col] == FREE:
            display[row, col] = PATH

    cmap = ListedColormap([
        "white",        # Free
        "forestgreen",  # Crops
        "dodgerblue",   # Route
        "black",        # Obstacles
    ])

    plt.figure(figsize=(10, 8))
    plt.imshow(display, cmap=cmap, vmin=0, vmax=3)
    plt.title("Agricultural Rover - Automatic Lane Replanning")
    plt.xlabel("Column")
    plt.ylabel("Row")
    plt.grid(color="gray", linewidth=0.5)

    if route:
        plt.scatter(route[0][1], route[0][0],
                    color="limegreen", edgecolors="black",
                    s=140, label="Start")
        plt.scatter(route[-1][1], route[-1][0],
                    color="red", marker="*", s=220,
                    label="Finish")
        plt.legend()

    plt.tight_layout()
    plt.show()


def main():
    grid = create_field()
    route, completed, skipped = plan_coverage(grid)

    print("=" * 45)
    print("AUTOMATIC LANE REPLANNING REPORT")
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