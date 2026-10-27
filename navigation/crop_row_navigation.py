
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from astar import astar

FREE = 0
CROP = 1
OBSTACLE = 3
PATH = 2


def create_crop_field(rows=20, cols=20):
    """Create crop rows and optional obstacles."""
    grid = np.zeros((rows, cols), dtype=int)

    # Vertical crop rows
    crop_columns = [3, 6, 9, 12, 15]

    for col in crop_columns:
        grid[1:rows - 1, col] = CROP

    # Example rocks in two open travel lanes.
    # Remove or move these coordinates to test other layouts.
    obstacles = [
        (5, 4),
        (6, 4),
        (12, 7),
    ]

    for row, col in obstacles:
        if grid[row, col] == FREE:
            grid[row, col] = OBSTACLE

    return grid


def append_segment(path, start, end):
    """Append a straight segment of adjacent grid cells."""
    r1, c1 = start
    r2, c2 = end

    if r1 != r2 and c1 != c2:
        raise ValueError("Segment endpoints must share a row or column.")

    dr = 0 if r1 == r2 else (1 if r2 > r1 else -1)
    dc = 0 if c1 == c2 else (1 if c1 == c2 else -1)

    current = path[-1] if path else start

    if current != start:
        raise ValueError("Segment does not connect to the current route.")

    while current != end:
        current = (current[0] + dr, current[1] + dc)
        path.append(current)


def generate_coverage_waypoints(grid):
    """Generate alternating lane endpoints and headland turns."""
    rows, cols = grid.shape
    top, bottom = 1, rows - 2

    lanes = [1, 4, 7, 10, 13, 16, 18]
    lanes = [col for col in lanes if col < cols]

    # Keep lanes clear of crops and obstacles.
    lanes = [
        col for col in lanes
        if np.all(grid[top:bottom + 1, col] == FREE)
    ]

    if not lanes:
        return []

    waypoints = [(top, lanes[0])]

    for i, col in enumerate(lanes):
        end_row = bottom if i % 2 == 0 else top
        waypoints.append((end_row, col))

        if i == len(lanes) - 1:
            break

        next_col = lanes[i + 1]
        turn_row = rows - 1 if i % 2 == 0 else 0
        next_entry = bottom if i % 2 == 0 else top

        waypoints.extend([
            (turn_row, col),
            (turn_row, next_col),
            (next_entry, next_col),
        ])

    return waypoints


def plan_segment(grid, start, goal):
    """Use A* to connect two waypoints."""
    return astar(grid, start, goal)


def plan_coverage_route(grid, waypoints):
    """Connect waypoints with A*, avoiding blocked cells."""
    if not waypoints:
        return None

    full_path = [waypoints[0]]

    for start, goal in zip(waypoints, waypoints[1:]):
        segment = plan_segment(grid, start, goal)

        if segment is None:
            print(f"Could not connect {start} to {goal}.")
            return None

        full_path.extend(segment[1:])

    return full_path


def validate_route(grid, path):
    """Ensure route cells are free and movements are adjacent."""
    if not path:
        return False

    for row, col in path:
        if not (0 <= row < grid.shape[0] and
                0 <= col < grid.shape[1]):
            return False

        if grid[row, col] != FREE:
            return False

    for current, nxt in zip(path, path[1:]):
        distance = (
            abs(current[0] - nxt[0]) +
            abs(current[1] - nxt[1])
        )

        if distance != 1:
            return False

    return True


def visualize_field(grid, path):
    """Plot crops, obstacles, and the planned route."""
    display = grid.copy()

    if path:
        for row, col in path:
            display[row, col] = PATH

    # Route is drawn last so it never hides an obstacle:
    # route validation rejects all blocked cells.
    cmap = ListedColormap([
        "white",       # 0: free
        "forestgreen", # 1: crop
        "dodgerblue",  # 2: route
        "black",       # 3: obstacle
    ])

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(display, cmap=cmap, vmin=0, vmax=3)

    if path:
        ax.scatter(path[0][1], path[0][0],
                   color="limegreen", edgecolors="black",
                   s=140, label="Start", zorder=3)
        ax.scatter(path[-1][1], path[-1][0],
                   color="red", marker="*", s=220,
                   label="Finish", zorder=3)

    ax.set_xticks(range(grid.shape[1]))
    ax.set_yticks(range(grid.shape[0]))
    ax.set_xticks([x - 0.5 for x in range(1, grid.shape[1])],
                  minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, grid.shape[0])],
                  minor=True)
    ax.grid(which="minor", color="gray", linewidth=0.5)
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_title("Agricultural Rover - Obstacle-Aware Coverage")
    ax.legend()
    plt.tight_layout()
    plt.show()


def main():
    grid = create_crop_field()
    waypoints = generate_coverage_waypoints(grid)
    path = plan_coverage_route(grid, waypoints)

    if path is None:
        print("Coverage route could not be completed safely.")
        return

    if not validate_route(grid, path):
        print("ERROR: Route crosses a crop, obstacle, or invalid cell.")
        return

    print("=" * 48)
    print("OBSTACLE-AWARE CROP COVERAGE")
    print("=" * 48)
    print("Route validation: PASSED")
    print("Moves:", len(path) - 1)
    print("Start:", path[0])
    print("Finish:", path[-1])
    print("Obstacles:", int(np.sum(grid == OBSTACLE)))
    print("Crop cells:", int(np.sum(grid == CROP)))
    print("=" * 48)

    visualize_field(grid, path)


if __name__ == "__main__":
    main()