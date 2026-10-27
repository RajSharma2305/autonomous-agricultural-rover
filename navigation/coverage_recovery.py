
import heapq
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# AGRICULTURAL ROVER - OBSTACLE-AWARE COVERAGE RECOVERY
# ============================================================

ROWS = 20
COLS = 20

# Grid values:
# 0 = traversable
# 1 = obstacle

START = (6, 1)
GOAL = (1, 17)

# Existing obstacles represented as (row, column) cells.
OBSTACLES = {
    (r, 4) for r in range(5, 7)
} | {
    (12, 7)
}

# Newly detected obstacle.
NEW_OBSTACLE = (2, 1)

# Crop-lane columns used by the coverage planner.
LANE_COLUMNS = [1, 4, 7, 10, 13, 17]

# ============================================================
# 1. CREATE THE GRID
# ============================================================

def create_grid(obstacles):
    grid = np.zeros((ROWS, COLS), dtype=int)

    for row, col in obstacles:
        if 0 <= row < ROWS and 0 <= col < COLS:
            grid[row, col] = 1

    return grid


# ============================================================
# 2. A* PATHFINDING
# ============================================================

def heuristic(a, b):
    """Manhattan distance between two cells."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def get_neighbors(grid, cell):
    row, col = cell

    # Four-directional movement.
    moves = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1)
    ]

    neighbors = []

    for dr, dc in moves:
        nr = row + dr
        nc = col + dc

        if (
            0 <= nr < ROWS
            and 0 <= nc < COLS
            and grid[nr, nc] == 0
        ):
            neighbors.append((nr, nc))

    return neighbors


def astar(grid, start, goal):
    """Return the shortest path, including start and goal."""

    for cell in (start, goal):
        row, col = cell

        if not (0 <= row < ROWS and 0 <= col < COLS):
            return None

        if grid[row, col] == 1:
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

            path.reverse()
            return path

        closed.add(current)

        for neighbor in get_neighbors(grid, current):
            tentative_cost = g_score[current] + 1

            if tentative_cost < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_cost

                priority = (
                    tentative_cost + heuristic(neighbor, goal),
                    tentative_cost,
                    neighbor
                )

                heapq.heappush(open_heap, priority)

    return None


# ============================================================
# 3. GENERATE A COVERAGE ROUTE
# ============================================================

def generate_coverage_route(grid, start, goal):
    """
    Sweep down each crop lane and connect consecutive lanes
    using A* while avoiding obstacles.
    """

    route = [start]
    current = start
    completed_lanes = []

    # Visit lane columns in alternating directions.
    lane_directions = list(LANE_COLUMNS)

    for lane_index, col in enumerate(lane_directions):
        if lane_index % 2 == 0:
            target_rows = range(ROWS)
        else:
            target_rows = range(ROWS - 1, -1, -1)

        lane_cells = [
            (row, col)
            for row in target_rows
            if grid[row, col] == 0
        ]

        # Find a path to each successive crop cell.
        lane_complete = True

        for target in lane_cells:
            if target == current:
                continue

            segment = astar(grid, current, target)

            if segment is None:
                lane_complete = False
                continue

            route.extend(segment[1:])
            current = target

        if lane_complete:
            completed_lanes.append(col)

    # Return to the goal after coverage.
    final_segment = astar(grid, current, goal)

    if final_segment is not None:
        route.extend(final_segment[1:])

    return route, completed_lanes


# ============================================================
# 4. VALIDATE THE ROUTE
# ============================================================

def validate_route(grid, route):
    if not route:
        return False

    for row, col in route:
        if not (0 <= row < ROWS and 0 <= col < COLS):
            return False

        if grid[row, col] == 1:
            return False

    # Ensure each move is to an adjacent cell.
    for first, second in zip(route, route[1:]):
        distance = (
            abs(first[0] - second[0])
            + abs(first[1] - second[1])
        )

        if distance != 1:
            return False

    return True


# ============================================================
# 5. EVALUATE CROP COVERAGE
# ============================================================

def evaluate_coverage(grid, route):
    """
    Evaluate traversable crop cells along the designated lanes.
    Coverage is based on unique cells visited.
    """

    required_cells = {
        (row, col)
        for col in LANE_COLUMNS
        for row in range(ROWS)
        if grid[row, col] == 0
    }

    visited_cells = set(route)
    covered_cells = required_cells & visited_cells
    missing_cells = required_cells - covered_cells

    percentage = (
        100 * len(covered_cells) / len(required_cells)
        if required_cells else 0
    )

    return required_cells, covered_cells, missing_cells, percentage


# ============================================================
# 6. VISUALIZE THE RESULT
# ============================================================

def visualize(grid, route, start, goal, new_obstacle):
    fig, ax = plt.subplots(figsize=(11, 10))

    ax.imshow(
        grid,
        cmap="Greys",
        origin="upper",
        vmin=0,
        vmax=1
    )

    # Crop-lane markers.
    for col in LANE_COLUMNS:
        for row in range(ROWS):
            if grid[row, col] == 0:
                ax.scatter(
                    col, row,
                    s=40,
                    marker="s",
                    color="green",
                    alpha=0.20
                )

    # Rover route.
    if route:
        route_rows = [cell[0] for cell in route]
        route_cols = [cell[1] for cell in route]

        ax.plot(
            route_cols,
            route_rows,
            color="dodgerblue",
            linewidth=2,
            marker=".",
            markersize=3,
            label="Rover route"
        )

    ax.scatter(
        start[1], start[0],
        color="limegreen",
        edgecolors="black",
        s=150,
        label="Start",
        zorder=5
    )

    ax.scatter(
        goal[1], goal[0],
        color="red",
        marker="*",
        s=250,
        label="Goal",
        zorder=5
    )

    ax.scatter(
        new_obstacle[1], new_obstacle[0],
        color="orange",
        marker="X",
        s=180,
        label="New obstacle",
        zorder=6
    )

    ax.set_title("Agricultural Rover - Obstacle-Aware Coverage Recovery")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_xticks(range(COLS))
    ax.set_yticks(range(ROWS))
    ax.grid(alpha=0.25)
    ax.legend(loc="best")

    plt.tight_layout()
    plt.show()


# ============================================================
# 7. MAIN EXECUTION
# ============================================================

def main():
    print("=" * 58)
    print("AGRICULTURAL ROVER - COVERAGE RECOVERY")
    print("=" * 58)

    # A. Plan the original route.
    original_grid = create_grid(OBSTACLES)
    original_route = astar(original_grid, START, GOAL)

    if original_route is None:
        print("ERROR: No original route exists.")
        return

    print("Original route valid:",
          validate_route(original_grid, original_route))
    print("Original route cells:", len(original_route))

    # B. Simulate detection of a new obstacle.
    print("\nNew obstacle detected at:", NEW_OBSTACLE)

    if NEW_OBSTACLE in (START, GOAL):
        print("ERROR: New obstacle overlaps start or goal.")
        return

    updated_obstacles = set(OBSTACLES)
    updated_obstacles.add(NEW_OBSTACLE)
    updated_grid = create_grid(updated_obstacles)

    # C. Replan from the rover's current position.
    recovery_route, completed_lanes = generate_coverage_route(
        updated_grid,
        START,
        GOAL
    )

    if not recovery_route:
        print("ERROR: No coverage route could be generated.")
        return

    route_valid = validate_route(updated_grid, recovery_route)
    final_position = recovery_route[-1]
    goal_reached = final_position == GOAL

    # D. Calculate coverage.
    required, covered, missing, percentage = evaluate_coverage(
        updated_grid,
        recovery_route
    )

    print("\n" + "=" * 58)
    print("COVERAGE RECOVERY REPORT")
    print("=" * 58)

    print("Route valid:", route_valid)
    print("Start position:", START)
    print("Goal position:", GOAL)
    print("Actual final position:", final_position)
    print("Goal reached:", goal_reached)
    print("Completed lanes:", completed_lanes)
    print("Traversable crop cells:", len(required))
    print("Unique crop cells visited:", len(covered))
    print("Missing crop cells:", sorted(missing))
    print(f"Crop coverage: {percentage:.2f}%")
    print("Route cells:", len(recovery_route))
    print("Moves:", len(recovery_route) - 1)

    if not route_valid:
        print("\nWARNING: Route validation failed.")

    if not goal_reached:
        print("\nWARNING: The rover did not reach the goal.")

    if missing:
        print("\nWARNING: Some crop-lane cells remain uncovered.")

    print("=" * 58)

    visualize(
        updated_grid,
        recovery_route,
        START,
        GOAL,
        NEW_OBSTACLE
    )


if __name__ == "__main__":
    main()