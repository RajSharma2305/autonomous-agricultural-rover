
import heapq
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# AGRICULTURAL ROVER: INTEGRATED COVERAGE + OBSTACLE AVOIDANCE
# ============================================================

ROWS = 20
COLS = 20

START = (1, 1)
GOAL = (1, 17)

# Grid: 0 = free cell, 1 = obstacle
EXISTING_OBSTACLES = {
    (5, 4), (6, 4),
    (12, 7)
}

# Simulated obstacle detected while the rover is moving
NEW_OBSTACLE = (1, 8)

# Vertical crop lanes to cover
LANE_COLUMNS = [1, 4, 7, 10, 13, 17]


def create_grid():
    grid = np.zeros((ROWS, COLS), dtype=int)

    for cell in EXISTING_OBSTACLES:
        grid[cell] = 1

    return grid


def heuristic(a, b):
    """Manhattan distance for four-directional movement."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def get_neighbors(grid, cell):
    """Return traversable cells directly adjacent to a cell."""
    row, col = cell

    for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        nr = row + dr
        nc = col + dc

        if (
            0 <= nr < grid.shape[0]
            and 0 <= nc < grid.shape[1]
            and grid[nr, nc] == 0
        ):
            yield (nr, nc)


def astar(grid, start, goal):
    """Find a shortest path without crossing obstacles."""

    if grid[start] != 0 or grid[goal] != 0:
        return None

    # Priority queue entries: (estimated total cost, actual cost, cell)
    frontier = [(heuristic(start, goal), 0, start)]
    came_from = {}
    cost_so_far = {start: 0}

    while frontier:
        _, current_cost, current = heapq.heappop(frontier)

        # Ignore outdated queue entries.
        if current_cost != cost_so_far.get(current):
            continue

        if current == goal:
            path = [goal]

            while path[-1] != start:
                path.append(came_from[path[-1]])

            return path[::-1]

        for neighbor in get_neighbors(grid, current):
            new_cost = current_cost + 1

            if new_cost < cost_so_far.get(neighbor, float("inf")):
                cost_so_far[neighbor] = new_cost
                came_from[neighbor] = current

                priority = new_cost + heuristic(neighbor, goal)

                heapq.heappush(
                    frontier,
                    (priority, new_cost, neighbor)
                )

    return None


def connect_route(grid, route, target):
    """Connect the route's current endpoint to a target using A*."""
    if not route:
        return None

    current = route[-1]
    connector = astar(grid, current, target)

    if connector is None:
        return None

    return route + connector[1:]


def build_coverage_route(grid, start, goal):
    """
    Generate a serpentine crop-lane route.

    Each lane is traversed from one end to the other.
    A* connects consecutive lane endpoints and avoids obstacles.
    """

    route = [start]
    current = start

    for lane_index, col in enumerate(LANE_COLUMNS):
        # Alternate the traversal direction for each lane.
        if lane_index % 2 == 0:
            lane_rows = range(1, 19)
        else:
            lane_rows = range(18, 0, -1)

        lane_cells = [
            (row, col)
            for row in lane_rows
            if grid[row, col] == 0
        ]

        if not lane_cells:
            continue

        # Reach the first cell of the lane.
        if current != lane_cells[0]:
            updated_route = connect_route(
                grid, route, lane_cells[0]
            )

            if updated_route is None:
                print(f"Could not reach lane column {col}.")
                continue

            route = updated_route
            current = route[-1]

        # Traverse the lane, connecting every consecutive cell.
        for target in lane_cells[1:]:
            updated_route = connect_route(grid, route, target)

            if updated_route is None:
                print(f"Could not reach lane cell {target}.")
                break

            route = updated_route
            current = route[-1]

    # Finally, connect the last coverage point to the goal.
    if current != goal:
        updated_route = connect_route(grid, route, goal)

        if updated_route is None:
            print("Could not connect the coverage route to the goal.")
            return None

        route = updated_route

    return route


def validate_route(grid, route, start, goal):
    """Check endpoints, obstacles, boundaries, and adjacent moves."""

    if not route:
        return False

    if route[0] != start or route[-1] != goal:
        return False

    for row, col in route:
        if not (0 <= row < ROWS and 0 <= col < COLS):
            return False

        if grid[row, col] == 1:
            return False

    for first, second in zip(route, route[1:]):
        if heuristic(first, second) != 1:
            return False

    return True


def plot_routes(
    grid,
    original_route,
    replanned_route,
    current_position,
    obstacle
):
    """Plot the original route and the replanned route."""

    fig, axes = plt.subplots(1, 2, figsize=(15, 8))

    plot_data = [
        (axes[0], original_route, "Original Coverage Route", False),
        (axes[1], replanned_route, "After Obstacle Detection", True)
    ]

    for ax, route, title, show_current in plot_data:
        # Show obstacles in black and free cells in white.
        ax.imshow(
            grid,
            cmap=plt.matplotlib.colors.ListedColormap(
                ["white", "black"]
            ),
            vmin=0,
            vmax=1,
            origin="upper"
        )

        if route:
            rows = [cell[0] for cell in route]
            cols = [cell[1] for cell in route]

            ax.plot(
                cols, rows,
                "-o",
                color="dodgerblue",
                markersize=2.5,
                linewidth=1.5,
                label="Rover route"
            )

        ax.scatter(
            START[1], START[0],
            color="green", s=100,
            label="Start", zorder=5
        )

        ax.scatter(
            GOAL[1], GOAL[0],
            color="red", marker="*",
            s=200, label="Goal", zorder=5
        )

        ax.scatter(
            obstacle[1], obstacle[0],
            color="orange", marker="X",
            s=150, label="New obstacle", zorder=6
        )

        if show_current:
            ax.scatter(
                current_position[1], current_position[0],
                color="purple", marker="D",
                s=80, label="Rover at detection", zorder=7
            )

        ax.set_title(title)
        ax.set_xlabel("Column")
        ax.set_ylabel("Row")
        ax.set_xticks(range(COLS))
        ax.set_yticks(range(ROWS))
        ax.grid(alpha=0.25)
        ax.legend(loc="best")

    plt.tight_layout()
    plt.show()


def main():
    grid = create_grid()

    print("=" * 55)
    print("AGRICULTURAL ROVER - INTEGRATED NAVIGATION")
    print("=" * 55)

    # --------------------------------------------------------
    # STEP 1: Generate the original coverage route
    # --------------------------------------------------------
    original_route = build_coverage_route(grid, START, GOAL)

    if not original_route:
        print("ERROR: Could not generate the original route.")
        return

    original_valid = validate_route(
        grid, original_route, START, GOAL
    )

    print("\nINITIAL COVERAGE ROUTE")
    print("Route valid:", original_valid)
    print("Start:", original_route[0])
    print("Goal:", original_route[-1])
    print("Route cells:", len(original_route))
    print("Moves:", len(original_route) - 1)

    if not original_valid:
        print("ERROR: Initial route validation failed.")
        return

    # --------------------------------------------------------
    # STEP 2: Simulate the rover moving along its route
    # --------------------------------------------------------
    # Choose a point safely before the new obstacle.
    current_index = min(5, len(original_route) - 1)
    current_position = original_route[current_index]

    obstacle = NEW_OBSTACLE

    # Do not place an obstacle on the rover or the goal.
    if obstacle == current_position or obstacle == GOAL:
        print("ERROR: New obstacle overlaps the rover or goal.")
        return

    print("\nOBSTACLE DETECTION")
    print("Rover's current position:", current_position)
    print("New obstacle detected:", obstacle)

    # --------------------------------------------------------
    # STEP 3: Add the obstacle and replan from current position
    # --------------------------------------------------------
    grid[obstacle] = 1

    replanned_route = astar(
        grid,
        current_position,
        GOAL
    )

    if replanned_route is None:
        print("\nNo safe route to the goal exists.")
        print("The rover must stop and request another plan.")
        return

    # --------------------------------------------------------
    # STEP 4: Validate the replanned route
    # --------------------------------------------------------
    replanned_valid = validate_route(
        grid,
        replanned_route,
        current_position,
        GOAL
    )

    obstacle_avoided = all(
        cell != obstacle for cell in replanned_route
    )

    goal_reached = replanned_route[-1] == GOAL

    print("\nREPLANNING RESULTS")
    print("Replanned route valid:", replanned_valid)
    print("Final position:", replanned_route[-1])
    print("Goal reached:", goal_reached)
    print("Obstacle avoided:", obstacle_avoided)
    print("Replanned route cells:", len(replanned_route))
    print("Replanned moves:", len(replanned_route) - 1)

    if not replanned_valid or not goal_reached or not obstacle_avoided:
        print("\nFAIL: Replanned route did not pass validation.")
        return

    print("\nSUCCESS: The rover has a valid path to the goal.")
    print("The new route begins at the rover's current position.")

    # --------------------------------------------------------
    # STEP 5: Visualize the results
    # --------------------------------------------------------
    plot_routes(
        grid,
        original_route,
        replanned_route,
        current_position,
        obstacle
    )


if __name__ == "__main__":
    main()