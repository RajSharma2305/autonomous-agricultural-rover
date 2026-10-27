
import heapq
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------
# 1. FIELD CONFIGURATION
# --------------------------------------------------

ROWS = 20
COLS = 20

START = (1, 1)
GOAL = (1, 17)

# 0 = free cell, 1 = obstacle
grid = np.zeros((ROWS, COLS), dtype=int)

# Existing obstacles
grid[5:7, 4] = 1
grid[12, 7] = 1

# Simulated newly detected obstacle
NEW_OBSTACLE = (1, 8)


# --------------------------------------------------
# 2. A* PATH PLANNING
# --------------------------------------------------

def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def get_neighbors(cell, grid):
    row, col = cell

    for dr, dc in [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
    ]:
        nr, nc = row + dr, col + dc

        if (
            0 <= nr < grid.shape[0]
            and 0 <= nc < grid.shape[1]
            and grid[nr, nc] == 0
        ):
            yield (nr, nc)


def astar(grid, start, goal):
    if grid[start] == 1 or grid[goal] == 1:
        return []

    open_heap = [(heuristic(start, goal), 0, start)]
    came_from = {}
    g_score = {start: 0}
    closed = set()

    while open_heap:
        _, cost, current = heapq.heappop(open_heap)

        if current in closed:
            continue

        if current == goal:
            path = [current]

            while current in came_from:
                current = came_from[current]
                path.append(current)

            return path[::-1]

        closed.add(current)

        for neighbor in get_neighbors(current, grid):
            new_cost = cost + 1

            if new_cost < g_score.get(neighbor, float("inf")):
                g_score[neighbor] = new_cost
                came_from[neighbor] = current

                priority = new_cost + heuristic(neighbor, goal)

                heapq.heappush(
                    open_heap,
                    (priority, new_cost, neighbor),
                )

    return []


# --------------------------------------------------
# 3. ROUTE VALIDATION
# --------------------------------------------------

def validate_path(path, grid):
    if not path:
        return False

    for cell in path:
        if grid[cell] == 1:
            return False

    for current, nxt in zip(path, path[1:]):
        if heuristic(current, nxt) != 1:
            return False

    return path[0] == START and path[-1] == GOAL


# --------------------------------------------------
# 4. SIMULATE DYNAMIC OBSTACLE
# --------------------------------------------------

def main():
    print("=" * 50)
    print("AGRICULTURAL ROVER - DYNAMIC REPLANNING")
    print("=" * 50)

    # Plan the initial route
    original_path = astar(grid, START, GOAL)

    if not original_path:
        print("No initial path found.")
        return

    print(f"Initial route length: {len(original_path) - 1} moves")

    # Copy the grid and simulate detecting an obstacle
    updated_grid = grid.copy()
    updated_grid[NEW_OBSTACLE] = 1

    print(f"New obstacle detected at: {NEW_OBSTACLE}")

    # Check whether the new obstacle blocks the original route
    if NEW_OBSTACLE in original_path:
        print("Obstacle blocks the original route.")
        print("Replanning with A*...")

        # Replan from the current position, before the obstacle
        obstacle_index = original_path.index(NEW_OBSTACLE)

        if obstacle_index == 0:
            print("Obstacle blocks the rover's current position.")
            return

        current_position = original_path[obstacle_index - 1]

        new_path = astar(
            updated_grid,
            current_position,
            GOAL,
        )

        displayed_path = (
            original_path[:obstacle_index] + new_path
            if new_path else original_path[:obstacle_index]
        )

    else:
        print("Original route is unaffected.")
        new_path = original_path
        displayed_path = original_path

    valid = validate_path(new_path, updated_grid)

    print(f"Replanned path valid: {valid}")

    if new_path:
        print(f"New route length: {len(new_path) - 1} moves")
        print(f"Goal reached: {new_path[-1] == GOAL}")
    else:
        print("No safe route to the goal was found.")

    # --------------------------------------------------
    # 5. VISUALIZATION
    # --------------------------------------------------

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Original route
    axes[0].imshow(grid, cmap="Greys", origin="upper")
    axes[0].plot(
        [c for r, c in original_path],
        [r for r, c in original_path],
        linewidth=2,
        label="Original route",
    )
    axes[0].scatter(START[1], START[0], marker="o", s=90, label="Start")
    axes[0].scatter(GOAL[1], GOAL[0], marker="*", s=160, label="Goal")
    axes[0].set_title("Original A* Route")
    axes[0].legend()

    # Updated route
    axes[1].imshow(updated_grid, cmap="Greys", origin="upper")

    if displayed_path:
        axes[1].plot(
            [c for r, c in displayed_path],
            [r for r, c in displayed_path],
            linewidth=2,
            label="Route",
        )

    axes[1].scatter(START[1], START[0], marker="o", s=90, label="Start")
    axes[1].scatter(GOAL[1], GOAL[0], marker="*", s=160, label="Goal")
    axes[1].scatter(
        NEW_OBSTACLE[1],
        NEW_OBSTACLE[0],
        marker="X",
        s=130,
        label="New obstacle",
    )
    axes[1].set_title("After Obstacle Detection")
    axes[1].legend()

    for ax in axes:
        ax.set_xlabel("Column")
        ax.set_ylabel("Row")
        ax.set_xticks(range(COLS))
        ax.set_yticks(range(ROWS))
        ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()