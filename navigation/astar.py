
import heapq


def heuristic(a, b):
    """Estimate distance using Manhattan distance."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def get_neighbors(grid, cell):
    """Get valid cells above, below, left and right."""
    row, col = cell

    candidates = [
        (row - 1, col),
        (row + 1, col),
        (row, col - 1),
        (row, col + 1),
    ]

    neighbors = []

    for r, c in candidates:
        inside_grid = (
            0 <= r < grid.shape[0]
            and 0 <= c < grid.shape[1]
        )

        if inside_grid and grid[r, c] == 0:
            neighbors.append((r, c))

    return neighbors


def reconstruct_path(came_from, current):
    """Trace predecessors backward to build the route."""
    path = [current]

    while current in came_from:
        current = came_from[current]
        path.append(current)

    return path[::-1]


def astar(grid, start, goal):
    """Return a shortest path, or None if no path exists."""

    for cell in (start, goal):
        row, col = cell

        if not (
            0 <= row < grid.shape[0]
            and 0 <= col < grid.shape[1]
        ):
            return None

        if grid[row, col] != 0:
            return None

    # Priority queue stores (estimated total cost, cell).
    open_heap = [(heuristic(start, goal), start)]

    came_from = {}
    g_score = {start: 0}
    visited = set()

    while open_heap:
        _, current = heapq.heappop(open_heap)

        if current in visited:
            continue

        if current == goal:
            return reconstruct_path(came_from, current)

        visited.add(current)

        for neighbor in get_neighbors(grid, current):
            if neighbor in visited:
                continue

            tentative_cost = g_score[current] + 1

            if tentative_cost < g_score.get(
                neighbor, float("inf")
            ):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_cost

                estimated_total = (
                    tentative_cost + heuristic(neighbor, goal)
                )

                heapq.heappush(
                    open_heap, (estimated_total, neighbor)
                )

    return None