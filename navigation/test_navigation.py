
import numpy as np

from astar import astar


def test_obstacle_avoidance():
    grid = np.zeros((5, 5), dtype=int)

    # Create a wall with one open passage at the bottom.
    grid[1:4, 2] = 1

    path = astar(grid, (2, 0), (2, 4))

    assert path is not None, "A valid path should exist."

    # Verify no path cell is an obstacle.
    for row, col in path:
        assert grid[row, col] == 0

    # Verify every step is horizontal or vertical.
    for current, nxt in zip(path, path[1:]):
        distance = (
            abs(current[0] - nxt[0])
            + abs(current[1] - nxt[1])
        )
        assert distance == 1

    print("PASS: Rover avoids obstacles.")


def test_unreachable_goal():
    grid = np.zeros((5, 5), dtype=int)

    # A complete wall separates the start and goal.
    grid[2, :] = 1

    path = astar(grid, (0, 0), (4, 4))

    assert path is None
    print("PASS: Unreachable goal detected.")


if __name__ == "__main__":
    test_obstacle_avoidance()
    test_unreachable_goal()
    print("All navigation tests passed.")