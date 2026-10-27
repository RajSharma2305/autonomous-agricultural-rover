
import numpy as np


def create_field(rows=20, cols=20):
    """Create an empty agricultural field."""
    return np.zeros((rows, cols), dtype=int)


def add_obstacles(grid):
    """Add example rocks or blocked areas to the field."""
    obstacles = [
        (4, 5), (5, 5), (6, 5), (7, 5),
        (8, 5), (9, 5),

        (10, 9), (10, 10), (10, 11), (10, 12),
        (10, 13),

        (14, 15), (15, 15), (16, 15),
    ]

    for row, col in obstacles:
        grid[row, col] = 1

    return grid