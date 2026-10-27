
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from grid_map import create_field, add_obstacles
from astar import astar


def visualize_field(grid, path, start, goal):
    """Plot the field, obstacles, start, goal and path."""

    display_grid = grid.copy()

    if path:
        for row, col in path:
            if (row, col) != start and (row, col) != goal:
                display_grid[row, col] = 2

    # White = free space, black = obstacle, blue = path
    colors = ["white", "black", "dodgerblue"]
    cmap = ListedColormap(colors)

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(display_grid, cmap=cmap, vmin=0, vmax=2)

    ax.scatter(
        start[1], start[0],
        color="green", marker="o", s=150, label="Start"
    )
    ax.scatter(
        goal[1], goal[0],
        color="red", marker="*", s=220, label="Goal"
    )

    ax.set_xticks(range(grid.shape[1]))
    ax.set_yticks(range(grid.shape[0]))
    ax.set_xticks(
        [i - 0.5 for i in range(1, grid.shape[1])],
        minor=True
    )
    ax.set_yticks(
        [i - 0.5 for i in range(1, grid.shape[0])],
        minor=True
    )

    ax.grid(which="minor", color="gray", linewidth=0.5)
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_title("Agricultural Rover - A* Path Planning")
    ax.legend()
    plt.tight_layout()
    plt.show()


def main():
    grid = create_field(20, 20)
    add_obstacles(grid)

    start = (1, 1)
    goal = (18, 18)

    path = astar(grid, start, goal)

    if path is None:
        print("No valid path exists.")
        return

    print("Path found successfully!")
    print("Start:", start)
    print("Goal:", goal)
    print("Number of cells in path:", len(path))
    print("Number of moves:", len(path) - 1)
    print("Path:", path)

    visualize_field(grid, path, start, goal)


if __name__ == "__main__":
    main()