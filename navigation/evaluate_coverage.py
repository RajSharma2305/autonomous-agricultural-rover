
from serpentine_planner import (
    build_serpentine_route,
    validate_route,
    evaluate_coverage,
    START,
    GOAL,
    LANES,
)

from collections import Counter
import math


def calculate_metrics(route):
    """Calculate route efficiency and movement statistics."""

    if not route:
        print("No route was generated.")
        return

    # Count how many times each cell appears in the route.
    cell_counts = Counter(route)

    # Unique cells include the start and goal positions.
    unique_cells = len(cell_counts)

    # Moves are transitions between consecutive cells.
    total_moves = len(route) - 1

    # Count repeated visits, excluding the first visit to each cell.
    repeated_visits = sum(count - 1 for count in cell_counts.values())

    # Count direction changes.
    direction_changes = 0

    for i in range(1, len(route) - 1):
        previous = route[i - 1]
        current = route[i]
        following = route[i + 1]

        direction1 = (
            current[0] - previous[0],
            current[1] - previous[1],
        )

        direction2 = (
            following[0] - current[0],
            following[1] - current[1],
        )

        if direction1 != direction2:
            direction_changes += 1

    # Calculate theoretical minimum distance to the goal.
    manhattan_distance = (
        abs(START[0] - GOAL[0])
        + abs(START[1] - GOAL[1])
    )

    # Measure the total distance travelled by the rover.
    distance = sum(
        math.dist(previous, current)
        for previous, current in zip(route, route[1:])
    )

    # Calculate how many required lane cells were visited.
    required_lane_cells = {
        (row, col)
        for col in LANES
        for row in range(1, 19)
    }

    # The actual route may include obstacle cells in the grid,
    # so the planner's evaluator remains the authoritative
    # source for the obstacle-aware lane verification.
    visited_cells = set(route)
    covered_lane_cells = len(required_lane_cells & visited_cells)

    lane_coverage = (
        100 * covered_lane_cells / len(required_lane_cells)
        if required_lane_cells else 0
    )

    print("\n" + "=" * 55)
    print("AGRICULTURAL ROVER - ROUTE EFFICIENCY")
    print("=" * 55)

    print("Route valid:", validate_route(route))
    print("Start:", START)
    print("Goal:", GOAL)
    print("Final position:", route[-1])
    print("Goal reached:", route[-1] == GOAL)

    print("\nMOVEMENT METRICS")
    print("Total route cells:", len(route))
    print("Total moves:", total_moves)
    print("Unique cells visited:", unique_cells)
    print("Repeated visits:", repeated_visits)
    print("Direction changes:", direction_changes)
    print(f"Travel distance: {distance:.0f} grid units")
    print("Start-to-goal Manhattan distance:", manhattan_distance)

    print("\nCROP COVERAGE")
    print(
        f"Selected lane-cell coverage: "
        f"{lane_coverage:.2f}%"
    )

    print("=" * 55)


def main():
    route, completed_lanes, skipped_lanes = build_serpentine_route()

    print("Completed lanes:", completed_lanes)
    print("Skipped lanes:", skipped_lanes)

    calculate_metrics(route)

    print("\nDetailed lane evaluation:")
    evaluate_coverage(route)


if __name__ == "__main__":
    main()