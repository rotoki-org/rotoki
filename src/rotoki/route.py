"""Routes for a wheeled base over the floor of a height map, from `height_map`, around everything raised on it."""

import heapq
import itertools

import mujoco
import numpy as np
import numpy.typing as npt

from .message import Trajectory
from .navigation import WheeledBase, get_base_pose
from .planning import time_path


def _clearance(raised: npt.NDArray[np.bool_], reach: int) -> npt.NDArray[np.float64]:
    """Each cell's distance in cells to the nearest raised one, up to reach, or reach where none is that near."""
    distance = np.full(raised.shape, float(reach))
    padded = np.pad(raised, reach)
    rows, columns = raised.shape
    for dr, dc in itertools.product(range(-reach, reach + 1), repeat=2):
        if (length := np.hypot(dr, dc)) < reach:
            shifted = padded[
                reach + dr : reach + dr + rows, reach + dc : reach + dc + columns
            ]
            distance[shifted] = np.minimum(distance[shifted], length)
    return distance


def _reachable(
    free: npt.NDArray[np.bool_], seed: tuple[int, int]
) -> npt.NDArray[np.bool_]:
    """The free cells joined to a seed cell, through free cells, diagonals included."""
    reached = np.zeros_like(free)
    reached[seed] = free[seed]
    while True:
        grown = reached.copy()
        grown[1:] |= reached[:-1]
        grown[:-1] |= reached[1:]
        grown[:, 1:] |= grown[:, :-1]
        grown[:, :-1] |= grown[:, 1:]
        grown &= free
        if (grown == reached).all():
            return reached
        reached = grown


class FloorMap:
    """Where a round base can be on a height map's floor, its center `radius` from anything raised.

    It keeps to the floor the base can reach from `start`, an x, y point, so goals on it are ones the base can get to.
    """

    def __init__(
        self,
        heights: npt.NDArray[np.float64],
        half_size: float,
        radius: float,
        start: npt.ArrayLike,
    ) -> None:
        self.half_size = half_size
        self.cell = 2 * half_size / heights.shape[0]
        reach = int(np.ceil(3 * radius / self.cell)) + 1
        clearance = _clearance(heights > 0, reach) * self.cell
        self.clearance = (
            clearance  # From each cell to the nearest raised one, up to 3 radii
        )
        self.free = clearance > radius
        self.free = _reachable(self.free, self.to_cell(*np.asarray(start)[:2]))
        # Rather pass farther from things, at no cost from twice the radius out
        self.cost = 1 + 2 * np.clip(2 - clearance / radius, 0, 1)

    def to_cell(self, x: float, y: float) -> tuple[int, int]:
        """The row, along y, and column, along x, of the cell under a point, clipped to the map."""
        last = self.free.shape[0] - 1
        column = int(np.clip((x + self.half_size) / self.cell, 0, last))
        row = int(np.clip((y + self.half_size) / self.cell, 0, last))
        return row, column

    def to_point(self, row: int, column: int) -> npt.NDArray[np.float64]:
        return (np.array([column, row]) + 0.5) * self.cell - self.half_size

    def nearest_free(self, x: float, y: float) -> npt.NDArray[np.float64]:
        """The free point nearest to a point."""
        rows, columns = np.nonzero(self.free)
        row, column = self.to_cell(x, y)
        closest = np.argmin((rows - row) ** 2 + (columns - column) ** 2)
        return self.to_point(rows[closest], columns[closest])

    def random_free(self, rng: np.random.Generator) -> npt.NDArray[np.float64]:
        rows, columns = np.nonzero(self.free)
        pick = rng.integers(len(rows))
        return self.to_point(rows[pick], columns[pick])

    def find_path(
        self, start: npt.ArrayLike, goal: npt.ArrayLike
    ) -> npt.NDArray[np.float64] | None:
        """The shortest path of free cells from start to goal by A*, cut down to the corners it turns at.

        Returns the x, y points to drive through in order, or None if the goal can't be reached.
        """
        start = np.asarray(start, dtype=np.float64)
        goal = np.asarray(goal, dtype=np.float64)
        start_cell, goal_cell = self.to_cell(*start), self.to_cell(*goal)
        if not (self.free[start_cell] and self.free[goal_cell]):
            return None
        steps = [
            (dr, dc) for dr, dc in itertools.product((-1, 0, 1), repeat=2) if dr or dc
        ]
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        cost = {start_cell: 0.0}
        frontier = [(0.0, start_cell)]
        while frontier:
            _, cell = heapq.heappop(frontier)
            if cell == goal_cell:
                break
            for dr, dc in steps:
                step = (cell[0] + dr, cell[1] + dc)
                if not (
                    0 <= step[0] < self.free.shape[0]
                    and 0 <= step[1] < self.free.shape[1]
                ):
                    continue
                if not self.free[step]:
                    continue
                new_cost = cost[cell] + np.hypot(dr, dc) * self.cost[step]
                if new_cost < cost.get(step, np.inf):
                    cost[step] = new_cost
                    came_from[step] = cell
                    estimate = new_cost + np.hypot(
                        step[0] - goal_cell[0], step[1] - goal_cell[1]
                    )
                    heapq.heappush(frontier, (estimate, step))
        if goal_cell not in cost:
            return None
        cells = [goal_cell]
        while cells[-1] != start_cell:
            cells.append(came_from[cells[-1]])
        points = [np.asarray(start, dtype=np.float64)]
        points += [self.to_point(*cell) for cell in reversed(cells[1:-1])]
        points.append(np.asarray(goal, dtype=np.float64))
        return self._shortcut(points)

    def _is_clear(
        self, start: npt.NDArray[np.float64], end: npt.NDArray[np.float64]
    ) -> bool:
        samples = int(np.ceil(np.linalg.norm(end - start) / (self.cell / 2))) + 1
        return all(
            self.free[self.to_cell(*point)]
            for point in np.linspace(start, end, samples)
        )

    def _shortcut(
        self, points: list[npt.NDArray[np.float64]]
    ) -> npt.NDArray[np.float64]:
        """Drop the points between any two the base can drive straight between."""
        kept = [points[0]]
        index = 0
        while index < len(points) - 1:
            # The farthest point still in a clear straight line from the last kept one
            farther = index + 1
            for later in range(len(points) - 1, index, -1):
                if self._is_clear(points[index], points[later]):
                    farther = later
                    break
            kept.append(points[farther])
            index = farther
        return np.array(kept)


def _limits(
    base: WheeledBase, max_velocity: float, max_angular_velocity: float
) -> list[float]:
    """Speed limits for x, y, and yaw that keep a fifth of the wheels' top speed in hand, like rotoki's plan_route."""
    max_velocity = min(max_velocity, 0.8 * base.max_speed)
    turning_speed = 0.8 * base.max_speed / np.abs(base.wheel_offsets).max()
    return [max_velocity, max_velocity, min(max_angular_velocity, turning_speed)]


def _turn_to(yaw: float, heading: float) -> float:
    """The heading, unwrapped to the angle nearest yaw, so the base turns the short way to it."""
    return yaw + (heading - yaw + np.pi) % (2 * np.pi) - np.pi


def route_through(
    base: WheeledBase,
    data: mujoco.MjData,
    points: npt.NDArray[np.float64],
    heading: float | None = None,
    max_velocity: float = 0.3,
    max_angular_velocity: float = 0.8,
) -> Trajectory:
    """A route for rotoki's drive_route that turns the base in place to face each next point, then drives to it.

    Given a heading, it turns to that at the end.
    """
    x, y, yaw = get_base_pose(base, data)
    poses = [np.array([x, y, yaw])]
    for point in points[1:]:
        last = poses[-1]
        facing = _turn_to(last[2], np.arctan2(point[1] - last[1], point[0] - last[0]))
        poses.append(np.array([last[0], last[1], facing]))
        poses.append(np.array([point[0], point[1], facing]))
    if heading is not None:
        last = poses[-1]
        poses.append(np.array([last[0], last[1], _turn_to(last[2], heading)]))
    limits = _limits(base, max_velocity, max_angular_velocity)
    return time_path(np.array(poses), limits, np.multiply(limits, 2), data.time)


def nudge(
    base: WheeledBase, data: mujoco.MjData, distance: float, max_velocity: float = 0.05
) -> Trajectory:
    """A route for rotoki's drive_route straight ahead by a distance, or back if it's negative, without turning."""
    start = get_base_pose(base, data)
    end = start + [distance * np.cos(start[2]), distance * np.sin(start[2]), 0.0]
    limits = _limits(base, max_velocity, 1.0)
    return time_path(np.array([start, end]), limits, np.multiply(limits, 2), data.time)
