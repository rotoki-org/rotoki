"""A Hello Robot Stretch 3 picking a cube up off the floor and dropping it in a basket.

The Stretch reaches out to its right: its lift moves the arm up and down, the arm telescopes sideways, and with the
wrist pitched down the gripper hangs straight below the arm's end. So to pick something up, the base parks beside it,
square to its faces, and the arm reaches across to it.
"""

from collections.abc import Callable, Iterator

import mujoco
import numpy as np
import numpy.typing as npt

from rotoki import Trajectory, drive_route, get_base_pose, get_wheeled_base
from rotoki.examples.splat_environment.route import FloorMap, nudge, route_through

OPEN = 0.02  # The gripper's control for open: 13 cm between the fingertips, clear of a 5 cm cube either side
CLOSED = -0.02  # Squeezing whatever is between the fingers
DOWN = -1.57  # The wrist's pitch pointing the gripper straight down
CARRY_LIFT = 0.5  # m, to carry things high over the floor
REACHES = (
    0.15,
    0.25,
    0.35,
)  # Arm extensions to try parking for, in m, of the 0.52 m it has


def add_basket(
    sim: mujoco.MjSpec,
    center: npt.ArrayLike,
    half_width: float = 0.13,
    height: float = 0.12,
    wall: float = 0.008,
    rgba: tuple[float, float, float, float] = (0.72, 0.55, 0.33, 1.0),
) -> None:
    """Add an open-topped square basket standing on the floor at center, an x, y, z point, as fixed boxes."""
    x, y, z = (float(value) for value in np.asarray(center, dtype=np.float64))
    boxes = {
        "bottom": ((x, y, z + wall), (half_width, half_width, wall)),
        "wall_x0": (
            (x - half_width, y, z + height / 2),
            (wall, half_width, height / 2),
        ),
        "wall_x1": (
            (x + half_width, y, z + height / 2),
            (wall, half_width, height / 2),
        ),
        "wall_y0": (
            (x, y - half_width, z + height / 2),
            (half_width, wall, height / 2),
        ),
        "wall_y1": (
            (x, y + half_width, z + height / 2),
            (half_width, wall, height / 2),
        ),
    }
    for name, (position, size) in boxes.items():
        sim.worldbody.add_geom(
            name=f"basket_{name}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=list(position),
            size=list(size),
            rgba=list(rgba),
        )


def basket_spot(
    floor: FloorMap, start: npt.ArrayLike, within: float = 1.5
) -> npt.NDArray[np.float64]:
    """A spot on open floor for a basket, out of the way: the farthest from start, within a distance of it, with room
    for the basket and the Stretch beside it, or else the roomiest spot."""
    rows, columns = np.nonzero(floor.free)
    points = (np.c_[columns, rows] + 0.5) * floor.cell - floor.half_size
    room = floor.clearance[rows, columns]
    distance = np.linalg.norm(points - np.asarray(start)[:2], axis=1)
    roomy = (room >= 0.55) & (distance <= within)
    if roomy.any():
        return points[roomy][np.argmax(distance[roomy])]
    return points[np.argmax(room)]


def with_basket(
    heights: npt.NDArray[np.float64],
    half_size: float,
    center: npt.ArrayLike,
    half_width: float = 0.16,
) -> npt.NDArray[np.float64]:
    """A height map with a basket at center raised on it, to plan routes around."""
    cells = heights.shape[0]
    coordinates = (np.arange(cells) + 0.5) * 2 * half_size / cells - half_size
    y, x = np.meshgrid(coordinates, coordinates, indexing="ij")
    middle = np.asarray(center, dtype=np.float64)
    inside = (np.abs(x - middle[0]) < half_width) & (np.abs(y - middle[1]) < half_width)
    return np.where(inside, np.maximum(heights, 0.12), heights)


def _smooth(fraction: float) -> float:
    fraction = float(np.clip(fraction, 0, 1))
    return fraction * fraction * (3 - 2 * fraction)


def _yaw(quaternion: npt.NDArray[np.float64]) -> float:
    w, x, y, z = quaternion
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class Stretch:
    """Drive a Stretch named robot to pick up a free-floating `cube` body and drop it in a basket at `basket`.

    Call it with the simulation's data each step; `say` hears what it's doing. It plans its drives on `floor`, which
    should have the basket in it as an obstacle, and `ground` gives the floor's height at an x, y.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        robot: str,
        cube: str,
        basket: npt.ArrayLike,
        floor: FloorMap,
        ground: Callable[[float, float], float],
        say: Callable[[str], None] = print,
        show_route: Callable[[npt.NDArray[np.float64]], None] | None = None,
    ) -> None:
        self.model, self.floor, self.ground, self.say = model, floor, ground, say
        self.show_route = show_route
        self.basket = np.asarray(basket, dtype=np.float64)
        self.base = get_wheeled_base(model, data, robot)
        self.actuators = {
            name: model.actuator(f"{robot}/{name}").id
            for name in (
                "lift",
                "arm",
                "wrist_yaw",
                "wrist_pitch",
                "wrist_roll",
                "gripper",
            )
        }
        self.lift_qpos = model.joint(f"{robot}/joint_lift").qposadr[0]
        self.extension = model.tendon(f"{robot}/extend").id
        self.tips = [
            model.body(f"{robot}/rubber_tip_{side}").id for side in ("left", "right")
        ]
        cube_joint = model.body(cube).jntadr[0]
        self.cube_qpos = model.jnt_qposadr[cube_joint]
        self.cube_qvel = model.jnt_dofadr[cube_joint]
        self.cube_body = model.body(cube).id
        self._measure_hand(data)
        self.data = data
        self.rng = np.random.default_rng()
        self.script: Iterator[None] = self._tidy()
        self._last_time = data.time
        self._put: tuple[float, float] | None = None

    def _measure_hand(self, data: mujoco.MjData) -> None:
        """Find where the open fingertips' midpoint sits from the base, and how far below the lift, with the gripper
        pointing down: it's off the arm's line, as the fingers open to one side more than the other."""
        scratch = mujoco.MjData(self.model)
        scratch.qpos[:] = data.qpos
        scratch.ctrl[:] = data.ctrl
        targets = {
            "lift": 0.6,
            "arm": 0.2,
            "wrist_pitch": DOWN,
            "wrist_roll": 0.0,
            "wrist_yaw": 0.0,
            "gripper": OPEN,
        }
        for name, value in targets.items():
            scratch.ctrl[self.actuators[name]] = value
        while scratch.time < 2.0:
            mujoco.mj_step(self.model, scratch)
        middle = scratch.xpos[self.tips].mean(axis=0)
        x, y, yaw = get_base_pose(self.base, scratch)
        rotation = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        local = rotation @ (middle[:2] - [x, y])
        # The arm telescopes toward the base's -y
        self.hand = local + [0.0, scratch.ten_length[self.extension]]
        self.tip_drop = float(scratch.qpos[self.lift_qpos] - middle[2])

    def hand_at(self, extension: float) -> npt.NDArray[np.float64]:
        """Where the open fingertips' midpoint is from the base, along and across it, at an arm extension."""
        return self.hand - [0.0, extension]

    def cube_pose(self) -> tuple[npt.NDArray[np.float64], float]:
        """The cube's position and its yaw."""
        position = self.data.qpos[self.cube_qpos : self.cube_qpos + 3].copy()
        return position, _yaw(self.data.qpos[self.cube_qpos + 3 : self.cube_qpos + 7])

    def place_cube(self, x: float, y: float, yaw: float = 0.0) -> None:
        """Put the cube on the floor at x, y, as a child might, and go and get it."""
        data = self.data
        data.qpos[self.cube_qpos : self.cube_qpos + 7] = [
            x,
            y,
            self.ground(x, y) + 0.026,
            np.cos(yaw / 2),
            0.0,
            0.0,
            np.sin(yaw / 2),
        ]
        data.qvel[self.cube_qvel : self.cube_qvel + 6] = 0.0
        self.script = self._tidy()

    def parking(
        self, target: npt.ArrayLike, yaw: float = 0.0
    ) -> tuple[float, npt.NDArray[np.float64]] | None:
        """Where to park to reach a target on the floor, beside it at one of REACHES: the heading, and the route there.

        The heading is square to the target's yaw, so the fingers close on a cube's faces. Of the parkings on free
        floor with a route to them, it picks the one with the shortest route, or returns None if there's none.
        """
        start = get_base_pose(self.base, self.data)[:2]
        best: tuple[float, npt.NDArray[np.float64]] | None = None
        best_length = np.inf
        for quarter in range(4):
            heading = yaw + quarter * np.pi / 2
            rotation = np.array(
                [
                    [np.cos(heading), -np.sin(heading)],
                    [np.sin(heading), np.cos(heading)],
                ]
            )
            for extension in REACHES:
                spot = np.asarray(target)[:2] - rotation @ self.hand_at(extension)
                if not self.floor.free[self.floor.to_cell(*spot)]:
                    continue
                points = self.floor.find_path(start, spot)
                if points is None:
                    continue
                length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
                if length < best_length:
                    best, best_length = (float(heading), points), length
        return best

    def put_cube(self, x: float, y: float) -> None:
        """Ask for the cube to be put on the floor at x, y at the next step, from any thread, like the viewer's."""
        self._put = (x, y)

    def __call__(self, data: mujoco.MjData) -> None:
        self.data = data
        if data.time < self._last_time:  # The sim was reset, putting the cube back
            self.script = self._tidy()
        self._last_time = data.time
        if self._put is not None:
            put, self._put = self._put, None
            self.place_cube(*put)
        next(self.script)

    def toss_cube(self) -> None:
        """Put the cube somewhere on the floor the Stretch can reach it, away from the basket."""
        for _ in range(50):
            spot = self.floor.random_free(self.rng)
            yaw = self.rng.uniform(-np.pi / 4, np.pi / 4)
            if (
                np.linalg.norm(spot - self.basket[:2]) > 0.8
                and self.parking(spot, yaw) is not None
            ):
                self.place_cube(*spot, yaw)
                return

    def _move(self, duration: float, **targets: float) -> Iterator[None]:
        """Ease actuators to targets over a duration, so the lift doesn't jerk what the gripper holds."""
        ids = [self.actuators[name] for name in targets]
        start = self.data.ctrl[ids].copy()
        goal = np.array(list(targets.values()))
        began = self.data.time
        while self.data.time < began + duration:
            self.data.ctrl[ids] = start + _smooth(
                (self.data.time - began) / duration
            ) * (goal - start)
            yield
        self.data.ctrl[ids] = goal

    def _wait(self, duration: float) -> Iterator[None]:
        began = self.data.time
        while self.data.time < began + duration:
            yield

    def _drive(self, route: Trajectory, settle: float = 1.0) -> Iterator[None]:
        while self.data.time < route.times[-1] + settle:
            drive_route(self.base, self.data, route)
            yield
        self.data.ctrl[self.base.actuator_ids] = 0.0

    def _go_to(self, target: npt.ArrayLike, yaw: float) -> Iterator[None]:
        """Park beside a target, line the fingers up over it, and reach out over it.

        Raises LookupError if there's nowhere to park within reach of it.
        """
        parking = self.parking(target, yaw)
        if parking is None:
            raise LookupError
        heading, points = parking
        if self.show_route is not None:
            self.show_route(points)
        yield from self._drive(route_through(self.base, self.data, points, heading))
        # Close the last of the gap: drive along the base to line up, and reach across with the arm
        x, y, yaw_now = get_base_pose(self.base, self.data)
        rotation = np.array(
            [[np.cos(yaw_now), np.sin(yaw_now)], [-np.sin(yaw_now), np.cos(yaw_now)]]
        )
        local = rotation @ (np.asarray(target)[:2] - [x, y])
        yield from self._drive(
            nudge(self.base, self.data, local[0] - self.hand[0]), settle=0.5
        )
        yield from self._move(
            2.0, arm=float(np.clip(self.hand[1] - local[1], 0.0, 0.5))
        )

    def _tidy(self) -> Iterator[None]:
        """Fetch the cube to the basket, again whenever it's put back on the floor."""
        yield from self._move(
            2.0,
            lift=CARRY_LIFT,
            arm=0.0,
            wrist_pitch=DOWN,
            wrist_roll=0.0,
            gripper=OPEN,
        )
        while True:
            cube, yaw = self.cube_pose()
            if self._in_basket(cube):
                self.say("The cube is in the basket, till a child takes it out again")
                yield from self._wait(5.0)
                self.toss_cube()
                continue
            self.say("Going to pick up the cube")
            try:
                yield from self._go_to(cube, yaw)
            except LookupError:
                self.say(
                    "Can't reach the cube. Shift+click the floor to put it somewhere else"
                )
                yield from self._wait(1.0)
                continue
            floor = self.ground(*cube[:2])
            yield from self._move(3.0, lift=floor + 0.02 + self.tip_drop)
            yield from self._move(1.5, gripper=CLOSED)
            yield from self._move(3.0, lift=CARRY_LIFT)
            yield from self._move(2.0, arm=0.1)
            if self.cube_pose()[0][2] < floor + 0.2:
                self.say("Missed it, trying again")
                yield from self._move(1.0, gripper=OPEN)
                continue
            self.say("Taking the cube to the basket")
            try:
                yield from self._go_to(self.basket, 0.0)
            except LookupError:
                self.say("Can't reach the basket")
                yield from self._move(3.0, lift=floor + 0.04 + self.tip_drop)
                yield from self._move(1.0, gripper=OPEN)
                continue
            yield from self._move(2.0, lift=self.basket[2] + 0.25 + self.tip_drop)
            yield from self._move(1.0, gripper=OPEN)
            yield from self._wait(1.0)
            yield from self._move(2.0, lift=CARRY_LIFT, arm=0.0)

    def _in_basket(self, position: npt.NDArray[np.float64]) -> bool:
        offset = np.abs(position[:2] - self.basket[:2])
        return bool((offset < 0.13).all() and position[2] < self.basket[2] + 0.12)
