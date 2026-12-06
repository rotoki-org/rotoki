"""A chase camera that keeps the viewer behind a robot as it walks and turns."""

from collections.abc import Callable

import mujoco
import numpy as np
import viser


class FollowCamera:
    """Keep every viewer's camera `distance` behind a robot's body and `height` above it, looking just ahead of it.

    It looks at a point `look_height` above the body, to frame a tall robot rather than its base.

    It sits `side` degrees off straight behind, to the robot's right, so the view takes in the robot's side and legs.

    Given the `ground`'s height at an x, y, like a height map's, it comes in closer when a wall or anything else on the
    ground stands between it and the robot, as a splat seen from behind its walls is a blur.

    It follows the robot's heading, eased over about `smoothing` seconds so a trot's sway doesn't shake the view. Call
    it with the simulation's data each step while `enabled`; it moves the cameras `rate` times a second, and the
    cameras can't be orbited meanwhile. It places the cameras in world coordinates, so leave the viewer's own Track
    camera off.
    """

    def __init__(
        self,
        server: viser.ViserServer,
        model: mujoco.MjModel,
        body: str,
        distance: float = 1.6,
        height: float = 0.72,
        side: float = 30.0,
        look_height: float = 0.0,
        ground: Callable[[float, float], float] | None = None,
        smoothing: float = 0.4,
        rate: float = 30.0,
    ) -> None:
        self.server, self.distance, self.height = server, distance, height
        self.side, self.look_height, self.ground = side, look_height, ground
        self.smoothing, self.rate = smoothing, rate
        self.base = model.body(body).id
        self.enabled = False
        self._time = -np.inf
        self._heading: float | None = None
        self._target = np.zeros(3)
        self._reach = (
            1.0  # How much of the distance it's out, short of anything in the way
        )

    def __call__(self, data: mujoco.MjData) -> None:
        if not self.enabled:
            self._heading = None  # Start afresh behind the robot when enabled again
            return
        elapsed = data.time - self._time
        if 0 <= elapsed < 1 / self.rate:
            return
        self._time = data.time
        target = data.xpos[self.base].copy()
        heading = float(np.arctan2(data.xmat[self.base][3], data.xmat[self.base][0]))
        if self._heading is None or elapsed < 0:  # Just enabled, or the sim reset
            self._heading, self._target, self._reach = heading, target, 1.0
        else:
            blend = 1 - np.exp(-elapsed / self.smoothing)
            turn = (heading - self._heading + np.pi) % (2 * np.pi) - np.pi
            self._heading += blend * turn
            self._target += blend * (target - self._target)
        ahead = np.array([np.cos(self._heading), np.sin(self._heading), 0.0])
        # Turn back from behind the robot toward its right, clockwise seen from above
        around = self._heading + np.pi + np.radians(self.side)
        back = np.array([np.cos(around), np.sin(around), 0.0])
        look_at = self._target + 0.3 * ahead + [0.0, 0.0, self.look_height]
        position = self._target + self.distance * back + [0.0, 0.0, self.height]
        reach = self._clear_reach(look_at, position)
        # Come in at once, so nothing hides the robot, and back out gently
        if reach < self._reach:
            self._reach = reach
        else:
            self._reach += (1 - np.exp(-elapsed / (4 * self.smoothing))) * (
                reach - self._reach
            )
        position = look_at + self._reach * (position - look_at)
        for client in self.server.get_clients().values():
            with client.atomic():
                # Setting the position moves the look-at point along with it, so set that after
                client.camera.position = position
                client.camera.look_at = look_at

    def _clear_reach(
        self, start: np.ndarray, end: np.ndarray, margin: float = 0.15
    ) -> float:
        """How far from start toward end, as a fraction, before the ground comes within margin of the line."""
        if self.ground is None:
            return 1.0
        for fraction in np.linspace(0, 1, 41)[1:]:
            x, y, z = start + fraction * (end - start)
            if self.ground(x, y) > z - margin:
                return max(fraction - 0.1, 0.2)
        return 1.0
