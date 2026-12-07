"""A chase camera that keeps the viewer behind a robot as it walks and turns."""

from collections.abc import Callable

import mujoco
import numpy as np
import viser
from viser import _messages


class FollowCamera:
    """Keep every viewer's camera `distance` behind a robot's body and `height` above it, looking just ahead of it."""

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
    ) -> None:
        self.server, self.distance, self.height = server, distance, height
        self.side, self.look_height, self.ground = side, look_height, ground
        self.smoothing = smoothing
        self.base = model.body(body).id
        self.enabled = False
        self._time = -np.inf
        self._heading: float | None = None
        self._target = np.zeros(3)
        # How much of the distance it's out, short of anything in the way
        self._reach = 1.0

    def __call__(self, data: mujoco.MjData) -> None:
        if not self.enabled:
            self._heading = None  # Start afresh behind the robot when enabled again
            return
        elapsed = data.time - self._time
        if elapsed == 0:  # Paused, or shown again with nothing moved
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
        self._broadcast(position, look_at)

    def _broadcast(self, position: np.ndarray, look_at: np.ndarray) -> None:
        """Send every viewer the camera, along with the robots rather than apart from them."""
        send = self.server._websock_server.queue_message
        x, y, z = map(float, position)
        send(_messages.SetCameraPositionMessage((x, y, z)))
        x, y, z = map(float, look_at)
        send(_messages.SetCameraLookAtMessage((x, y, z)))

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
