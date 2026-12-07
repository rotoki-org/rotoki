"""Flying a quadrotor through a path, and a lap that inspects an object from all around."""

from collections.abc import Callable

import mujoco
import numpy as np
import numpy.typing as npt

FlightPath = Callable[[float], tuple[npt.NDArray[np.float64], float]]
"""Where a drone should be at a time, and its heading in radians."""


class Flight:
    """Fly a quadrotor along a path by setting its rotors' thrusts each step."""

    def __init__(
        self,
        model: mujoco.MjModel,
        body: str,
        path: FlightPath,
        position_gains: tuple[float, float] = (4.0, 3.5),
        attitude_gains: tuple[float, float] = (150.0, 22.0),
        max_tilt: float = 0.6,
        max_yaw_torque: float = 0.1,
    ) -> None:
        self.model, self.path = model, path
        self.body = model.body(body).id
        self.mass = float(model.body_subtreemass[self.body])
        self.inertia = model.body_inertia[self.body].copy()
        self.gravity = -model.opt.gravity
        joint = model.body_jntadr[self.body]
        self.qvel = model.jnt_dofadr[joint] + np.arange(6)
        self.rotors = np.array([a for a in range(model.nu) if self._on_body(model, a)])
        self.limits = model.actuator_ctrlrange[self.rotors].T
        self.position_gains, self.attitude_gains = position_gains, attitude_gains
        self.max_tilt, self.max_yaw_torque = max_tilt, max_yaw_torque

    def _on_body(self, model: mujoco.MjModel, actuator: int) -> bool:
        if model.actuator_trntype[actuator] != mujoco.mjtTrn.mjTRN_SITE:
            return False
        return model.site_bodyid[model.actuator_trnid[actuator, 0]] == self.body

    def target(
        self, time: float, rate: float = 1.0, step: float = 0.05
    ) -> tuple[npt.NDArray[np.float64], ...]:
        """The path's position, velocity, and acceleration at a time on it, and its heading.

        The time on the path passes at a rate of path seconds per second, which scales the velocity and acceleration.
        """
        before, _ = self.path(time - step)
        here, heading = self.path(time)
        after, _ = self.path(time + step)
        velocity = rate * (after - before) / (2 * step)
        acceleration = rate**2 * (after - 2 * here + before) / step**2
        return here, velocity, acceleration, np.array(heading)

    def __call__(
        self, data: mujoco.MjData, time: float | None = None, rate: float = 1.0
    ) -> None:
        """Set the rotors' thrusts toward where the path is at a time on it, by default the sim's time."""
        time = data.time if time is None else time
        position, velocity, acceleration, heading = self.target(time, rate)
        stiffness, damping = self.position_gains
        here = data.xpos[self.body]
        moving = data.qvel[self.qvel[:3]]
        force = self.mass * (
            acceleration
            + stiffness * (position - here)
            + damping * (velocity - moving)
            + self.gravity
        )
        force = self._limit_tilt(force)
        rotation = data.xmat[self.body].reshape(3, 3)
        torque = self._attitude_torque(
            data, rotation, _aligned_rotation(force, heading)
        )
        thrust = force @ rotation[:, 2]
        # The free joint's generalized forces: a force in the world and a torque in the body's frame
        self._set_rotors(data, np.r_[thrust * rotation[:, 2], torque])

    def _limit_tilt(self, force: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The force with enough lift to stay up, and no more sideways than the drone can tilt for."""
        # Tilting too far would leave too little thrust to hold the drone up
        lift = max(force[2], 0.5 * self.mass * self.gravity[2])
        sideways = np.linalg.norm(force[:2])
        limited = force.copy()
        if sideways > lift * np.tan(self.max_tilt):
            limited[:2] *= lift * np.tan(self.max_tilt) / sideways
        limited[2] = lift
        return limited

    def _attitude_torque(
        self,
        data: mujoco.MjData,
        rotation: npt.NDArray[np.float64],
        desired: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """The torque, in the body's frame, that turns the drone from its rotation toward a desired one."""
        error = desired.T @ rotation - rotation.T @ desired
        attitude_error = 0.5 * np.array([error[2, 1], error[0, 2], error[1, 0]])
        spin = data.qvel[self.qvel[3:]]  # In the body's frame
        stiffness, damping = self.attitude_gains
        torque = self.inertia * (-stiffness * attitude_error - damping * spin)
        torque += np.cross(spin, self.inertia * spin)
        # The rotors turn the drone about its z the weakest, so cap it there to keep thrust for staying up and level
        torque[2] = np.clip(torque[2], -self.max_yaw_torque, self.max_yaw_torque)
        return torque

    def _set_rotors(self, data: mujoco.MjData, wanted: npt.NDArray[np.float64]) -> None:
        """Set the rotors' controls to the ones whose generalized forces on the free joint come closest to those wanted."""
        moments = _dense_moments(self.model, data)[np.ix_(self.rotors, self.qvel)]
        controls = np.linalg.lstsq(moments.T, wanted, rcond=None)[0]
        data.ctrl[self.rotors] = np.clip(controls, *self.limits)


def _aligned_rotation(
    force: npt.NDArray[np.float64], heading: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """The rotation whose z, along which the rotors push, points along a force, and which faces a heading."""
    up = force / np.linalg.norm(force)
    facing = np.array([np.cos(heading), np.sin(heading), 0.0])
    left = np.cross(up, facing)
    left /= np.linalg.norm(left)
    return np.column_stack([np.cross(left, up), left, up])


def _dense_moments(
    model: mujoco.MjModel, data: mujoco.MjData
) -> npt.NDArray[np.float64]:
    """The actuators' moments as a dense number of actuators by degrees of freedom array."""
    moments = np.zeros((model.nu, model.nv))
    mujoco.mju_sparse2dense(
        moments,
        data.actuator_moment,
        data.moment_rownnz,
        data.moment_rowadr,
        data.moment_colind,
    )
    return moments


def inspection_lap(
    center: npt.ArrayLike,
    axis: float,
    radii: tuple[float, float],
    heights: tuple[float, float],
    speed: float = 1.5,
) -> FlightPath:
    """A lap around an object at a center, facing it all the way, on an ellipse with radii along and across its axis."""
    center = np.asarray(center, dtype=np.float64)
    along, across = radii
    low, high = heights
    direction = np.array([np.cos(axis), np.sin(axis)])
    side = np.array([-direction[1], direction[0]])
    # Ramanujan's approximation of the ellipse's perimeter, to go around at about the speed
    perimeter = np.pi * (
        3 * (along + across) - np.sqrt((3 * along + across) * (along + 3 * across))
    )
    rate = 2 * np.pi * speed / perimeter

    def path(time: float) -> tuple[npt.NDArray[np.float64], float]:
        angle = rate * time - np.pi / 2
        flat = (
            center[:2]
            + along * np.cos(angle) * direction
            + across * np.sin(angle) * side
        )
        height = center[2] + low + (high - low) * np.cos(angle) ** 2
        to_center = center[:2] - flat
        return np.r_[flat, height], float(np.arctan2(to_center[1], to_center[0]))

    return path


def take_off(
    path: FlightPath,
    ground: npt.ArrayLike,
    duration: float = 6.0,
    speed_up: float = 3.0,
) -> FlightPath:
    """Rise from a spot on the ground to where a path starts, easing in and out over a duration, then follow it."""
    ground = np.asarray(ground, dtype=np.float64)

    def flight(time: float) -> tuple[npt.NDArray[np.float64], float]:
        if time < duration:
            start, heading = path(0.0)
            progress = np.clip(time / duration, 0, 1)
            eased = progress**2 * (3 - 2 * progress)
            return ground + eased * (start - ground), heading
        time -= duration
        # Time along the path passes slowly at first, its rate growing steadily to 1
        if time < speed_up:
            return path(time**2 / (2 * speed_up))
        return path(time - speed_up / 2)

    return flight
