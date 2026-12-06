"""A trotting gait for a Unitree Go2 driven by joint torques, and a follower that steers it through waypoints."""

from collections.abc import Sequence

import mujoco
import numpy as np
import numpy.typing as npt

LEGS = ("FL", "FR", "RL", "RR")
HIPS = np.array(
    [[0.1934, 0.0465], [0.1934, -0.0465], [-0.1934, 0.0465], [-0.1934, -0.0465]]
)
THIGH_OFFSET = (
    0.0955  # From the hip joint out to the thigh, so the foot sits outside the hip
)
THIGH = CALF = 0.213  # Leg segment lengths in m
PHASES = np.array([0.0, 0.5, 0.5, 0.0])  # Diagonal legs move together in a trot


def leg_angles(x: float, y: float, z: float, side: float) -> tuple[float, float, float]:
    """Return the hip, thigh, and calf angles that put a foot at x forward, y out from its nominal spot, and z below its hip, for a leg on the left (side 1) or right (side -1)."""
    # Abduct so the leg's plane passes through the foot, then solve the two links in that plane
    lateral = side * THIGH_OFFSET + y
    length = np.hypot(lateral, z)
    hip = np.arctan2(lateral, -z) - np.arcsin(
        np.clip(side * THIGH_OFFSET / length, -1, 1)
    )
    reach = np.sqrt(max(length**2 - THIGH_OFFSET**2, 1e-6))
    distance = np.clip(np.hypot(x, reach), 0.05, THIGH + CALF - 1e-3)
    cos_knee = (distance**2 - THIGH**2 - CALF**2) / (2 * THIGH * CALF)
    calf = -np.arccos(np.clip(cos_knee, -1.0, 1.0))
    thigh = np.arctan2(-x, reach) - np.arctan2(
        CALF * np.sin(calf), THIGH + CALF * np.cos(calf)
    )
    return float(hip), float(thigh), float(calf)


class Trot:
    """Trots a Go2 at a commanded forward speed in m/s and turn rate in rad/s, set on forward and turn, standing still when both are zero.

    Each step it places the feet along a trot's swing and stance, solves the legs' joint angles, and holds them with
    PD torques on the Go2's torque motors.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        robot: str = "go2",
        height: float = 0.29,
        period: float = 0.3,
        lift: float = 0.1,
        kp: float = 150.0,
        kd: float = 2.0,
    ):
        self.height, self.period, self.lift, self.kp, self.kd = (
            height,
            period,
            lift,
            kp,
            kd,
        )
        self.forward = 0.0
        self.turn = 0.0
        self.actuators = np.array(
            [
                model.actuator(f"{robot}/{leg}_{part}").id
                for leg in LEGS
                for part in ("hip", "thigh", "calf")
            ]
        )
        joints = model.actuator_trnid[self.actuators, 0]
        self.qpos = model.jnt_qposadr[joints]
        self.qvel = model.jnt_dofadr[joints]
        self.limit = model.actuator_ctrlrange[self.actuators, 1]
        # The joints' own damping, which the targets' speed is fed forward through to cancel
        self.damping = model.dof_damping[self.qvel]
        self.base = model.body(f"{robot}/base").id
        self._stepping = 0.0  # Eases from standing (0) to stepping (1) and back
        self._time = None
        self._target = None

    def targets(self, time: float, dt: float) -> npt.NDArray[np.float64]:
        """Return the 12 joint angles the legs should be at, at a sim time."""
        moving = abs(self.forward) > 1e-3 or abs(self.turn) > 1e-3
        self._stepping = float(
            np.clip(self._stepping + (dt / 0.3 if moving else -dt / 0.3), 0.0, 1.0)
        )
        stance = self.period / 2
        angles = []
        for leg, (hip_x, hip_y) in enumerate(HIPS):
            side = 1.0 if hip_y > 0 else -1.0
            foot = np.array([hip_x, hip_y + side * THIGH_OFFSET])
            # How far the ground slides under this foot during one stance, in the body frame
            stride = stance * np.array(
                [self.forward - self.turn * foot[1], self.turn * foot[0]]
            )
            phase = (time / self.period + PHASES[leg]) % 1.0
            if phase < 0.5:  # Stance: the foot pushes back along the ground
                s = phase / 0.5
                x, y = (0.5 - s) * stride
                z = -self.height
            else:  # Swing: the foot lifts and swings forward
                s = (phase - 0.5) / 0.5
                blend = 0.5 - 0.5 * np.cos(np.pi * s)
                x, y = (blend - 0.5) * stride
                z = -self.height + self.lift * self._stepping * np.sin(np.pi * s)
            angles.extend(leg_angles(x, y, z, side))
        return np.array(angles)

    def __call__(self, data: mujoco.MjData) -> None:
        dt = 0.0 if self._time is None else data.time - self._time
        self._time = data.time
        if dt < 0:  # The sim was reset
            self._stepping = 0.0
            self._target = None
            dt = 0.0
        target = self.targets(data.time, dt)
        speed = (
            np.zeros(len(target))
            if self._target is None or dt == 0
            else (target - self._target) / dt
        )
        self._target = target
        position, velocity = data.qpos[self.qpos], data.qvel[self.qvel]
        torque = (
            self.kp * (target - position)
            + self.kd * (speed - velocity)
            + self.damping * speed
        )
        data.ctrl[self.actuators] = np.clip(torque, -self.limit, self.limit)

    def stance(self) -> npt.NDArray[np.float64]:
        """Return the joint angles of standing still, for a keyframe."""
        return np.array(
            [
                a
                for _, hip_y in HIPS
                for a in leg_angles(0.0, 0.0, -self.height, np.sign(hip_y))
            ]
        )


def base_pose(data: mujoco.MjData, trot: Trot) -> tuple[float, float, float]:
    """Return a robot base's x, y, and heading in the world."""
    x, y = data.xpos[trot.base, :2]
    rotation = data.xmat[trot.base].reshape(3, 3)
    return float(x), float(y), float(np.arctan2(rotation[1, 0], rotation[0, 0]))


class Follow:
    """Steers a Trot through waypoints in the world in a loop, turning toward each and slowing to turn."""

    def __init__(
        self,
        trot: Trot,
        waypoints: Sequence[tuple[float, float]],
        speed: float = 0.5,
        reach: float = 0.5,
    ):
        self.trot, self.waypoints, self.speed, self.reach = (
            trot,
            list(waypoints),
            speed,
            reach,
        )
        self.index = 0

    def nearest(self, data: mujoco.MjData) -> None:
        """Start from the waypoint ahead of the closest one, as after a reset."""
        x, y, _ = base_pose(data, self.trot)
        distances = [np.hypot(wx - x, wy - y) for wx, wy in self.waypoints]
        self.index = (int(np.argmin(distances)) + 1) % len(self.waypoints)

    def __call__(self, data: mujoco.MjData) -> None:
        x, y, heading = base_pose(data, self.trot)
        goal_x, goal_y = self.waypoints[self.index]
        if np.hypot(goal_x - x, goal_y - y) < self.reach:
            self.index = (self.index + 1) % len(self.waypoints)
            goal_x, goal_y = self.waypoints[self.index]
        error = (np.arctan2(goal_y - y, goal_x - x) - heading + np.pi) % (
            2 * np.pi
        ) - np.pi
        self.trot.turn = float(np.clip(1.5 * error, -1.0, 1.0))
        self.trot.forward = self.speed * max(0.0, float(np.cos(error))) ** 2
        self.trot(data)
