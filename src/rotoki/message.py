"""Common robotics message definitions and functions."""

from datetime import datetime
from typing import Self

import msgspec
import zenoh


class Message(msgspec.Struct):
    """Base class for all messages."""

    def encode(self) -> bytes:
        return msgspec.msgpack.encode(self)

    @classmethod
    def decode(cls, sample: zenoh.Sample) -> Self:
        return msgspec.msgpack.decode(
            sample.payload.to_bytes(),
            type=cls,
        )

    @classmethod
    def timestamp(cls, sample: zenoh.Sample) -> datetime | None:
        if sample.timestamp is None:
            return None
        return sample.timestamp.get_time()

    @classmethod
    def channel(cls, sample: zenoh.Sample) -> zenoh.KeyExpr:
        return sample.key_expr


class Position(Message):
    x: float
    y: float
    z: float


class Orientation(Message):
    """A quaternion orientation."""

    w: float
    x: float
    y: float
    z: float


class Pose(Message):
    position: Position
    orientation: Orientation | None = None

    @classmethod
    def from_xyz(cls, x: float, y: float, z: float) -> Self:
        """Create a pose from an xyz position."""
        return cls(Position(x, y, z))


class Path(Message):
    poses: list[Pose]


class JointState(Message):
    positions: list[float]
    velocities: list[float] | None = None
    efforts: list[float] | None = None


class Trajectory(Message):
    """Joint states, the time in seconds to reach each one, and the actuators that drive them."""

    states: list[JointState]
    times: list[float]
    actuator_ids: list[int] | None = None


class Velocity(Message):
    x: float
    y: float
    z: float


class Twist(Message):
    linear: Velocity
    angular: Velocity


class Effort(Message):
    """A force or torque."""

    x: float
    y: float
    z: float


class Wrench(Message):
    force: Effort
    torque: Effort
