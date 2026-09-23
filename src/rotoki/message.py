"""Common robotics message definitions and functions."""

from datetime import datetime

import msgspec
import zenoh


class Message(msgspec.Struct):
    """Base class for all messages."""

    def encode(self) -> bytes:
        return msgspec.msgpack.encode(self)

    @classmethod
    def decode(cls, sample: zenoh.Sample) -> "Message":
        return msgspec.msgpack.decode(sample.payload.to_bytes(), type=cls)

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

    x: float
    y: float
    z: float
    w: float


class Pose(Message):
    position: Position
    orientation: Orientation


class Path(Message):
    poses: list[Pose]


class Velocity(Message):
    x: float
    y: float
    z: float


class Twist(Message):
    linear: Velocity
    angular: Velocity


class Acceleration(Message):
    x: float
    y: float
    z: float


class Effort(Message):
    """A force or torque."""

    x: float
    y: float
    z: float


class Wrench(Message):
    force: Effort
    torque: Effort


class Joint(Message):
    """A joint state or command."""

    name: str
    position: float = 0.0
    velocity: float = 0.0
    effort: float = 0.0
