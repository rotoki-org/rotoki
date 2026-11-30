"""Common robotics message definitions and functions."""

from datetime import datetime
from typing import Self

import msgspec
import numpy as np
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

    @classmethod
    def from_rpy(cls, roll: float, pitch: float, yaw: float) -> Self:
        """Create an orientation from roll, pitch, and yaw in radians, applied about fixed x, y, then z axes as in URDF."""
        cr, sr = np.cos(roll / 2), np.sin(roll / 2)
        cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
        cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
        return cls(
            float(cr * cp * cy + sr * sp * sy),
            float(sr * cp * cy - cr * sp * sy),
            float(cr * sp * cy + sr * cp * sy),
            float(cr * cp * sy - sr * sp * cy),
        )

    def to_array(self) -> np.ndarray:
        """Return the quaternion as a wxyz array."""
        return np.array([self.w, self.x, self.y, self.z])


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
    names: list[str] | None = None


class Trajectory(Message):
    """Joint states, the time in seconds to reach each one, and the names of the joints they position."""

    states: list[JointState]
    times: list[float]
    joint_names: list[str] | None = None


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


IMAGE_ENCODINGS: dict[str, tuple[type[np.generic], int]] = {
    "mono8": (np.uint8, 1),
    "mono16": (np.uint16, 1),
    "rgb8": (np.uint8, 3),
    "bgr8": (np.uint8, 3),
    "rgba8": (np.uint8, 4),
    "bgra8": (np.uint8, 4),
}


class Image(Message):
    width: int
    height: int
    encoding: str
    data: bytes

    @classmethod
    def from_array(cls, pixels: np.ndarray, encoding: str = "rgb8") -> Self:
        """Create an image from a (height, width) or (height, width, channels) array."""
        dtype, channels = IMAGE_ENCODINGS[encoding]
        shape = pixels.shape[:2] if channels == 1 else (*pixels.shape[:2], channels)
        if pixels.shape != shape:
            raise ValueError(f"{encoding} expects shape {shape}, got {pixels.shape}")
        height, width = shape[:2]
        return cls(width, height, encoding, pixels.astype(dtype, copy=False).tobytes())

    def to_array(self) -> np.ndarray:
        """Return the pixels as a read-only (height, width) or (height, width, channels) array."""
        dtype, channels = IMAGE_ENCODINGS[self.encoding]
        shape = (
            (self.height, self.width)
            if channels == 1
            else (self.height, self.width, channels)
        )
        return np.frombuffer(self.data, dtype).reshape(shape)


class PointCloud(Message):
    fields: list[str]
    count: int
    data: bytes

    @classmethod
    def from_array(cls, points: np.ndarray, fields: list[str] | None = None) -> Self:
        """Create a point cloud from a (count, len(fields)) array, with fields defaulting to x, y, z."""
        fields = fields if fields is not None else ["x", "y", "z"]
        if points.ndim != 2 or points.shape[1] != len(fields):
            raise ValueError(
                f"{fields} expects shape (count, {len(fields)}), got {points.shape}"
            )
        return cls(fields, len(points), points.astype(np.float32, copy=False).tobytes())

    def to_array(self) -> np.ndarray:
        """Return the points as a read-only (count, len(fields)) float32 array."""
        return np.frombuffer(self.data, np.float32).reshape(
            self.count, len(self.fields)
        )
