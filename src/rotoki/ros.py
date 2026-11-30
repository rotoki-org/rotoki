"""Bridge to ROS 2 nodes on rmw_zenoh."""

import itertools
import os
import time
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import zenoh
from rosbags.typesys import Stores, get_typestore
from rosbags.typesys.stores import ros2_lyrical as ros
from zenoh.ext import Int64, UInt8, z_serialize

from .message import (
    IMAGE_ENCODINGS,
    Effort,
    Image,
    JointState,
    Message,
    Orientation,
    Path,
    PointCloud,
    Pose,
    Position,
    Trajectory,
    Twist,
    Velocity,
    Wrench,
)
from .node import Node

ROUTER = "tcp/localhost:7447"
TYPESTORE = get_typestore(Stores.ROS2_LYRICAL)

ROS_TYPES: dict[type[Message], str] = {
    Position: "geometry_msgs/msg/Point",
    Orientation: "geometry_msgs/msg/Quaternion",
    Velocity: "geometry_msgs/msg/Vector3",
    Effort: "geometry_msgs/msg/Vector3",
    Pose: "geometry_msgs/msg/Pose",
    Twist: "geometry_msgs/msg/Twist",
    Wrench: "geometry_msgs/msg/Wrench",
    Path: "nav_msgs/msg/Path",
    JointState: "sensor_msgs/msg/JointState",
    Trajectory: "trajectory_msgs/msg/JointTrajectory",
    Image: "sensor_msgs/msg/Image",
    PointCloud: "sensor_msgs/msg/PointCloud2",
}

DEFAULT_QOS_FIELDS = {
    "reliability": "",  # reliable
    "durability": "",  # volatile
    "history,depth": ",10",  # keep last 10
    "deadline sec,nsec": ",",  # none
    "lifespan sec,nsec": ",",  # infinite
    "liveliness,lease sec,nsec": ",,",  # automatic, infinite
}
"""Default QoS as rmw_zenoh encodes it, where blank means default, though depth is always written."""

DEFAULT_QOS = ":".join(DEFAULT_QOS_FIELDS.values())


def is_ros_name(name: str) -> bool:
    """Letters, digits, and underscores, not starting with a digit."""
    return name.isascii() and name.isidentifier()


def is_ros_topic(topic: str) -> bool:
    """ROS names separated by slashes, with an optional leading slash."""
    return all(is_ros_name(part) for part in topic.removeprefix("/").split("/"))


def ros_config(router: str = ROUTER) -> zenoh.Config:
    """rmw_zenoh's default session config."""
    config = zenoh.Config()
    config.insert_json5("mode", '"peer"')
    config.insert_json5("connect/endpoints", f'["{router}"]')
    config.insert_json5("scouting/multicast/enabled", "false")
    return config


def topic_key(topic: str, message_type: type[Message], domain_id: int = 0) -> str:
    """<domain>/<topic>/<type>/<type hash>, as rmw_zenoh keys topics."""
    ros_type, type_hash = _ros_type(message_type)
    return f"{domain_id}/{topic.strip('/')}/{ros_type}/{type_hash}"


def encode(message: Message, frame_id: str = "", stamp: int | None = None) -> bytes:
    """Serialize as the ROS equivalent in CDR. stamp is in nanoseconds since the epoch."""
    ros_message = to_ros(message, frame_id, stamp)
    return bytes(TYPESTORE.serialize_cdr(ros_message, ros_message.__msgtype__))


def decode[M: Message](payload: bytes, message_type: type[M]) -> M:
    """Deserialize CDR, ignoring trailing padding, which Fast CDR can leave more of than rosbags allows."""
    if len(payload) < 4 or payload[:2] not in (b"\x00\x00", b"\x00\x01"):
        raise ValueError("invalid or unsupported CDR encapsulation")
    msgdef = TYPESTORE.get_msgdef(ROS_TYPES[message_type])
    deserialize = msgdef.deserialize_cdr_le if payload[1] else msgdef.deserialize_cdr_be
    ros_message, _ = deserialize(memoryview(payload)[4:], 0, msgdef.cls, TYPESTORE)
    return from_ros(ros_message, message_type)


def to_ros(message: Message, frame_id: str = "", stamp: int | None = None) -> Any:

    header = _header(frame_id, time.time_ns() if stamp is None else stamp)
    match message:
        case Position(x, y, z):
            return ros.geometry_msgs__msg__Point(x, y, z)
        case Orientation(w, x, y, z):
            return ros.geometry_msgs__msg__Quaternion(x, y, z, w)
        case Velocity(x, y, z) | Effort(x, y, z):
            return ros.geometry_msgs__msg__Vector3(x, y, z)
        case Pose(position, orientation):
            if orientation is None:
                orientation = Orientation(1, 0, 0, 0)
            return ros.geometry_msgs__msg__Pose(to_ros(position), to_ros(orientation))
        case Twist(linear, angular):
            return ros.geometry_msgs__msg__Twist(to_ros(linear), to_ros(angular))
        case Wrench(force, torque):
            return ros.geometry_msgs__msg__Wrench(to_ros(force), to_ros(torque))
        case Path(poses):
            stamped = [
                ros.geometry_msgs__msg__PoseStamped(header, to_ros(pose))
                for pose in poses
            ]
            return ros.nav_msgs__msg__Path(header, stamped)
        case JointState(positions, velocities, efforts, names):
            return ros.sensor_msgs__msg__JointState(
                header,
                names or [],
                _array(positions),
                _array(velocities),
                _array(efforts),
            )
        case Trajectory(states, times, joint_names):
            points = [
                ros.trajectory_msgs__msg__JointTrajectoryPoint(
                    _array(state.positions),
                    _array(state.velocities),
                    _array(None),
                    _array(state.efforts),
                    _duration(seconds),
                )
                for state, seconds in zip(states, times, strict=True)
            ]
            names = joint_names or (states[0].names if states else None)
            return ros.trajectory_msgs__msg__JointTrajectory(
                header, names or [], points
            )
        case Image(width, height, encoding, data):
            return ros.sensor_msgs__msg__Image(
                header,
                height,
                width,
                encoding,
                0,
                len(data) // height if height else 0,
                np.frombuffer(data, np.uint8),
            )
        case PointCloud(fields, count, data):
            float32 = ros.sensor_msgs__msg__PointField.FLOAT32
            point_step = 4 * len(fields)
            ros_fields: list[Any] = [
                ros.sensor_msgs__msg__PointField(name, 4 * i, float32, 1)
                for i, name in enumerate(fields)
            ]
            return ros.sensor_msgs__msg__PointCloud2(
                header,
                1,
                count,
                ros_fields,
                False,
                point_step,
                point_step * count,
                np.frombuffer(data, np.uint8),
                bool(np.isfinite(message.to_array()).all()),
            )
    raise TypeError(f"no ROS equivalent for {type(message).__name__}")


def from_ros[M: Message](ros_message: Any, message_type: type[M]) -> M:

    if message_type not in _FROM_ROS:
        raise TypeError(f"no ROS equivalent for {message_type.__name__}")
    return cast(M, _FROM_ROS[message_type](ros_message))


class RosNode(Node):
    """A node that exchanges messages with, and is discoverable by, ROS 2 nodes on rmw_zenoh."""

    def __init__(
        self,
        name: str,
        active: bool | None = None,
        config: zenoh.Config | None = None,
        domain_id: int = 0,
    ):
        if not is_ros_name(name):
            raise ValueError(f"invalid ROS node name {name!r}")
        self.domain_id = domain_id
        self.sequence_numbers: dict[str, int] = {}
        self.gids: dict[str, bytes] = {}
        self.ros_entities: set[tuple[str, str]] = set()
        self.entity_ids = itertools.count(1)
        super().__init__(name, active, config if config is not None else ros_config())

    def send_ros(self, topic: str, message: Message, frame_id: str = "") -> None:
        if not self.active:
            return
        self.__declare_entity("MP", topic, type(message))
        key = topic_key(topic, type(message), self.domain_id)
        stamp = time.time_ns()
        sequence_number = self.sequence_numbers.get(key, 0) + 1
        self.sequence_numbers[key] = sequence_number
        gid = self.gids.setdefault(key, os.urandom(16))
        self.send(
            key,
            encode(message, frame_id, stamp),
            attachment(sequence_number, stamp, gid),
        )

    def receive_ros[M: Message](
        self, topic: str, message_type: type[M], function: Callable[[M], None]
    ) -> None:
        if not self.active:
            return
        self.__declare_entity("MS", topic, message_type)
        key = topic_key(topic, message_type, self.domain_id)
        self.receive(
            key,
            lambda sample: function(decode(sample.payload.to_bytes(), message_type)),
        )

    def deactivate(self) -> None:
        super().deactivate()
        self.ros_entities.clear()

    def _declare_liveliness(self, token_name: str) -> None:
        """Also declares the node in rmw_zenoh's format."""
        super()._declare_liveliness(token_name)
        if token_name == self.name:
            super()._declare_liveliness(f"{self.__token_prefix(0)}/NN/%/%/{self.name}")

    def __declare_entity(
        self, kind: str, topic: str, message_type: type[Message]
    ) -> None:
        """Declares a publisher (MP) or subscriber (MS) once per topic."""
        if not is_ros_topic(topic):
            raise ValueError(f"invalid ROS topic name {topic!r}")
        entity = (kind, topic_key(topic, message_type, self.domain_id))
        if entity not in self.ros_entities:
            self.ros_entities.add(entity)
            ros_type, type_hash = _ros_type(message_type)
            name = "%" + topic.strip("/").replace("/", "%")
            super()._declare_liveliness(
                f"{self.__token_prefix(next(self.entity_ids))}/{kind}/%/%/{self.name}"
                f"/{name}/{ros_type}/{type_hash}/{DEFAULT_QOS}"
            )

    def __token_prefix(self, entity_id: int) -> str:

        return f"@ros2_lv/{self.domain_id}/{self.session.zid()}/0/{entity_id}"


def attachment(sequence_number: int, timestamp: int, gid: bytes) -> bytes:
    """Per-sample metadata that ROS subscribers expect."""
    data = z_serialize(
        (Int64(sequence_number), Int64(timestamp), [UInt8(b) for b in gid])
    )
    return data.to_bytes()


def _ros_type(message_type: type[Message]) -> tuple[str, str]:
    """(pkg::msg::dds_::Name_, type hash)"""
    ros_type = ROS_TYPES[message_type]
    package, interface, name = ros_type.split("/")
    return f"{package}::{interface}::dds_::{name}_", TYPESTORE.hash_rihs01(ros_type)


def _header(frame_id: str, stamp: int) -> Any:
    seconds, nanoseconds = divmod(stamp, 1_000_000_000)
    return ros.std_msgs__msg__Header(
        ros.builtin_interfaces__msg__Time(seconds, nanoseconds), frame_id
    )


def _duration(seconds: float) -> Any:
    whole, nanoseconds = divmod(round(seconds * 1e9), 1_000_000_000)
    return ros.builtin_interfaces__msg__Duration(whole, nanoseconds)


def _array(values: list[float] | None) -> np.ndarray:
    return np.asarray(values if values is not None else [], np.float64)


def _list(values: np.ndarray) -> list[float] | None:
    return values.tolist() if len(values) else None


def _joint_state(
    positions: np.ndarray, velocities: np.ndarray, efforts: np.ndarray, names: list[str]
) -> JointState:
    return JointState(
        positions.tolist(), _list(velocities), _list(efforts), list(names) or None
    )


def _trajectory(m: Any) -> Trajectory:
    states = [
        _joint_state(p.positions, p.velocities, p.effort, m.joint_names)
        for p in m.points
    ]
    times = [p.time_from_start.sec + p.time_from_start.nanosec / 1e9 for p in m.points]
    return Trajectory(states, times, list(m.joint_names) or None)


def _image(m: Any) -> Image:
    """Strips row padding and converts to little endian."""
    data = m.data.tobytes()
    if m.encoding in IMAGE_ENCODINGS and m.height:
        dtype, channels = IMAGE_ENCODINGS[m.encoding]
        row = m.width * channels * np.dtype(dtype).itemsize
        rows = np.frombuffer(data, np.uint8).reshape(m.height, m.step)[:, :row]
        pixels = np.ascontiguousarray(rows).view(
            np.dtype(dtype).newbyteorder(">" if m.is_bigendian else "<")
        )
        data = pixels.astype(np.dtype(dtype).newbyteorder("<")).tobytes()
    return Image(m.width, m.height, m.encoding, data)


_POINT_FIELD_TYPES = {
    1: "i1",
    2: "u1",
    3: "i2",
    4: "u2",
    5: "i4",
    6: "u4",
    7: "f4",
    8: "f8",
    9: "i8",
    10: "u8",
    11: "?",
}


def _point_cloud(m: Any) -> PointCloud:
    """Reads any field types, offsets, and padding as float32."""
    if any(field.count != 1 for field in m.fields):
        raise ValueError("point fields with a count other than 1 are not supported")
    order = ">" if m.is_bigendian else "<"
    dtype = np.dtype(
        {
            "names": [field.name for field in m.fields],
            "formats": [
                order + _POINT_FIELD_TYPES[field.datatype] for field in m.fields
            ],
            "offsets": [field.offset for field in m.fields],
            "itemsize": m.point_step,
        }
    )
    rows = np.frombuffer(m.data.tobytes(), np.uint8).reshape(m.height, m.row_step)
    packed: Any = np.frombuffer(rows[:, : m.width * m.point_step].tobytes(), dtype)
    names = [field.name for field in m.fields]
    points = np.stack([packed[name].astype(np.float32) for name in names], axis=-1)
    return PointCloud.from_array(points.reshape(-1, len(names)), names)


_FROM_ROS: dict[type[Message], Callable[[Any], Message]] = {
    Position: lambda m: Position(m.x, m.y, m.z),
    Orientation: lambda m: Orientation(m.w, m.x, m.y, m.z),
    Velocity: lambda m: Velocity(m.x, m.y, m.z),
    Effort: lambda m: Effort(m.x, m.y, m.z),
    Pose: lambda m: Pose(
        from_ros(m.position, Position), from_ros(m.orientation, Orientation)
    ),
    Twist: lambda m: Twist(from_ros(m.linear, Velocity), from_ros(m.angular, Velocity)),
    Wrench: lambda m: Wrench(from_ros(m.force, Effort), from_ros(m.torque, Effort)),
    Path: lambda m: Path([from_ros(stamped.pose, Pose) for stamped in m.poses]),
    JointState: lambda m: _joint_state(m.position, m.velocity, m.effort, m.name),
    Trajectory: _trajectory,
    Image: _image,
    PointCloud: _point_cloud,
}
