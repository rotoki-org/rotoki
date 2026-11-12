import socket
import struct
import threading
from typing import Any

import numpy as np
import pytest
import zenoh

from rotoki.message import (
    Effort,
    Image,
    JointState,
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
from rotoki.ros import (
    TYPESTORE,
    RosNode,
    attachment,
    decode,
    encode,
    from_ros,
    ros,
    ros_config,
    to_ros,
    topic_key,
)

MESSAGES = [
    Position(1, 2, 3),
    Orientation(0.5, 0.5, -0.5, 0.5),
    Velocity(1, 0, -1),
    Effort(0, 2, 0),
    Pose(Position(1, 2, 3), Orientation(1, 0, 0, 0)),
    Twist(Velocity(1, 0, 0), Velocity(0, 0, 0.5)),
    Wrench(Effort(0, 0, 9.8), Effort(0.1, 0, 0)),
    Path([Pose(Position(0, 0, 0), Orientation(1, 0, 0, 0))] * 2),
    JointState([0.1, 0.2], [1.0, 2.0], [3.0, 4.0], ["shoulder", "elbow"]),
    JointState([0.1, 0.2]),
    Trajectory(
        [JointState([0, 0], names=["a", "b"]), JointState([1, -2], names=["a", "b"])],
        [0, 1.5],
    ),
    Image.from_array(np.arange(24, dtype=np.uint8).reshape(2, 4, 3), "rgb8"),
    Image.from_array(np.arange(8, dtype=np.uint16).reshape(2, 4), "mono16"),
    PointCloud.from_array(np.arange(12).reshape(4, 3)),
]


@pytest.mark.parametrize("message", MESSAGES, ids=lambda m: type(m).__name__)
def test_cdr_round_trip(message):
    assert decode(encode(message, "base_link"), type(message)) == message


def test_pose_without_orientation_is_identity():
    decoded = decode(encode(Pose.from_xyz(1, 2, 3)), Pose)

    assert decoded.orientation == Orientation(1, 0, 0, 0)


def test_point_cdr_bytes():
    header = b"\x00\x01\x00\x00"  # little endian CDR encapsulation

    assert encode(Position(1, 2, 3)) == header + struct.pack("<3d", 1, 2, 3)


def test_header_frame_and_stamp():
    ros_message = to_ros(JointState([0.0]), "base_link", 3_500_000_000)

    assert ros_message.header.frame_id == "base_link"
    assert (ros_message.header.stamp.sec, ros_message.header.stamp.nanosec) == (
        3,
        500_000_000,
    )


def test_topic_key():
    assert topic_key("/robot/cmd_vel", Twist, 7) == (
        "7/robot/cmd_vel/geometry_msgs::msg::dds_::Twist_/"
        "RIHS01_9c45bf16fe0983d80e3cfe750d6835843d265a9a6c46bd2e609fcddde6fb8d2a"
    )


def test_attachment_bytes():
    gid = bytes(range(16))

    assert attachment(1, 2, gid) == (
        struct.pack("<qq", 1, 2) + b"\x10" + gid  # 16 byte gid with its length
    )


def test_image_from_ros_strips_row_padding_and_swaps_big_endian():
    pixels = np.arange(8, dtype=np.uint16).reshape(2, 4)
    padded = np.zeros((2, 12), np.uint8)
    padded[:, :8] = pixels.astype(">u2").view(np.uint8)
    ros_image = ros.sensor_msgs__msg__Image(
        to_ros(JointState([])).header, 2, 4, "mono16", 1, 12, padded.ravel()
    )

    image = from_ros(ros_image, Image)

    np.testing.assert_array_equal(image.to_array(), pixels)


def test_point_cloud_from_ros_reads_mixed_fields_and_padding():
    PointField = ros.sensor_msgs__msg__PointField
    dtype = np.dtype(
        {
            "names": ["x", "i"],
            "formats": ["<f8", "<u2"],
            "offsets": [0, 12],
            "itemsize": 16,
        }
    )
    packed: Any = np.zeros(3, dtype)
    packed["x"] = [1.5, 2.5, 3.5]
    packed["i"] = [10, 20, 30]
    fields: list[Any] = [
        PointField("x", 0, PointField.FLOAT64, 1),
        PointField("i", 12, PointField.UINT16, 1),
    ]
    ros_cloud = ros.sensor_msgs__msg__PointCloud2(
        to_ros(JointState([])).header,
        1,
        3,
        fields,
        False,
        16,
        48,
        packed.view(np.uint8),
        True,
    )

    cloud = from_ros(
        TYPESTORE.deserialize_cdr(
            TYPESTORE.serialize_cdr(ros_cloud, ros_cloud.__msgtype__),
            ros_cloud.__msgtype__,
        ),
        PointCloud,
    )

    assert cloud.fields == ["x", "i"]
    np.testing.assert_array_equal(cloud.to_array(), [[1.5, 10], [2.5, 20], [3.5, 30]])


def test_send_and_receive_ros_over_zenoh():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    endpoint = f"tcp/127.0.0.1:{port}"
    listener = zenoh.Config()
    listener.insert_json5("listen/endpoints", f'["{endpoint}"]')
    listener.insert_json5("scouting/multicast/enabled", "false")
    received: list[JointState] = []
    arrived = threading.Event()
    sent = JointState([0.5, -0.5], names=["left", "right"])

    def on_state(state: JointState) -> None:
        received.append(state)
        arrived.set()

    with (
        RosNode("ros_receiver", config=listener) as receiver,
        RosNode("ros_sender", config=ros_config(endpoint)) as sender,
    ):
        receiver.receive_ros("/joint_states", JointState, on_state)
        for _ in range(50):
            sender.send_ros("/joint_states", sent)
            if arrived.wait(0.1):
                break

    assert received[0] == sent
    assert sender.sequence_numbers[topic_key("joint_states", JointState)] >= 1


def test_decode_ignores_fast_cdr_trailing_padding():
    state = JointState([0.1, 0.2])

    assert decode(encode(state) + bytes(8), JointState) == state
