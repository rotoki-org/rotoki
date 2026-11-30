import socket
import struct
import time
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
    DEFAULT_QOS,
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

TWIST = Twist(Velocity(1, 0, 0), Velocity(0, 0, 0.5))
HEADER = to_ros(JointState([]), "base_link", 3_500_000_000).header


@pytest.mark.parametrize(
    "message",
    [
        Pose(Position(1, 2, 3), Orientation(0.5, 0.5, -0.5, 0.5)),
        TWIST,
        Wrench(Effort(0, 0, 9.8), Effort(0.1, 0, 0)),
        Path([Pose(Position(0, 0, 0), Orientation(1, 0, 0, 0))] * 2),
        JointState([0.1, 0.2], [1.0, 2.0], [3.0, 4.0], ["shoulder", "elbow"]),
        JointState([0.1, 0.2]),
        Trajectory(
            [
                JointState([0, 0], names=["a", "b"]),
                JointState([1, -2], names=["a", "b"]),
            ],
            [0, 1.5],
            ["a", "b"],
        ),
        Image.from_array(np.arange(24, dtype=np.uint8).reshape(2, 4, 3)),
        PointCloud.from_array(np.arange(12).reshape(4, 3)),
    ],
    ids=lambda message: type(message).__name__,
)
def test_cdr_round_trip(message):
    assert decode(encode(message), type(message)) == message


def test_encoding():
    assert encode(Position(1, 2, 3)) == b"\0\1\0\0" + struct.pack("<3d", 1, 2, 3)
    assert decode(encode(Pose.from_xyz(1, 2, 3)), Pose).orientation == Orientation(
        1, 0, 0, 0
    )
    assert decode(encode(JointState([0.1])) + bytes(8), JointState) == JointState([0.1])
    assert (HEADER.frame_id, HEADER.stamp.sec, HEADER.stamp.nanosec) == (
        "base_link",
        3,
        500_000_000,
    )
    assert attachment(1, 2, bytes(range(16))) == struct.pack("<qqB", 1, 2, 16) + bytes(
        range(16)
    )
    assert topic_key("/robot/cmd_vel", Twist, 7) == (
        "7/robot/cmd_vel/geometry_msgs::msg::dds_::Twist_/"
        "RIHS01_9c45bf16fe0983d80e3cfe750d6835843d265a9a6c46bd2e609fcddde6fb8d2a"
    )


def test_image_from_ros_strips_padding_and_swaps_big_endian():
    pixels = np.arange(8, dtype=np.uint16).reshape(2, 4)
    padded = np.zeros((2, 12), np.uint8)
    padded[:, :8] = pixels.astype(">u2").view(np.uint8)
    ros_image = ros.sensor_msgs__msg__Image(
        HEADER, 2, 4, "mono16", 1, 12, padded.ravel()
    )

    np.testing.assert_array_equal(from_ros(ros_image, Image).to_array(), pixels)


def test_point_cloud_from_ros_reads_mixed_fields_and_padding():
    field = ros.sensor_msgs__msg__PointField
    points: Any = np.zeros(
        3,
        np.dtype(
            {
                "names": ["x", "i"],
                "formats": ["<f8", "<u2"],
                "offsets": [0, 12],
                "itemsize": 16,
            }
        ),
    )
    points["x"], points["i"] = [1.5, 2.5, 3.5], [10, 20, 30]
    fields: list[Any] = [
        field("x", 0, field.FLOAT64, 1),
        field("i", 12, field.UINT16, 1),
    ]
    ros_cloud = ros.sensor_msgs__msg__PointCloud2(
        HEADER, 1, 3, fields, False, 16, 48, points.view(np.uint8), True
    )

    cloud = from_ros(ros_cloud, PointCloud)

    assert cloud.fields == ["x", "i"]
    np.testing.assert_array_equal(cloud.to_array(), [[1.5, 10], [2.5, 20], [3.5, 30]])


@pytest.fixture
def endpoint() -> str:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return f"tcp/127.0.0.1:{probe.getsockname()[1]}"


def listening(endpoint: str) -> zenoh.Config:
    config = zenoh.Config()
    config.insert_json5("listen/endpoints", f'["{endpoint}"]')
    config.insert_json5("scouting/multicast/enabled", "false")
    return config


def test_send_and_receive(endpoint):
    received: list[Twist] = []
    with (
        RosNode("receiver", config=listening(endpoint)) as receiver,
        RosNode("sender", config=ros_config(endpoint)) as sender,
    ):
        receiver.receive_ros("/cmd_vel", Twist, received.append)
        for _ in range(50):
            sender.send_ros("/cmd_vel", TWIST)
            if received:
                break
            time.sleep(0.1)

    assert received[0] == TWIST


def wait_for_tokens(session: zenoh.Session, expected: list[str]) -> list[str]:
    """ROS tokens without their ids, polled since they take time to propagate."""
    for _ in range(20):
        keys = [
            str(r.ok.key_expr).split("/")
            for r in session.liveliness().get("@ros2_lv/**")
            if r.ok
        ]
        tokens = sorted("/".join(key[:2] + key[5:]) for key in keys)
        if tokens == expected:
            break
        time.sleep(0.05)
    return tokens


def test_discoverable_by_ros(endpoint):
    twist = topic_key("", Twist).split("/", 2)[2]
    joints = topic_key("", JointState).split("/", 2)[2]
    with (
        zenoh.open(listening(endpoint)) as observer,
        RosNode("bridge", config=ros_config(endpoint), domain_id=3) as node,
    ):
        node.send_ros("/robot/cmd_vel", TWIST)
        node.send_ros("/robot/cmd_vel", TWIST)  # declared once
        node.receive_ros("joint_states", JointState, print)
        declared = [
            f"@ros2_lv/3/MP/%/%/bridge/%robot%cmd_vel/{twist}/{DEFAULT_QOS}",
            f"@ros2_lv/3/MS/%/%/bridge/%joint_states/{joints}/{DEFAULT_QOS}",
            "@ros2_lv/3/NN/%/%/bridge",
        ]
        assert wait_for_tokens(observer, declared) == declared

        node.deactivate()
        assert wait_for_tokens(observer, []) == []

        node.activate()
        assert wait_for_tokens(observer, declared[2:]) == declared[2:]


def test_rejects_invalid_names(endpoint):
    for name in ["rotoki-bridge", "1st", ""]:
        with pytest.raises(ValueError):
            RosNode(name)
    with RosNode("bridge", config=listening(endpoint)) as node:
        for topic in ["/cmd vel", "//cmd_vel", "/cmd_vel/", "~/cmd_vel"]:
            with pytest.raises(ValueError):
                node.send_ros(topic, TWIST)
