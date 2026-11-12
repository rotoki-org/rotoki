"""Runs against a real ROS 2 Lyrical install with rmw_zenoh, if there is one."""

import os
import pathlib
import socket
import subprocess
import time

import pytest

from rotoki.message import JointState, Twist, Velocity
from rotoki.ros import RosNode, ros_config

SETUP = pathlib.Path("/opt/ros/lyrical/setup.bash")
RMW_ZENOH = pathlib.Path("/opt/ros/lyrical/lib/rmw_zenoh_cpp/rmw_zenohd")

pytestmark = pytest.mark.skipif(
    not (SETUP.exists() and RMW_ZENOH.exists()),
    reason="needs ROS 2 Lyrical with rmw_zenoh_cpp installed",
)


def ros2(
    command: str, endpoints: str, timeout: float = 15
) -> subprocess.CompletedProcess:
    env = os.environ | {
        "RMW_IMPLEMENTATION": "rmw_zenoh_cpp",
        "ZENOH_CONFIG_OVERRIDE": endpoints,
    }
    return subprocess.run(
        ["bash", "-c", f"source {SETUP} && {command}"],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


@pytest.fixture
def router():
    """On a free port, so it can run alongside a router on the default one."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        endpoint = f"tcp/127.0.0.1:{probe.getsockname()[1]}"
    env = os.environ | {"ZENOH_CONFIG_OVERRIDE": f'listen/endpoints=["{endpoint}"]'}
    process = subprocess.Popen(
        ["bash", "-c", f"source {SETUP} && exec {RMW_ZENOH}"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    host, port = endpoint.removeprefix("tcp/").split(":")
    for _ in range(50):
        with socket.socket() as connection:
            if connection.connect_ex((host, int(port))) == 0:
                break
        time.sleep(0.1)
    yield endpoint
    process.terminate()
    process.wait(5)


def test_ros_tools_discover_rotoki(router):
    connect = f'connect/endpoints=["{router}"]'
    with RosNode("rotoki_integration", config=ros_config(router)) as node:
        node.receive_ros("/rotoki_integration/joints", JointState, lambda state: None)
        node.schedule(
            0.1,
            node.send_ros,
            "/rotoki_integration/cmd_vel",
            Twist(Velocity(0.25, 0, 0), Velocity(0, 0, -0.5)),
        )

        nodes = ros2("ros2 node list --no-daemon", connect).stdout
        topics = ros2("ros2 topic list -t --no-daemon", connect).stdout
        # without a type, so it must be discovered, or the daemon, which may use another router
        echo = ros2(
            "ros2 topic echo --once --no-daemon /rotoki_integration/cmd_vel", connect
        )

    assert "/rotoki_integration" in nodes.split()
    assert "/rotoki_integration/cmd_vel [geometry_msgs/msg/Twist]" in topics
    assert "/rotoki_integration/joints [sensor_msgs/msg/JointState]" in topics
    assert "x: 0.25" in echo.stdout
    assert "z: -0.5" in echo.stdout
