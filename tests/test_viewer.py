from unittest.mock import ANY, MagicMock, patch

import numpy as np
import pytest
import viser.transforms as tf
import yourdfpy

from rotoki.message import Image
from rotoki.viewer import (
    _render_cameras,
    add_camera,
    add_joint_control,
    add_path,
    add_paths,
    add_robot,
    open_viewer,
    render_camera,
    run_viewer,
    set_banner,
)

URDF = """
<robot name="arm">
  <link name="base"/>
  <link name="link"/>
  <link name="camera"/>
  <joint name="j0" type="revolute">
    <parent link="base"/>
    <child link="link"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
  <joint name="mount" type="fixed">
    <parent link="link"/>
    <child link="camera"/>
    <origin xyz="0 0 1"/>
  </joint>
</robot>
"""


@pytest.fixture
def urdf_path(tmp_path):
    path = tmp_path / "arm.urdf"
    path.write_text(URDF)
    return path


@pytest.mark.parametrize(
    ("joint_positions", "expected"), [(None, [0.0]), ([0.5], [0.5])]
)
def test_add_robot(urdf_path, joint_positions, expected):
    server = MagicMock()

    with patch("rotoki.viewer.ViserUrdf") as mock_urdf:
        mock_urdf.return_value.get_actuated_joint_names.return_value = ("j0",)
        robot = add_robot(
            server,
            str(urdf_path),
            joint_positions,
            position=(1, 2, 3),
            joint_control=False,
        )

    assert robot is mock_urdf.return_value
    # Named after the URDF's robot by default and placed under a frame at the position
    server.scene.add_frame.assert_called_once_with(
        "/arm", position=ANY, wxyz=ANY, show_axes=False
    )
    np.testing.assert_array_equal(
        server.scene.add_frame.call_args.kwargs["position"], [1, 2, 3]
    )
    assert isinstance(mock_urdf.call_args.args[1], yourdfpy.URDF)
    assert mock_urdf.call_args.kwargs == {"root_node_name": "/arm"}
    (cfg,) = mock_urdf.return_value.update_cfg.call_args.args
    np.testing.assert_array_equal(cfg, expected)
    server.gui.add_slider.assert_not_called()
    server.gui.add_image.assert_not_called()


def test_add_robot_with_default_controls_and_cameras(urdf_path):
    server = MagicMock()

    with patch("rotoki.viewer.threading.Thread") as mock_thread:
        add_robot(server, urdf_path, [0.0], "left", cameras=["camera"])

    server.gui.add_folder.assert_called_once_with("left")
    server.gui.add_slider.assert_called_once()
    assert server.gui.add_image.call_args.kwargs == {"label": "left/camera"}
    _, _, _, _, panels = mock_thread.call_args.kwargs["args"]
    assert panels == {"camera": server.gui.add_image.return_value}
    mock_thread.return_value.start.assert_called_once_with()


def test_render_cameras(urdf_path):
    server = MagicMock()
    client = MagicMock()
    client.get_render.side_effect = [np.ones((2, 3, 3), dtype=np.uint8), TimeoutError]
    server.get_clients.return_value = {0: client}
    panel = MagicMock()
    urdf = yourdfpy.URDF.load(str(urdf_path))

    with (
        patch("rotoki.viewer.time.sleep", side_effect=[None, StopIteration]),
        pytest.raises(StopIteration),
    ):
        _render_cameras(
            server,
            urdf,
            np.array([5.0, 0, 0]),
            (0.0, 0.0, 0.0),
            {"camera": panel},
        )

    # The first frame is shown and the failed second one is skipped
    assert client.get_render.call_count == 2
    np.testing.assert_array_equal(panel.image, np.ones((2, 3, 3)))
    np.testing.assert_allclose(
        client.get_render.call_args.kwargs["position"], [5, 0, 1]
    )


def test_run_viewer():
    server = MagicMock()

    with patch("rotoki.viewer.time.sleep", side_effect=KeyboardInterrupt):
        run_viewer(server)

    server.stop.assert_called_once_with()


def test_render_camera(urdf_path):
    urdf = yourdfpy.URDF.load(str(urdf_path))
    urdf.update_cfg(np.array([np.pi / 2]))
    client = MagicMock()

    image = render_camera(client, urdf, "camera", width=4, height=3, fov=1.0)

    assert image is client.get_render.return_value
    assert client.get_render.call_args.args == (3, 4)
    kwargs = client.get_render.call_args.kwargs
    np.testing.assert_allclose(kwargs["position"], [1, 0, 0], atol=1e-9)
    # The link is pitched to look down, so the camera's forward z is the link's x
    # and its down y is the link's -z
    rotation = tf.SO3(np.asarray(kwargs["wxyz"])).as_matrix()
    np.testing.assert_allclose(rotation[:, 2], [0, 0, -1], atol=1e-9)
    np.testing.assert_allclose(rotation[:, 1], [-1, 0, 0], atol=1e-9)
    assert kwargs["fov"] == 1.0


def test_render_camera_on_rotated_robot(urdf_path):
    urdf = yourdfpy.URDF.load(str(urdf_path))
    client = MagicMock()
    # Turned to face -x, so the camera link 1 m up still looks along the world's -x
    render_camera(
        client,
        urdf,
        "camera",
        robot_position=(2, 0, 0),
        robot_orientation=(0, 0, np.pi),
    )

    kwargs = client.get_render.call_args.kwargs
    np.testing.assert_allclose(kwargs["position"], [2, 0, 1], atol=1e-9)
    rotation = tf.SO3(np.asarray(kwargs["wxyz"])).as_matrix()
    np.testing.assert_allclose(rotation[:, 2], [-1, 0, 0], atol=1e-9)


def test_add_joint_control():
    server = MagicMock()
    slider_mocks = []

    def add_slider(label, lower, upper, step, value):
        slider_mocks.append(MagicMock(label=label, min=lower, max=upper, value=value))
        return slider_mocks[-1]

    server.gui.add_slider.side_effect = add_slider
    robot = MagicMock()
    robot.get_actuated_joint_names.return_value = ("j0", "j1")
    robot.get_actuated_joint_limits.return_value = {
        "j0": (-1.0, 1.0),
        "j1": (None, None),
    }
    on_update = MagicMock()

    sliders = add_joint_control(server, robot, [0.5, -0.5], on_update=on_update)

    assert sliders == slider_mocks
    assert [(s.label, s.min, s.max, s.value) for s in slider_mocks] == [
        ("j0", -1.0, 1.0, 0.5),
        ("j1", -np.pi, np.pi, -0.5),
    ]
    slider_mocks[1].value = 2.0
    (move,) = slider_mocks[1].on_update.call_args.args
    move(None)
    (cfg,) = robot.update_cfg.call_args.args
    np.testing.assert_array_equal(cfg, [0.5, 2.0])
    np.testing.assert_array_equal(on_update.call_args.args[0], [0.5, 2.0])


@pytest.mark.parametrize(
    "image",
    [
        None,
        np.full((2, 3, 3), 7, dtype=np.uint8),
        Image.from_array(np.full((2, 3, 3), 7, dtype=np.uint8)),
    ],
)
def test_add_camera(image):
    server = MagicMock()

    handle = add_camera(server, "camera", image)

    (shown,) = server.gui.add_image.call_args.args
    assert server.gui.add_image.call_args.kwargs == {"label": "camera"}
    expected_shape = (480, 640, 3) if image is None else (2, 3, 3)
    assert shown.shape == expected_shape
    assert np.all(shown == (0 if image is None else 7))
    assert handle is server.gui.add_image.return_value


def test_open_viewer():
    with patch("rotoki.viewer.viser.ViserServer") as mock_server:
        server = open_viewer(port=1234)

    mock_server.assert_called_once_with(host="0.0.0.0", port=1234)
    assert server is mock_server.return_value
    theme = server.gui.configure_theme.call_args.kwargs
    assert theme["titlebar_content"]["image"]["image_alt"] == "Viewer"
    assert theme["dark_mode"] is False


def test_open_viewer_dark_mode():
    with patch("rotoki.viewer.viser.ViserServer") as mock_server:
        open_viewer(dark_mode=True)

    theme = mock_server.return_value.gui.configure_theme.call_args.kwargs
    assert theme["dark_mode"] is True


def test_add_path():
    server = MagicMock()

    add_path(server, "route", [[0, 0, 0], [1, 0, 0], [1, 1, 0]], (0, 0, 255))

    name, segments, color = server.scene.add_line_segments.call_args.args
    assert name == "/route" and color == (0, 0, 255)
    np.testing.assert_array_equal(
        segments, [[[0, 0, 0], [1, 0, 0]], [[1, 0, 0], [1, 1, 0]]]
    )


def test_set_banner_dark_mode():
    server = MagicMock()

    set_banner(server, "Replay", dark_mode=True)

    theme = server.gui.configure_theme.call_args.kwargs
    assert theme["dark_mode"] is True
    assert theme["titlebar_content"]["image"]["image_alt"] == "Replay"


def test_paths_follow_the_checkbox():
    server = MagicMock()
    handles: list[MagicMock] = []  # Each line drawn, as the mocks they are

    def add_line_segments(*args, **kwargs):
        handles.append(MagicMock(visible=kwargs["visible"]))
        return handles[-1]

    server.scene.add_line_segments.side_effect = add_line_segments
    paths = add_paths(server)
    checkbox = server.gui.add_checkbox.return_value
    checkbox.value = True
    on_update = checkbox.on_update.call_args.args[0]

    paths.draw("route", [[0, 0, 0], [1, 0, 0]], (0, 0, 255))
    checkbox.value = False
    on_update(None)
    paths.draw("arm", [[0, 0, 1], [0, 1, 1]])
    route, arm = handles

    assert server.gui.add_checkbox.call_args.args == ("Show paths", True)
    assert route.visible is False and arm.visible is False  # New paths start hidden too
    paths.remove("route")
    paths.remove("route")  # Removing a missing path is fine
    route.remove.assert_called_once_with()
    paths.clear()
    arm.remove.assert_called_once_with()
    assert paths.handles == {}
