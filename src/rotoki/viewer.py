"""Visualization utilities for URDF robots."""

import threading
import time
import urllib.parse
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import viser
import viser.transforms as tf
import yourdfpy
from viser.extras import ViserUrdf
from viser.theme import TitlebarConfig

from .message import Image, Orientation
from .node import Node
from .topology import get_edges, graph_svg


def open_viewer(
    host: str = "0.0.0.0", port: int = 8080, dark_mode: bool = False
) -> viser.ViserServer:
    """Start a viser web viewer server to add robots, scene objects, and GUI controls to, in a light theme or a dark one."""
    server = viser.ViserServer(host=host, port=port)
    set_banner(server, "Viewer", dark_mode)
    return server


def _banner_svg(text: str, color: str) -> str:
    """Return a data URL of an SVG image of text, for showing in the titlebar."""
    width = 14 * len(text) + 8
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="32" viewBox="0 0 {width} 32">'
        f'<text x="0" y="23" font-family="sans-serif" font-size="22" font-weight="600" fill="{color}">{text}</text>'
        "</svg>"
    )
    return "data:image/svg+xml," + urllib.parse.quote(svg)


def set_banner(server: viser.ViserServer, text: str, dark_mode: bool = False) -> None:
    """Show text in a titlebar across the top of the viewer, in a light theme or a dark one."""
    titlebar: TitlebarConfig = {
        "buttons": None,
        "image": {
            "image_url_light": _banner_svg(text, "#212529"),
            "image_url_dark": _banner_svg(text, "#f8f9fa"),
            "image_alt": text,
            "href": None,
        },
    }
    server.gui.configure_theme(titlebar_content=titlebar, dark_mode=dark_mode)


def add_camera(
    server: viser.ViserServer,
    name: str,
    image: Image | npt.NDArray[np.uint8] | None = None,
) -> viser.GuiImageHandle:
    """Add a labeled camera image panel, blank 640x480 by default."""
    if image is None:
        image = np.zeros((480, 640, 3), dtype=np.uint8)
    elif isinstance(image, Image):
        image = image.to_array()
    return server.gui.add_image(image, label=name)


# Rotates a camera link (x forward, z up) to the optical frame viser renders from (z forward, y down)
LINK_TO_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def render_camera(
    client: viser.ClientHandle,
    urdf: yourdfpy.URDF,
    link: str,
    width: int = 320,
    height: int = 240,
    fov: float = np.pi / 3,
    timeout: float | None = None,
    robot_position: npt.ArrayLike = (0.0, 0.0, 0.0),
    robot_orientation: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> npt.NDArray[np.uint8]:
    """Render the scene in a client's browser from a camera link that looks along x with z up."""
    pose = urdf.get_transform(link)
    robot_wxyz = Orientation.from_rpy(*robot_orientation).to_array()
    robot_rotation = tf.SO3(robot_wxyz).as_matrix()
    camera_rotation = robot_rotation @ pose[:3, :3] @ LINK_TO_OPTICAL
    camera_wxyz = tf.SO3.from_matrix(camera_rotation).wxyz
    robot_offset = np.asarray(robot_position, dtype=np.float64)
    camera_position = robot_rotation @ pose[:3, 3] + robot_offset
    return client.get_render(
        height,
        width,
        wxyz=camera_wxyz,
        position=camera_position,
        fov=fov,
        timeout=timeout,
    )


def add_joint_control(
    server: viser.ViserServer,
    robot: ViserUrdf,
    joint_positions: npt.ArrayLike,
    label: str = "Joints",
    on_update: Callable[[npt.NDArray[np.float64]], None] | None = None,
) -> list[viser.GuiSliderHandle[float]]:
    """Add a folder with a slider per actuated joint that moves the robot, starting from joint positions."""
    limits = robot.get_actuated_joint_limits()
    positions = np.asarray(joint_positions, dtype=np.float64)
    sliders = []
    with server.gui.add_folder(label):
        for name, initial in zip(robot.get_actuated_joint_names(), positions):
            lower, upper = limits[name]
            lower = -np.pi if lower is None else lower
            upper = np.pi if upper is None else upper
            sliders.append(
                server.gui.add_slider(
                    name, lower, upper, (upper - lower) / 200, float(initial)
                )
            )

    def move(_: viser.GuiEvent) -> None:
        cfg = np.array([slider.value for slider in sliders])
        robot.update_cfg(cfg)
        if on_update is not None:
            on_update(cfg)

    for slider in sliders:
        slider.on_update(move)
    return sliders


def add_robot(
    server: viser.ViserServer,
    urdf: str | Path | yourdfpy.URDF,
    joint_positions: npt.ArrayLike | None = None,
    name: str | None = None,
    position: npt.ArrayLike = (0.0, 0.0, 0.0),
    orientation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    joint_control: bool = True,
    cameras: Sequence[str] = (),
) -> ViserUrdf:
    """Add a URDF robot at a position and roll, pitch, yaw orientation in radians, with joint sliders and optional live camera link image panels."""
    if not isinstance(urdf, yourdfpy.URDF):
        urdf = yourdfpy.URDF.load(urdf)
    name = name if name is not None else urdf.robot.name
    position = np.asarray(position, dtype=np.float64)
    wxyz = Orientation.from_rpy(*orientation).to_array()
    server.scene.add_frame(f"/{name}", position=position, wxyz=wxyz, show_axes=False)
    robot = ViserUrdf(server, urdf, root_node_name=f"/{name}")
    if joint_positions is None:
        joint_positions = np.zeros(len(robot.get_actuated_joint_names()))
    robot.update_cfg(np.asarray(joint_positions, dtype=np.float64))

    if joint_control:
        add_joint_control(server, robot, joint_positions, label=name)
    panels = {link: add_camera(server, f"{name}/{link}") for link in cameras}
    if panels:
        threading.Thread(
            target=_render_cameras,
            args=(server, urdf, position, orientation, panels),
            daemon=True,
        ).start()
    return robot


def _render_cameras(
    server: viser.ViserServer,
    urdf: yourdfpy.URDF,
    position: npt.NDArray[np.float64],
    orientation: tuple[float, float, float],
    panels: dict[str, viser.GuiImageHandle],
) -> None:
    """Re-render camera panels continuously so they reflect any change to the scene."""
    while True:
        clients = list(server.get_clients().values())
        for link, panel in panels.items() if clients else ():
            try:
                panel.image = render_camera(
                    clients[0],
                    urdf,
                    link,
                    timeout=1.0,
                    robot_position=position,
                    robot_orientation=orientation,
                )
            except (RuntimeError, TimeoutError):
                pass  # The client disconnected or its tab is hidden
        time.sleep(0.1)


def add_node_graph(
    server: viser.ViserServer, node: Node, period: float = 2.0, label: str = "Network"
) -> viser.GuiHtmlHandle:
    """Add a folder with a graph of the nodes and channels a node can see, redrawn every period seconds as they change."""
    with server.gui.add_folder(label):
        panel = server.gui.add_html(graph_svg([]))
    threading.Thread(
        target=_update_node_graph, args=(node, panel, period), daemon=True
    ).start()
    return panel


def _update_node_graph(node: Node, panel: viser.GuiHtmlHandle, period: float) -> None:
    edges = None
    while not node.stopping.wait(period):
        if node.active and (latest := get_edges(node.session)) != edges:
            edges = latest
            panel.content = graph_svg(edges)


def add_path(
    server: viser.ViserServer,
    name: str,
    points: npt.ArrayLike,
    color: tuple[int, int, int] = (255, 140, 0),
    thickness: float = 0.01,
    visible: bool = True,
) -> viser.LineSegmentsHandle:
    """Draw a line through 3D world points, like from get_frame_path or get_route_path, replacing any path of the same name."""
    points = np.asarray(points, dtype=np.float64)
    segments = np.stack([points[:-1], points[1:]], axis=1)
    return server.scene.add_line_segments(
        f"/{name}", segments, color, thickness=thickness, visible=visible
    )


class Paths:
    """Paths drawn in a viewer by name, shown or hidden together by a Show paths checkbox. Make one with add_paths."""

    def __init__(self, server: viser.ViserServer, visible: bool = True):
        self.server = server
        self.handles: dict[str, viser.LineSegmentsHandle] = {}
        with server.gui.add_folder("Planning"):
            self.checkbox = server.gui.add_checkbox("Show paths", visible)
        self.checkbox.on_update(lambda _: self._show(self.checkbox.value))

    def draw(
        self,
        name: str,
        points: npt.ArrayLike,
        color: tuple[int, int, int] = (255, 140, 0),
        thickness: float = 0.01,
    ) -> viser.LineSegmentsHandle:
        """Draw a path through 3D world points, replacing any path of the same name."""
        handle = add_path(
            self.server, name, points, color, thickness, self.checkbox.value
        )
        self.handles[name] = handle
        return handle

    def remove(self, name: str) -> None:
        """Remove a path, if there is one by that name."""
        if (handle := self.handles.pop(name, None)) is not None:
            handle.remove()

    def clear(self) -> None:
        """Remove every path."""
        for name in list(self.handles):
            self.remove(name)

    def _show(self, visible: bool) -> None:
        for handle in self.handles.values():
            handle.visible = visible


def add_paths(server: viser.ViserServer, visible: bool = True) -> Paths:
    """Add a Show paths checkbox to the viewer, returning Paths to draw planned paths with that it shows or hides."""
    return Paths(server, visible)


def run_viewer(server: viser.ViserServer) -> None:
    """Keep the viewer running until interrupted with Ctrl+C, then stop its server."""
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
