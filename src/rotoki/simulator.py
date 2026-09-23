"""Simulation utilities for MuJoCo robots."""

import mujoco
import mujoco_menagerie as mm
import viser
from mjviser import Viewer


def get_robot_names() -> list[str]:
    return mm.names()


def simulate_robot(
    robot_name: str | None = None,
    xml_path: str | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData, viser.ViserServer]:
    """Simulate a robot from either the MuJoCo Menagerie or a custom XML file."""
    if (robot_name is None) == (xml_path is None):
        raise ValueError("Provide exactly one of robot_name or xml_path")
    if robot_name is not None:
        model = mm.load(robot_name)
    elif xml_path is not None:
        model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    server = viser.ViserServer()
    Viewer(model, data, server=server).run()
    return model, data, server
