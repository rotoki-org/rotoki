"""Simulation utilities for MuJoCo robots."""

import mujoco
import mujoco_menagerie as mm
import viser
from mjviser import Viewer


def get_robot_names() -> list[str]:
    return mm.names()


def simulate_robot(
    robot_name: str | None = None,
    custom_path: str | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData, viser.ViserServer]:
    """Simulate a robot from either the MuJoCo Menagerie or a custom XML file."""
    if custom_path is not None:
        model = mujoco.MjModel.from_xml_path(custom_path)
    elif robot_name is not None:
        model = mm.load(robot_name)
    else:
        raise ValueError("Either robot_name or custom_path must be provided")
    data = mujoco.MjData(model)
    server = viser.ViserServer()
    Viewer(model, data, server=server).run()
    return model, data, server
