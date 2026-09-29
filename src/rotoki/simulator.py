"""Simulation utilities for MuJoCo robots."""

from collections.abc import Callable

import mujoco
import mujoco_menagerie as mm
import numpy as np
import numpy.typing as npt
import viser
from mjviser import Viewer


def get_robot_names() -> list[str]:
    return mm.names()


def load_robot(
    robot_name: str | None = None, xml_path: str | None = None
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load a robot from either the MuJoCo Menagerie or a custom XML file."""
    if (robot_name is None) == (xml_path is None):
        raise ValueError("Provide exactly one of robot_name or xml_path")
    if robot_name is not None:
        model = mm.load(robot_name)
    elif xml_path is not None:
        model = mujoco.MjModel.from_xml_path(xml_path)
    return model, mujoco.MjData(model)


def view_simulation(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    controller: Callable[[mujoco.MjModel, mujoco.MjData], None] | None = None,
    server: viser.ViserServer | None = None,
) -> viser.ViserServer:
    """Simulate and control a robot in a viser web viewer until Ctrl+C."""
    server = server if server is not None else viser.ViserServer()

    def step(model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if controller is not None:
            controller(model, data)
        mujoco.mj_step(model, data)

    Viewer(model, data, step_fn=step, server=server).run()
    return server


def get_actuator_ids(model: mujoco.MjModel, names: list[str]) -> npt.NDArray[np.intp]:
    """Resolve actuator names to ids once so they can be reused by apply_controls."""
    return np.array([model.actuator(name).id for name in names], dtype=np.intp)


def apply_controls(
    data: mujoco.MjData,
    ctrl: npt.ArrayLike,
    actuator_ids: npt.NDArray[np.intp] | None = None,
) -> None:
    """Write control inputs to the simulated robot's actuators."""
    if actuator_ids is None:
        data.ctrl[:] = ctrl
    else:
        data.ctrl[actuator_ids] = ctrl
