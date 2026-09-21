import mujoco
import mujoco_menagerie as mm
import viser
from mjviser import Viewer


def get_robot_names() -> list[str]:
    return mm.names()


def simulate_menagerie_robot(
    name: str,
) -> tuple[mujoco.MjModel, mujoco.MjData, viser.ViserServer]:
    """Simulate a robot from the MuJoCo Menagerie."""
    model = mm.load(name)
    data = mujoco.MjData(model)
    server = viser.ViserServer()
    Viewer(model, data, server=server).run()
    return model, data, server


def simulate_custom_robot(
    model_path: str,
) -> tuple[mujoco.MjModel, mujoco.MjData, viser.ViserServer]:
    """Simulate a custom robot from a MuJoCo XML file."""
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    server = viser.ViserServer()
    Viewer(model, data, server=server).run()
    return model, data, server
