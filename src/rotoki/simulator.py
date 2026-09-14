import mujoco
import viser
from mjviser import Viewer
from robot_descriptions.loaders.mujoco import load_robot_description


def simulate_robot(robot_name: str):
    model = load_robot_description(robot_name)
    data = mujoco.MjData(model)
    server = viser.ViserServer()
    Viewer(model, data, server=server).run()
    return model, data, server
