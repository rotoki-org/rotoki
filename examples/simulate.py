import mujoco
import viser
from mjviser import Viewer
from robot_descriptions.loaders.mujoco import load_robot_description

model = load_robot_description("go2_mj_description")
data = mujoco.MjData(model)
server = viser.ViserServer()
Viewer(model, data, server=server).run()
