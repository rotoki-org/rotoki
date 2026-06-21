import time
from pathlib import Path

import numpy as np
import viser
import yourdfpy
from viser.extras import ViserUrdf


def create_robot_control_sliders(
    server: viser.ViserServer, viser_urdf: ViserUrdf
) -> tuple[list[viser.GuiInputHandle[float]], list[float]]:
    slider_handles: list[viser.GuiInputHandle[float]] = []
    initial_config: list[float] = []
    for joint_name, (
        lower,
        upper,
    ) in viser_urdf.get_actuated_joint_limits().items():
        lower = lower if lower is not None else -np.pi
        upper = upper if upper is not None else np.pi
        initial_pos = 0.0 if lower < -0.1 and upper > 0.1 else (lower + upper) / 2.0
        slider = server.gui.add_slider(
            label=joint_name,
            min=lower,
            max=upper,
            step=1e-3,
            initial_value=initial_pos,
        )
        slider.on_update(
            lambda _: viser_urdf.update_cfg(
                np.array([slider.value for slider in slider_handles])
            )
        )
        slider_handles.append(slider)
        initial_config.append(initial_pos)
    return slider_handles, initial_config


def main():
    urdf_path = Path("examples/urdf.xml")
    urdf = yourdfpy.URDF.load(urdf_path)
    server = viser.ViserServer()
    viser_urdf = ViserUrdf(server, urdf, root_node_name="/box_0")
    with server.gui.add_folder("Joint position control"):
        _, initial_config = create_robot_control_sliders(server, viser_urdf)
        viser_urdf.update_cfg(np.array(initial_config))
    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
