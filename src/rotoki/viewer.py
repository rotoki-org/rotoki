import threading

import numpy as np
import viser
import yourdfpy
from viser.extras import ViserUrdf
from rotoki import Joint


class Viewer:
    def __init__(self):
        self.server = viser.ViserServer()
        self.viser_urdf = None

    def display_urdf(self, urdf_path: str, root_link: str, show_sliders: bool = True):
        urdf = yourdfpy.URDF.load(urdf_path)
        self.viser_urdf = ViserUrdf(self.server, urdf, root_node_name=root_link)
        joint_limits = self.viser_urdf.get_actuated_joint_limits()
        self.viser_urdf.update_cfg(np.zeros(len(joint_limits)))

        if show_sliders:
            with self.server.gui.add_folder("Joint position control"):
                slider_handles = []
                for joint_name, (lower, upper) in joint_limits.items():
                    lower = lower if lower is not None else -np.pi
                    upper = upper if upper is not None else np.pi
                    slider = self.server.gui.add_slider(
                        label=joint_name,
                        min=lower,
                        max=upper,
                        step=1e-3,
                        initial_value=0.0,
                    )
                    slider.on_update(
                        lambda _: (
                            self.viser_urdf.update_cfg(
                                np.array([slider.value for slider in slider_handles])
                            )
                            if self.viser_urdf is not None
                            else None
                        )
                    )
                    slider_handles.append(slider)

    def move_joint(self, message: list[Joint]):
        joints = [Joint.decode(joint_msg) for joint_msg in message]
        joint_positions = [joint.position for joint in joints]
        self.viser_urdf.update_cfg(
            np.array(joint_positions)
        ) if self.viser_urdf else None

    def wait(self):
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            self.server.stop()