import threading

import numpy as np
import viser
import yourdfpy
from viser.extras import ViserUrdf

from rotoki import Node
from rotoki.message import JointList


class Viewer:
    def __init__(self):
        self.server = viser.ViserServer()
        self.viser_urdf = None
        self.channel = None

    def display_urdf(
        self,
        urdf_path: str,
        root_link: str,
        channel: str | None = None,
        show_sliders: bool = False,
    ):
        if channel is not None and show_sliders:
            raise ValueError(
                "Cannot receive joint commands from channel and show_sliders at the same time."
            )
        urdf = yourdfpy.URDF.load(urdf_path)
        self.viser_urdf = ViserUrdf(self.server, urdf, root_node_name=root_link)
        joint_limits = self.viser_urdf.get_actuated_joint_limits()
        self.viser_urdf.update_cfg(np.zeros(len(joint_limits)))

        if show_sliders:
            with self.server.gui.add_folder("Joint Controller"):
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
        else:
            self.channel = channel

    def move_joints(self, positions: list[float]):
        self.viser_urdf.update_cfg(np.array(positions))

    def wait(self):
        try:
            if self.channel is not None:
                node = Node()
                node.receive(
                    self.channel,
                    lambda joint_list: self.move_joints(
                        [
                            joint.position
                            for joint in JointList.decode(joint_list).joints
                        ]
                    ),
                )
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            self.server.stop()
