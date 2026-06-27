"""Creates a viewer and displays a URDF model with sliders for joint control."""

import numpy as np

from rotoki import Joint, Node, Viewer


def move_joint(message, viewer):
    joint = Joint.decode(message)
    joint_position = joint.position
    viewer.viser_urdf.update_cfg(
        np.array([joint_position])
    ) if viewer.viser_urdf else None


viewer = Viewer()
viewer.server.gui.configure_theme(dark_mode=True)
viewer.display_urdf(urdf_path="examples/urdf.xml", root_link="/box_0")
node = Node()
node.receive(
    "joint_channel",
    lambda joint: move_joint(joint, viewer),
)
viewer.wait()
