"""Creates a viewer and displays a URDF model with sliders for joint control."""

from rotoki import Node, Viewer

viewer = Viewer()
viewer.display_urdf(urdf_path="examples/urdf.xml", root_link="/box_0")
viewer.wait()
node = Node()
node.receive("joint_channel", lambda joint: viewer.move_joint([joint]))