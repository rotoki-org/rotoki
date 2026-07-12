"""Creates a viewer and displays a URDF model and receives joint position commands."""

from rotoki import Viewer

viewer = Viewer()
viewer.display_urdf("examples/urdf.xml", "/box_0", "joint_command")
viewer.wait()
