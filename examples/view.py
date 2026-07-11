"""Creates a viewer and displays a URDF model and receives joint position commands."""

from rotoki import Viewer

viewer = Viewer("joint_command")
viewer.display_urdf("examples/urdf.xml", "/box_0")
viewer.wait()
