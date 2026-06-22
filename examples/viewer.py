"""Creates a viewer and displays a URDF model with sliders for joint control."""

from rotoki import Viewer

viewer = Viewer()
viewer.server.gui.configure_theme(dark_mode=True)
viewer.display_urdf(urdf_path="examples/urdf.xml", root_link="/box_0")
viewer.wait()
