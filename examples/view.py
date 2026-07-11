"""Creates a viewer and displays a URDF model and receives joint position commands."""

from rotoki import Viewer

viewer = Viewer()
viewer.display_urdf(urdf_path="examples/urdf.xml", root_link="/box_0", show_sliders=True)
viewer.wait()
