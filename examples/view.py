"""View two Unitree Go2s facing each other with joint sliders and front cameras until interrupted with Ctrl+C."""

from math import pi

from rotoki import add_robot, load_urdf, open_viewer, run_viewer

server = open_viewer()
standing = [0.0, 0.8, -1.5] * 4  # hip, thigh, calf for each leg
cameras = ["front_camera"]
orientation = (0.0, 0.0, pi)
go2_a = load_urdf("go2_description")
go2_b = load_urdf("go2_description")
add_robot(server, go2_a, standing, "go2_a", cameras=cameras)
add_robot(server, go2_b, standing, "go2_b", (1.5, 0, 0), orientation, cameras=cameras)
run_viewer(server)
