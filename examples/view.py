"""View two Unitree Go2s facing each other with joint sliders and front cameras until interrupted with Ctrl+C."""

from rotoki import add_robot, load_urdf, open_viewer, run_viewer

server = open_viewer()
standing = [0.0, 0.8, -1.5] * 4  # hip, thigh, calf for each leg
cameras = ["front_camera"]
turned = (0.0, 0.0, 0.0, 1.0)  # Half turn about z

go2_a = load_urdf("go2_description")
go2_b = load_urdf("go2_description")
add_robot(server, go2_a, standing, "go2_a", cameras=cameras)
add_robot(server, go2_b, standing, "go2_b", (1.5, 0, 0), turned, cameras=cameras)
run_viewer(server)
