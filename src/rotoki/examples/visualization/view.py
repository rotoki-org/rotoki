"""View two Unitree Go2s with joint sliders, cameras, and a graph of the network until interrupted with Ctrl+C."""

from rotoki import Node, add_node_graph, add_robot, load_urdf, open_viewer, run_viewer

server = open_viewer(dark_mode=True)
standing = [0.0, 0.8, -1.5] * 4  # hip, thigh, calf for each leg
cameras = ["front_camera"]
orientation = (0.0, 0.0, 3.14)
go2_a = load_urdf("go2_description")
go2_b = load_urdf("go2_description")
add_robot(server, go2_a, standing, "go2_a", cameras=cameras)
add_robot(server, go2_b, standing, "go2_b", (1.5, 0, 0), orientation, cameras=cameras)
with Node("viewer") as node:
    add_node_graph(server, node)
    run_viewer(server)
