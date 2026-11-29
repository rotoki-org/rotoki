"""Simulate a Stretch 3 driving around a box to a goal. Hit Ctrl+C to stop."""

from rotoki import *

sim = open_sim()
add_sim_robot(sim, "hello_robot_stretch_3", "stretch")
add_sim_box(sim, "box", (0.7, 0.0, 0.3), (0.1, 0.2, 0.3))
model, data = build_sim(sim)
base = get_wheeled_base(model, data, "stretch")
goal = Pose(Position(1.4, 0.0, 0.0), Orientation.from_rpy(0, 0, 0))
route = plan_route(model, data, base, goal)
server = open_viewer()
paths = add_paths(server)
paths.draw("route", get_route_path(route), (0, 150, 255))
run_sim(model, data, lambda data: drive_route(base, data, route), server)
