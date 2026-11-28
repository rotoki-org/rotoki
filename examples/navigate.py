"""Simulate a Stretch 3 and a TidyBot driving around boxes to their goals. Ctrl+C to stop."""

from rotoki import (
    Pose,
    add_sim_box,
    add_sim_robot,
    build_sim,
    drive_route,
    get_wheeled_base,
    open_sim,
    plan_route,
    run_sim,
)

sim = open_sim()
add_sim_robot(sim, "hello_robot_stretch_3", "stretch", (0, -1, 0))
add_sim_robot(sim, "stanford_tidybot", "tidybot", (0, 1, 0))
add_sim_box(sim, "box_0", (1.0, -1.0, 0.3), (0.2, 0.3, 0.3))
add_sim_box(sim, "box_1", (1.0, 1.0, 0.3), (0.2, 0.3, 0.3))
model, data = build_sim(sim)
stretch = get_wheeled_base(model, data, "stretch")
tidybot = get_wheeled_base(model, data, "tidybot")
route_0 = plan_route(model, data, stretch, Pose.from_xyz(2.0, -1.0, 0.0))
route_1 = plan_route(model, data, tidybot, Pose.from_xyz(2.0, 1.0, 0.0))


def drive(data):
    drive_route(stretch, data, route_0)
    drive_route(tidybot, data, route_1)


run_sim(model, data, drive)
