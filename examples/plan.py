"""Simulate two Franka Pandas following trajectories. Hit Load to home and Ctrl+C to stop."""

from rotoki import *

sim = open_sim()
add_sim_robot(sim, "franka_emika_panda", "panda0")
add_sim_robot(sim, "franka_emika_panda", "panda1", (1.5, 0, 0), (0, 0, 3.14))
model, data = build_sim(sim)
goal_0 = Pose.from_xyz(0.5, 0.3, 0.5)
goal_1 = Pose.from_xyz(1.0, -0.3, 0.5)
traj_0 = plan_trajectory(model, data, "panda0/hand", goal_0, 0.5, robot="panda0")
traj_1 = plan_trajectory(model, data, "panda1/hand", goal_1, 0.5, robot="panda1")
server = open_viewer()
paths = add_paths(server)
paths.draw("panda0", get_frame_path(model, data, "panda0/hand", traj_0))
paths.draw("panda1", get_frame_path(model, data, "panda1/hand", traj_1))
run_sim(model, data, [traj_0, traj_1], server)
