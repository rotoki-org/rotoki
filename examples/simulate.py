"""Simulate a Franka Panda following a trajectory. Hit Load to reset to Home position and Ctrl+C to stop the simulation."""

from rotoki import Pose, apply_controls, plan_trajectory, sim_robot, view_sim

model, data = sim_robot("franka_emika_panda")
goal = Pose.from_xyz(0.5, 0.5, 0.5)
trajectory = plan_trajectory(model, data, "hand", goal, 0.5)
view_sim(model, data, lambda data: apply_controls(data, trajectory))
