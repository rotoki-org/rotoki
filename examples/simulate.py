"""Simulate a Franka Panda following a trajectory. Hit Load to reset to Home position and Ctrl+C to stop the simulation."""

from rotoki import Pose, apply_controls, load_robot, plan_trajectory, view_simulation

model, data = load_robot("franka_emika_panda")
goal = Pose.from_xyz(0.5, 0.5, 0.5)
trajectory = plan_trajectory(model, data, "hand", goal, 0.5)
view_simulation(model, data, lambda data: apply_controls(data, trajectory))
