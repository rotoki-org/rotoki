"""Simulate a Franka Panda following a trajectory. Hit Load to reset to Home position and Ctrl+C to stop."""

from rotoki import Pose, apply_controls, load_mjcf, plan_trajectory, simulate_robot

model, data = load_mjcf("franka_emika_panda")
goal = Pose.from_xyz(0.5, 0.5, 0.5)
trajectory = plan_trajectory(model, data, "hand", goal, 0.5)
simulate_robot(model, data, lambda data: apply_controls(data, trajectory))
