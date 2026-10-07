"""Simulate a Franka Panda following a trajectory. Hit Load to reset to Home position and Ctrl+C to stop the simulation."""

from rotoki import load_robot, view_simulation

model, data = load_robot("hello_robot_stretch_3")
view_simulation(model, data)
