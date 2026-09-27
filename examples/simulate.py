"""Simulate and send commands to a custom robot or one from MuJoCo Menagerie."""

from rotoki import get_robot_names, simulate_robot

print(get_robot_names())
robot_name = input("Type a name from the list above and press Enter to simulate it: ")
model, data, server = simulate_robot(robot_name=robot_name)
