"""Simulate and control a custom robot or one from MuJoCo Menagerie."""

import numpy as np

from rotoki import apply_controls, get_robot_names, simulate_robot


def move_actuators(model, data):
    apply_controls(data, np.full(model.nu, 0.5 * np.sin(data.time)))


print(get_robot_names())
robot_name = input("Type a name from the list above and press Enter to simulate it: ")
model, data, server = simulate_robot(robot_name=robot_name, controller=move_actuators)
