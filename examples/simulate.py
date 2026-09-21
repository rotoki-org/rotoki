"""Simulate a custom robot or one from MuJoCo Menagerie."""

from rotoki import get_robot_names, simulate_custom_robot, simulate_menagerie_robot

print(get_robot_names() + ["custom_robot"])
robot_name = input("Type a name from the list above and press Enter to simulate it: ")

if robot_name == "custom_robot":
    simulate_custom_robot("examples/robot.xml")
else:
    simulate_menagerie_robot(robot_name)
