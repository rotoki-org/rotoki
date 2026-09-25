"""Simulate and send commands to a custom robot or one from MuJoCo Menagerie."""

from rotoki import Command, Node, get_robot_names, simulate_robot

print(get_robot_names())
robot_name = input("Type a name from the list above and press Enter to simulate it: ")
model, data, server = simulate_robot(robot_name=robot_name)


def handle_command(message):
    command = Command.decode(message)
    for i, name in enumerate(command.name):
        actuator_id = model.actuator(name).id
        if command.position:
            data.ctrl[actuator_id] = command.position[i]


node = Node("simulation_controller")
node.receive("commands", handle_command)
