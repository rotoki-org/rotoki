from rotoki import get_robot_names, simulate_menagerie_robot

print(get_robot_names())
robot_name = input("Type a name from the list above and press Enter to simulate it: ")
simulate_menagerie_robot(robot_name)
