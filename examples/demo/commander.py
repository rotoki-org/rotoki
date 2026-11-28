"""Sends the arm a new goal pose every 8 seconds, cycling through a few reachable points."""

import time
from itertools import cycle

from rotoki import Node, Pose

goals = cycle([(0.5, 0.3, 0.5), (0.4, -0.3, 0.4), (0.6, 0.0, 0.3)])


def send_goal():
    node.send("goal", Pose.from_xyz(*next(goals)))


time.sleep(5)  # Give the arm time to load before the first goal

with Node("commander") as node:
    node.schedule(5, send_goal)
    node.spin()
