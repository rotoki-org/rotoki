"""Sends the arm a goal to carry the cube back and forth between the two tables."""

import threading
import time
from contextlib import suppress
from itertools import cycle

from rotoki import Node, Pose

# Where the cube's center goes, resting on top of each table
goals = cycle([(-0.5, 1.2, 0.625), (1.0, 0.0, 0.625)])
placed = threading.Event()

time.sleep(5)  # Give the arm time to load before the first goal

with Node("commander") as node, suppress(KeyboardInterrupt):
    node.receive("placed", lambda sample: placed.set())
    for goal in goals:
        placed.clear()
        node.send("goal", Pose.from_xyz(*goal))
        placed.wait(40)  # Move on anyway if the arm gave up on the goal
