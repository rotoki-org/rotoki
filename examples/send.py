"""Sends Position messages every second to two channels until interrupted with Ctrl+C."""

from time import sleep

from rotoki import Node, Position

node = Node("sender")

while True:
    node.send("channel_0", Position(x=1, y=2, z=3))
    node.send("channel_1", Position(x=4, y=5, z=6))
    sleep(1)
