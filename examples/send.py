"""Sends Position messages to two channels, once."""

from rotoki import Node, Position

with Node("sender") as node:
    node.send("channel_0", Position(x=1, y=2, z=3))
    node.send("channel_1", Position(x=4, y=5, z=6))
