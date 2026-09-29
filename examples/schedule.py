"""Schedules sending Position messages to two channels until interrupted with Ctrl+C."""

from rotoki import Node, Position

with Node("sender") as node:
    node.schedule(0.5, node.send, "channel_0", Position(x=1, y=2, z=3))
    node.schedule(1.0, node.send, "channel_1", Position(x=4, y=5, z=6))
    node.spin()
