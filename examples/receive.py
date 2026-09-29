"""Receives Position messages from two channels until interrupted with Ctrl+C."""

from rotoki import Node, Position

with Node("receiver") as node:
    node.receive("channel_0", lambda message: print(Position.decode(message)))
    node.receive("channel_1", lambda message: print(Position.decode(message)))
    node.spin()
