from rotoki import Node, Position

"""Sends messages to two channels."""

node = Node()
node.send("channel_0", Position(x=1, y=2, z=3))
node.send("channel_1", Position(x=4, y=5, z=6))
