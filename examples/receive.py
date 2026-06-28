"""Receives messages from two channels."""

from rotoki import Node, Position

node = Node()
node.receive("channel_0", lambda message: print(Position.decode(message)))
node.receive("channel_1", lambda message: print(Position.decode(message)))
