"""Receives messages from two channels and prints their contents."""

from rotoki import Node, Position


def print_info(message):
    position = Position.decode(message)
    channel = Position.channel(message)
    timestamp = Position.timestamp(message)
    print(f"Position: {position}, Channel: {channel}, Timestamp: {timestamp}")


node = Node()
node.receive("channel_0", lambda message: print_info(message))  # Runs in the background
node.receive("channel_1", lambda message: print_info(message))  # Runs in the background
node.wait()  # Wait for the user to interrupt with Ctrl+C
