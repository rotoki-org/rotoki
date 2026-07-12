"""Sends and receives a custom message on a channel."""

from rotoki import Message, Node, Position


class Example(Message):
    name: str
    number: int
    path: list[Position]


def print_contents(sample):
    message = Example.decode(sample)
    channel = Example.channel(sample)
    timestamp = Example.timestamp(sample)
    print(message, channel, timestamp)


pose_0 = Position(x=1, y=2, z=3)
pose_1 = Position(x=4, y=5, z=6)
example_message = Example(name="Example", number=42, path=[pose_0, pose_1])

node = Node()
node.receive("channel_custom", lambda sample: print_contents(sample))
node.send("channel_custom", example_message)
