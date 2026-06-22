"""Creates, sends, and receives a custom message."""

from rotoki import Message, Node, Position


class Example(Message):
    name: str
    number: int
    path: list[Position]


pose_0 = Position(x=1, y=2, z=3)
pose_1 = Position(x=4, y=5, z=6)
example_message = Example(name="Example", number=42, path=[pose_0, pose_1])

node = Node()
node.receive("channel_0", lambda sample: print(Example.decode(sample)))
node.send("channel_0", example_message)
node.wait()
