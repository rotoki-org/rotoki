from rotoki import Message, Position

"""Creates a custom message and prints its fields."""


class Example(Message):
    name: str
    number: int
    path: list[Position]


pose_0 = Position(x=1, y=2, z=3)
pose_1 = Position(x=4, y=5, z=6)
example_message = Example(name="Example", number=42, path=[pose_0, pose_1])
print(example_message)  # Print the entire message
print(example_message.path[0].y)  # Print the y coordinate of the first position
