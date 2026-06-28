"""Creates two asynchronous tasks that send messages at different intervals."""

import asyncio

from rotoki import Joint, Node, Position

node = Node()


async def task_one():
    while True:
        node.send("channel_0", Position(x=1, y=2, z=3))
        await asyncio.sleep(1)


async def task_two():
    joint_position = 0
    while True:
        joint = Joint(name="joint_0", position=joint_position, velocity=0, effort=0)
        node.send("joint_channel", joint)
        joint_position += 1
        await asyncio.sleep(0.01)


async def main():
    await asyncio.gather(task_one(), task_two())  # Run both tasks concurrently


asyncio.run(main())
