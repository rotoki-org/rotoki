"""Creates two concurrent tasks that send messages at different intervals."""

import asyncio

from rotoki import Node, Position

node = Node()


async def task_one():
    while True:
        node.send("channel_0", Position(x=1, y=2, z=3))
        await asyncio.sleep(0.5)


async def task_two():
    while True:
        node.send("channel_1", Position(x=4, y=5, z=6))
        await asyncio.sleep(2)


async def main():
    await asyncio.gather(task_one(), task_two())  # Run both tasks concurrently


asyncio.run(main())
