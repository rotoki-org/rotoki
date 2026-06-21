"""Sends messages to two channels asynchronously."""

import asyncio

from rotoki import Node, Position

node = Node()


async def loop_one():
    while True:
        node.send("channel_0", Position(x=1, y=2, z=3))
        await asyncio.sleep(0.5)


async def loop_two():
    while True:
        node.send("channel_1", Position(x=4, y=5, z=6))
        await asyncio.sleep(2)


async def main():
    await asyncio.gather(loop_one(), loop_two())  # Run both loops concurrently


asyncio.run(main())
