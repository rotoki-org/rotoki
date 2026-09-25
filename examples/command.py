"""Schedules sending JointCommandList messages to a channel until interrupted with Ctrl+C."""

import asyncio

from rotoki import JointCommand, JointCommandList, Node


async def main():
    node = Node("joint_controller")
    joint_command_0 = JointCommand(name="joint_0", position=1.0)
    joint_command_1 = JointCommand(name="joint_1", position=2.0)
    joint_command_list = JointCommandList(commands=[joint_command_0, joint_command_1])
    node.schedule(1.0, node.send, "joint_commands", joint_command_list)
    await asyncio.Event().wait()


asyncio.run(main())
