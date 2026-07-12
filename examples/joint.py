"""Sends a JointList message on a channel repeatedly."""

from rotoki import Node, Joint, JointList
import time

node = Node()
position = 0.0
while True:
    joint_0 = Joint(name="joint_0", position=position)
    joint_1 = Joint(name="joint_1", position=position)
    joint_list = JointList(joints=[joint_0, joint_1])
    node.send("joint_command", joint_list)
    position += 0.01
    time.sleep(0.01)
