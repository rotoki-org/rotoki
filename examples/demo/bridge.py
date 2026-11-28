"""Bridges the arm to ROS 2 running `ros2 run rmw_zenoh_cpp rmw_zenohd`."""

from rotoki import JointState, Node, Pose, RosNode


def send_joint_states(sample):
    ros.send_ros("/joint_states", JointState.decode(sample))


def send_goal(goal):
    node.send("goal", goal)


with Node("bridge") as node, RosNode("rotoki_bridge") as ros:
    node.receive("joint_states", send_joint_states)
    ros.receive_ros("/goal_pose", Pose, send_goal)
    node.spin()
