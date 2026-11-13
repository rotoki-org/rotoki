"""Bridge with ROS 2 running `ros2 run rmw_zenoh_cpp rmw_zenohd` until interrupted with Ctrl+C."""

from rotoki import JointState, Pose, RosNode

with RosNode("rotoki_example") as node:
    node.receive_ros("/joint_states", JointState, print)
    node.schedule(0.5, node.send_ros, "/pose", Pose.from_xyz(1, 2, 3))
    node.spin()
