"""Simulates a Franka Panda at http://localhost:8080 that plans a trajectory to each goal it receives and sends its joint states."""

from rotoki import *

sim = open_sim()
add_sim_robot(sim, "franka_emika_panda", "arm")
model, data = build_sim(sim)
trajectories = []


def on_goal(sample):
    goal = Pose.decode(sample)
    trajectories[:] = [plan_trajectory(model, data, "arm/hand", goal, 0.5, robot="arm")]
    print(f"arm: planned to {goal.position}")


def send_joint_states(node):
    node.send("joint_states", JointState(get_joint_positions(data).tolist()))


with Node("arm") as node:
    node.receive("goal", on_goal)
    node.schedule(0.05, send_joint_states, node)
    run_sim(model, data, trajectories)
