"""Simulates a Franka Panda at http://localhost:8080 that plans a trajectory to each goal it receives and sends its joint states, until told to replay a recording."""

import numpy as np

from rotoki import *

sim = open_sim()
add_sim_robot(sim, "franka_emika_panda", "arm")
model, data = build_sim(sim)
actuator_ids, qpos_ids = get_joint_actuators(model, "arm")
trajectories = []
replayed = []  # The latest replayed joint positions, once replaying

server = open_viewer(port=8080)
status = server.scene.add_label("/status", "Live", position=(0.0, 0.0, 1.2))


def on_goal(sample):
    if status.text == "Live":
        goal = Pose.decode(sample)
        trajectories[:] = [
            plan_trajectory(model, data, "arm/hand", goal, 0.5, robot="arm")
        ]
        print(f"arm: planned to {goal.position}")


def on_replay(sample):
    status.text = "Now replaying"
    print("arm: now replaying")


def on_joint_states(sample):
    if status.text == "Now replaying":
        replayed[:] = [np.array(JointState.decode(sample).positions)]


def send_joint_states(node):
    if status.text == "Live":
        node.send("joint_states", JointState(get_joint_positions(data).tolist()))


def control(data):
    if status.text == "Live":
        for trajectory in trajectories:
            apply_controls(data, trajectory)
    elif replayed:
        apply_controls(data, replayed[0][qpos_ids], actuator_ids)


with Node("arm") as node:
    node.receive("goal", on_goal)
    node.receive("replay", on_replay)
    node.receive("joint_states", on_joint_states)
    node.schedule(0.05, send_joint_states, node)
    add_node_graph(server, node)
    run_sim(model, data, control, server)
