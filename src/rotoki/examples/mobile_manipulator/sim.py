"""Simulates a TidyBot that picks up a cube and carries it to each goal it receives."""

import copy

import numpy as np

from rotoki import *

CUBE_SIZE = 0.025  # Half the cube's width
ABOVE = np.array([0.0, 0.0, 0.12])  # Where the gripper waits above a pick or place
GRIP = np.array([0.0, 0.0, 0.015])
RELEASE = GRIP + [0.0, 0.0, 0.005]

sim = open_sim()
add_sim_robot(sim, "stanford_tidybot", "arm")
add_sim_box(sim, "box_0", (1.0, 0.0, 0.3), (0.2, 0.3, 0.3))
add_sim_box(sim, "box_1", (-0.5, 1.2, 0.3), (0.3, 0.2, 0.3))
add_sim_box(
    sim,
    "cube",
    (1.0, 0.0, 0.6 + CUBE_SIZE),
    (CUBE_SIZE,) * 3,
    (0.9, 0.3, 0.2, 1.0),
    mass=0.1,
)
model, data = build_sim(sim)
model.stat.extent = (
    1.0  # Start the view 3 m from the scene's center, closer than the default
)
# Plan as if the cube weren't there, so reaching around and carrying it aren't collisions
planning_model = copy.copy(model)
planning_model.geom_contype[model.geom("cube").id] = 0
planning_model.geom_conaffinity[model.geom("cube").id] = 0
base = get_wheeled_base(model, data, "arm")
actuator_ids, qpos_ids = get_joint_actuators(model, "arm")
fingers = model.actuator("arm/fingers_actuator").id
routes = []
trajectories = []
steps = []  # The pick-and-place steps left, each started once the one before ends
step_end = [0.0]  # The sim time the current step ends
replayed = []  # The latest replayed joint positions, once replaying

server = open_viewer(port=8080)
replaying = False  # Set once told to replay the recording
paths = add_paths(server)  # The latest planned route and arm path
add_sim_camera(server, model, data, "arm/wrist")


def on_goal(sample):
    if replaying:
        return
    if steps:
        print("arm: still carrying the cube, ignoring the goal")
        return
    pick = data.body("cube").xpos.copy()
    place = Pose.decode(sample).position
    place = np.array([place.x, place.y, place.z])
    print(f"arm: carrying the cube from {pick.round(2)} to {place.round(2)}")
    steps[:] = [
        lambda data: drive_to(data, pick),
        lambda data: move_gripper(data, pick + ABOVE),
        lambda data: move_gripper(data, pick + GRIP),
        lambda data: grip(data, closed=True),
        lambda data: move_gripper(data, pick + ABOVE),
        lambda data: drive_to(data, place),
        lambda data: move_gripper(data, place + ABOVE),
        lambda data: move_gripper(data, place + RELEASE),
        lambda data: grip(data, closed=False),
        lambda data: move_gripper(data, place + ABOVE),
        placed,
    ]
    step_end[0] = 0.0


def drive_to(data, target):
    """Drive to stand short of the target, facing it, so the arm can reach it."""
    x, y, _ = get_base_pose(base, data)
    straight = np.arctan2(target[1] - y, target[0] - x)
    for turn in np.radians([0, 30, -30, 60, -60, 90, -90]):
        heading = straight + turn
        stand = target[:2] - 0.6 * np.array([np.cos(heading), np.sin(heading)])
        goal = Pose(Position(*stand, 0.0), Orientation.from_rpy(0, 0, heading))
        try:
            routes[:] = [plan_route(planning_model, data, base, goal)]
            break
        except PlanningError as error:
            failure = error
    else:
        raise failure
    paths.draw("route", get_route_path(routes[0]), (0, 150, 255))
    paths.remove("arm_path")
    return routes[0].times[-1]


def move_gripper(data, position):
    """Move the gripper to a position, pointing down and across the base's heading."""
    heading = get_base_pose(base, data)[2]
    goal = Pose(
        Position(*position), Orientation.from_rpy(np.pi, 0, heading + np.pi / 2)
    )
    trajectories[:] = [
        plan_trajectory(
            planning_model,
            data,
            "arm/pinch_site",
            goal,
            0.5,
            robot="arm",
            fixed_joints=base.joint_ids,
        )
    ]
    paths.draw(
        "arm_path",
        get_frame_path(model, data, "arm/pinch_site", trajectories[0]),
        (255, 140, 0),
    )
    return trajectories[0].times[-1]


def grip(data, closed):
    data.ctrl[fingers] = 255 if closed else 0
    return data.time + 1.0  # Time for the fingers to close or open


def placed(data):
    """Tell the commander and recorder the cube is at its goal and the gripper is clear."""
    node.send("placed", b"")
    return data.time


def on_replay(sample):
    global replaying
    replaying = True
    set_banner(server, "Replay", dark_mode=True)
    paths.clear()  # The replay isn't following a plan
    print("arm: now replaying")


def on_joint_states(sample):
    if replaying:
        replayed[:] = [np.array(JointState.decode(sample).positions)]


def send_joint_states(node):
    if not replaying:
        node.send("joint_states", JointState(get_joint_positions(data).tolist()))


def control(data):
    if not replaying:
        if steps and data.time >= step_end[0]:
            step = steps.pop(0)
            try:
                step_end[0] = step(data)
            except PlanningError as error:
                print(f"arm: giving up on the cube: {error}")
                steps.clear()
        if routes:
            drive_route(base, data, routes[0])
        for trajectory in trajectories:
            apply_controls(data, trajectory)
    elif replayed:
        data.qpos[:] = replayed[0]
        data.qvel[:] = 0.0
        data.ctrl[actuator_ids] = replayed[0][qpos_ids]


with Node("arm") as node:
    node.receive("goal", on_goal)
    node.receive("replay", on_replay)
    node.receive("joint_states", on_joint_states)
    node.schedule(0.05, send_joint_states, node)
    add_node_graph(server, node)
    run_sim(model, data, control, server)
