"""Simulates a TidyBot that picks up a cube and carries it to each goal it receives."""

import copy
import html
from dataclasses import dataclass, field

import numpy as np

from rotoki import *

CUBE_SIZE = 0.025  # Half the cube's width
ABOVE = np.array([0.0, 0.0, 0.12])  # Where the gripper waits above a pick or place
GRIP = np.array([0.0, 0.0, 0.015])
RELEASE = GRIP + [0.0, 0.0, 0.005]
# Teleop's drive buttons and their keys, each with the forward and turning direction it adds
DRIVE_BUTTONS = {
    "Forward (W)": (1.0, 0.0),
    "Back (S)": (-1.0, 0.0),
    "Left (A)": (0.0, 1.0),
    "Right (D)": (0.0, -1.0),
}
TOP_SPEEDS = np.array([0.4, 0.8])  # Driving forward in m/s and turning in rad/s
ACCELERATIONS = np.array([1.0, 2.0])  # How fast the base gets up to and down from them
ARM_SPEED = 1.0  # rad/s that the arm follows its sliders at
# Holds the teleop drive button for a key while it's pressed, and keeps the key from the camera
KEYBOARD_SCRIPT = """
if (!window.teleopKeys) {
  window.teleopKeys = true;
  const buttons = {KeyW: 'Forward (W)', KeyS: 'Back (S)', KeyA: 'Left (A)', KeyD: 'Right (D)'};
  const find = (label) => [...document.querySelectorAll('button')].find((b) => b.textContent.trim() === label);
  const press = (event, type) => {
    const button = buttons[event.code] && find(buttons[event.code]);
    if (!button || event.target.closest('input, textarea')) return;
    event.stopImmediatePropagation();
    event.preventDefault();
    if (!event.repeat) button.dispatchEvent(new PointerEvent(type, {bubbles: true}));
  };
  window.addEventListener('keydown', (event) => press(event, 'pointerdown'), true);
  window.addEventListener('keyup', (event) => press(event, 'pointerup'), true);
}
"""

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

# Teleop: drive the base with buttons or WASD, and move the arm with sliders
arm_actuators = [a for a in actuator_ids if a not in base.actuator_ids]


@dataclass
class Teleop:
    on: bool = False
    # Where the base is being driven to: x, y, and yaw
    pose: np.ndarray = field(default_factory=lambda: np.zeros(3))
    # How fast it's going forward and turning
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    # Each drive button being held, until what sim time, as holds repeat while held
    held: dict[str, float] = field(default_factory=dict)


teleop = Teleop()
# For checking the base won't drive into anything
scratch = mujoco.MjData(planning_model)
with server.gui.add_folder("Teleop"):
    teleop_button = server.gui.add_button("Teleop Mode")
    drive_buttons = {
        label: server.gui.add_button(label, visible=False) for label in DRIVE_BUTTONS
    }
    arm_sliders = []
    for actuator in arm_actuators:
        joint = model.actuator_trnid[actuator, 0]
        low, high = (
            model.jnt_range[joint] if model.jnt_limited[joint] else (-np.pi, np.pi)
        )
        name = model.joint(joint).name.split("/")[-1].replace("_", " ").capitalize()
        arm_sliders.append(
            server.gui.add_slider(name, low, high, 0.01, 0.0, visible=False)
        )
    gripper_slider = server.gui.add_slider(
        "Gripper", 0.0, 255.0, 1.0, 0.0, visible=False
    )
    # An image that fails to load runs the keyboard script, as HTML added here can't hold a script tag
    server.gui.add_html(
        f'<img src="data:," style="display: none" onerror="{html.escape(KEYBOARD_SCRIPT)}">'
    )


@teleop_button.on_click
def toggle_teleop(_):
    on = not teleop.on
    if on:
        # Stop carrying the cube, and start the controls from where the robot is
        steps.clear()
        routes.clear()
        trajectories.clear()
        paths.clear()
        teleop.pose = get_base_pose(base, data)
        teleop.velocity[:] = 0.0
        for slider, actuator in zip(arm_sliders, arm_actuators):
            joint = model.actuator_trnid[actuator, 0]
            slider.value = float(
                np.clip(data.qpos[model.jnt_qposadr[joint]], slider.min, slider.max)
            )
        gripper_slider.value = float(data.ctrl[fingers])
    teleop.on = on
    teleop_button.label = "Exit Teleop Mode" if on else "Teleop Mode"
    for control in [*drive_buttons.values(), *arm_sliders, gripper_slider]:
        control.visible = on
    print(f"arm: teleop {'on' if on else 'off'}")


for label, button in drive_buttons.items():

    @button.on_hold(callback_hz=20.0)
    def hold(_, label=label):
        # Held a little longer than the time between holds, in sim time like the driving
        teleop.held[label] = data.time + 0.15


def on_goal(sample):
    if replaying:
        return
    if teleop.on:
        print("arm: in teleop mode, ignoring the goal")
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


def advance(pose, velocity, seconds):
    """Where the base gets to from a pose of x, y, and yaw, going at a forward and turning velocity."""
    (x, y, yaw), (forward, turn) = pose, velocity
    distance = forward * seconds
    return np.array(
        [x + distance * np.cos(yaw), y + distance * np.sin(yaw), yaw + turn * seconds]
    )


def is_clear(data, pose):
    scratch.qpos[:] = data.qpos
    return is_base_collision_free(planning_model, scratch, base, pose)


def drive_teleop(data):
    """Drive the base from the held buttons, and move the arm toward its sliders."""
    dt = model.opt.timestep
    held = [
        DRIVE_BUTTONS[label]
        for label, until in teleop.held.items()
        if until > data.time
    ]
    wanted = np.sum(held, axis=0) * TOP_SPEEDS if held else np.zeros(2)
    if teleop.velocity.any():
        # Brake in time if carrying on would reach something within the distance it takes to stop
        stopping_time = (np.abs(teleop.velocity) / ACCELERATIONS).max()
        if not is_clear(
            data, advance(teleop.pose, teleop.velocity, stopping_time / 2 + 0.05)
        ):
            wanted = np.zeros(2)
    limit = ACCELERATIONS * dt
    teleop.velocity += np.clip(wanted - teleop.velocity, -limit, limit)
    if teleop.velocity.any():
        pose = advance(teleop.pose, teleop.velocity, dt)
        if is_clear(data, pose):
            teleop.pose = pose
        else:
            teleop.velocity[:] = (
                0.0  # Braking wasn't enough, so stop dead rather than drive in
            )
    # A route that stays at one pose holds the base there
    drive_route(base, data, Trajectory([JointState(teleop.pose.tolist())], [0.0]))
    targets = np.array([slider.value for slider in arm_sliders])
    step = np.clip(targets - data.ctrl[arm_actuators], -ARM_SPEED * dt, ARM_SPEED * dt)
    data.ctrl[arm_actuators] += step
    data.ctrl[fingers] = gripper_slider.value


def control(data):
    if teleop.on:
        drive_teleop(data)
    elif not replaying:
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
            apply_controls(model, data, trajectory)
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
