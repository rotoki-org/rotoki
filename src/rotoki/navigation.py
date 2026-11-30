"""Navigation for wheeled mobile bases using OMPL for collision-free routes in the plane."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, cast

import mujoco
import numpy as np
import numpy.typing as npt

from .message import Orientation, Pose, Trajectory
from .planning import PlanningError, _require_ompl, sample_path, time_path

if TYPE_CHECKING:
    from ompl import base as ob


@dataclass
class WheeledBase:
    """A mobile base found by get_wheeled_base, and how to read and drive its pose of x, y, and yaw."""

    kind: Literal["planar", "differential"]
    body_id: int
    robot_body_ids: set[int]
    joint_ids: list[int]
    qpos_ids: npt.NDArray[np.intp]
    actuator_ids: npt.NDArray[np.intp]
    start_qpos: npt.NDArray[np.float64]
    start_pose: npt.NDArray[np.float64]
    center: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(3))
    axes: npt.NDArray[np.float64] = field(default_factory=lambda: np.eye(2))
    wheel_offsets: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))
    wheel_scales: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))
    max_speed: float = np.inf


def get_wheeled_base(
    model: mujoco.MjModel, data: mujoco.MjData, robot: str | None = None
) -> WheeledBase:
    """Find a robot's wheeled base, named robot/... by add_sim_robot, or the only one, in its current pose."""
    joints = [
        j
        for j in range(model.njnt)
        if robot is None or model.body(model.jnt_bodyid[j]).name.startswith(f"{robot}/")
    ]
    free = [j for j in joints if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    if free:
        return _differential_base(model, data, joints, free[0])
    return _planar_base(model, data, joints)


def get_base_pose(base: WheeledBase, data: mujoco.MjData) -> npt.NDArray[np.float64]:
    """Return the base's x, y, and yaw in the world at its center."""
    rotation = data.xmat[base.body_id].reshape(3, 3)
    center = data.xpos[base.body_id] + rotation @ base.center
    return np.array([center[0], center[1], np.arctan2(rotation[1, 0], rotation[0, 0])])


def set_base_pose(base: WheeledBase, data: mujoco.MjData, pose: npt.ArrayLike) -> None:
    """Write the joint positions that put the base's center at x, y, and yaw in the world."""
    x, y, yaw = np.asarray(pose, dtype=np.float64)
    turn = yaw - base.start_pose[2]
    if base.kind == "planar":
        offset = np.array([x, y]) - base.start_pose[:2]
        data.qpos[base.qpos_ids] = base.start_qpos + [*(base.axes @ offset), turn]
        return
    start_quat = base.start_qpos[3:]
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, Orientation.from_rpy(0, 0, turn).to_array(), start_quat)
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, quat)
    center = rotation.reshape(3, 3) @ base.center
    position = [x - center[0], y - center[1], base.start_qpos[2]]
    data.qpos[base.qpos_ids] = [*position, *quat]


def is_base_collision_free(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    base: WheeledBase,
    pose: npt.ArrayLike,
    clearance: float = 0.0,
) -> bool:
    """Return whether the base at a pose is at least clearance meters from everything but the floor and itself.

    Near misses are only found within the geoms' margins, which plan_route raises to its clearance.
    """
    set_base_pose(base, data, pose)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_collision(model, data)
    geoms = data.contact.geom[: data.ncon]
    touching = data.contact.dist[: data.ncon] > clearance - 1e-4
    floor = np.any(model.geom_type[geoms] == mujoco.mjtGeom.mjGEOM_PLANE, axis=1)
    on_robot = np.isin(model.geom_bodyid[geoms], list(base.robot_body_ids))
    # Only contacts between the robot and something else, ignoring itself and other robots' own contacts
    between = on_robot.sum(axis=1) == 1
    return bool(np.all(touching | floor | ~between))


def plan_route(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    base: WheeledBase,
    goal_pose: Pose,
    max_velocity: float = 0.5,
    max_angular_velocity: float = 1.0,
    timeout: float = 1.0,
    seed: int | None = None,
    clearance: float = 0.05,
    search_margin: float = 2.0,
) -> Trajectory:
    """Plan a collision-free route for the base from its current pose to a goal, as a trajectory of x, y, and yaw."""
    _require_ompl()
    from ompl import base as ob
    from ompl import geometric as og
    from ompl import util as ou

    # A copy whose geoms report contacts within the clearance
    planning_model = copy.copy(model)
    planning_model.geom_margin[:] = np.maximum(planning_model.geom_margin, clearance)
    scratch = mujoco.MjData(planning_model)
    scratch.qpos[:] = data.qpos
    start = get_base_pose(base, data)
    goal = np.array([goal_pose.position.x, goal_pose.position.y, start[2]])
    differential = base.kind == "differential"
    if differential:
        # Leave headroom below the wheels' top speed for correcting errors
        max_velocity = min(max_velocity, 0.8 * base.max_speed)
        max_angular_velocity = min(
            max_angular_velocity,
            0.8 * base.max_speed / np.abs(base.wheel_offsets).max(),
        )
    if goal_pose.orientation is not None:
        goal[2] = _yaw(goal_pose.orientation)
    elif differential:
        goal[2] = np.arctan2(goal[1] - start[1], goal[0] - start[0])

    for name, pose in (("start", start), ("goal", goal)):
        if not is_base_collision_free(planning_model, scratch, base, pose, clearance):
            raise PlanningError(
                f"The base's {name} is in collision or within {clearance} m of an obstacle"
            )

    if seed is not None:
        log_level = ou.getLogLevel()
        ou.setLogLevel(ou.LogLevel.LOG_NONE)
        ou.RNG.setSeed(seed)
        ou.setLogLevel(log_level)

    space = ob.ReedsSheppStateSpace(0.05) if differential else ob.SE2StateSpace()
    bounds = ob.RealVectorBounds(2)
    bounds.low = (np.minimum(start[:2], goal[:2]) - search_margin).tolist()
    bounds.high = (np.maximum(start[:2], goal[:2]) + search_margin).tolist()
    space.setBounds(bounds)

    def to_pose(state: ob.State) -> list[float]:
        state = cast(ob.SE2StateType, state)
        return [state.getX(), state.getY(), state.getYaw()]

    def is_valid(state: ob.State) -> bool:
        return is_base_collision_free(
            planning_model, scratch, base, to_pose(state), clearance
        )

    setup = og.SimpleSetup(space)
    setup.setStateValidityChecker(is_valid)
    start_state = cast(ob.SE2StateType, space.allocState())
    start_state.setXY(start[0], start[1])
    start_state.setYaw(start[2])
    goal_state = cast(ob.SE2StateType, space.allocState())
    goal_state.setXY(goal[0], goal[1])
    goal_state.setYaw(goal[2])
    setup.setStartAndGoalStates(start_state, goal_state)
    setup.getSpaceInformation().setStateValidityCheckingResolution(0.002)
    setup.setPlanner(og.RRTConnect(setup.getSpaceInformation()))

    for _ in range(5):
        setup.clear()
        setup.solve(timeout)
        if not setup.haveExactSolutionPath():
            continue
        setup.simplifySolution()
        path = np.array([to_pose(s) for s in setup.getSolutionPath().getStates()])
        if differential:
            path = _turn_and_drive(path, keep_yaw=goal_pose.orientation is not None)
        path[:, 2] = start[2] + np.cumsum(_wrap(np.diff(path[:, 2], prepend=start[2])))
        if _is_path_collision_free(planning_model, scratch, base, path, clearance):
            limits = [max_velocity, max_velocity, max_angular_velocity]
            return time_path(path, limits, np.multiply(limits, 2), data.time)
    raise PlanningError(f"No route found within {timeout} seconds")


def drive_route(base: WheeledBase, data: mujoco.MjData, route: Trajectory) -> None:
    """Write the base's actuator controls to follow a route from plan_route at the current time."""
    reference = sample_path(route, data.time)
    if base.kind == "planar":
        offset = reference[:2] - base.start_pose[:2]
        turn = reference[2] - base.start_pose[2]
        data.ctrl[base.actuator_ids] = base.start_qpos + [*(base.axes @ offset), turn]
        return

    step = 0.05
    ahead = sample_path(route, data.time + step)
    x, y, yaw = get_base_pose(base, data)
    forward = np.array([np.cos(yaw), np.sin(yaw)])
    left = np.array([-forward[1], forward[0]])
    error = reference[:2] - [x, y]
    error_x, error_y = error @ forward, error @ left
    error_yaw = _wrap(reference[2] - yaw)
    reference_heading = np.array([np.cos(reference[2]), np.sin(reference[2])])
    reference_velocity = (ahead[:2] - reference[:2]) @ reference_heading / step
    reference_turn = (ahead[2] - reference[2]) / step
    velocity = reference_velocity * np.cos(error_yaw) + 2.0 * error_x
    turn = reference_turn + reference_velocity * 8.0 * error_y + 4.0 * np.sin(error_yaw)
    wheel_speeds = velocity - turn * base.wheel_offsets
    data.ctrl[base.actuator_ids] = wheel_speeds / base.wheel_scales


def get_route_path(route: Trajectory, height: float = 0.02) -> npt.NDArray[np.float64]:
    """Returns the world positions the base's center passes through along a route from plan_route, at a height."""
    path = np.array([state.positions for state in route.states])
    return np.column_stack([path[:, :2], np.full(len(path), height)])


def _differential_base(
    model: mujoco.MjModel, data: mujoco.MjData, joints: list[int], free: int
) -> WheeledBase:
    body = int(model.jnt_bodyid[free])
    rotation = data.xmat[body].reshape(3, 3)
    wheels, actuators, positions, scales = [], [], [], []
    for actuator in range(model.nu):
        joint = int(model.actuator_trnid[actuator, 0])
        if (
            model.actuator_trntype[actuator] != mujoco.mjtTrn.mjTRN_JOINT
            or joint not in joints
            or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE
            or not _is_velocity_actuator(model, actuator)
        ):
            continue
        axis = rotation.T @ data.xaxis[joint]
        if abs(axis[1]) < 0.9:  # Not a wheel along the side
            continue
        wheel_body = int(model.jnt_bodyid[joint])
        radius = _wheel_radius(model, wheel_body)
        gear = model.actuator_gear[actuator, 0]
        wheels.append(joint)
        actuators.append(actuator)
        positions.append(rotation.T @ (data.xpos[wheel_body] - data.xpos[body]))
        # A wheel spinning about axis rolls its center along axis × up
        scales.append(radius * np.cross(axis, [0, 0, 1])[0] / gear)
    positions = np.array(positions).reshape(-1, 3)
    if not (np.any(positions[:, 1] > 0) and np.any(positions[:, 1] < 0)):
        raise ValueError(
            "No wheeled base found: a free-floating base needs velocity actuators on wheels on both sides"
        )
    center = positions.mean(axis=0)
    center[2] = 0.0
    adr = model.jnt_qposadr[free]
    base = WheeledBase(
        kind="differential",
        body_id=body,
        robot_body_ids=_subtree(model, body),
        joint_ids=[free, *wheels],
        qpos_ids=np.arange(adr, adr + 7),
        actuator_ids=np.array(actuators, dtype=np.intp),
        start_qpos=data.qpos[adr : adr + 7].copy(),
        start_pose=np.zeros(3),
        center=center,
        wheel_offsets=positions[:, 1] - center[1],
        wheel_scales=np.array(scales),
    )
    limited = model.actuator_ctrllimited[base.actuator_ids].astype(bool)
    top_controls = np.abs(model.actuator_ctrlrange[base.actuator_ids]).min(axis=1)
    speeds = np.where(limited, top_controls * np.abs(base.wheel_scales), np.inf)
    base.max_speed = float(speeds.min())
    base.start_pose = get_base_pose(base, data)
    return base


def _planar_base(
    model: mujoco.MjModel, data: mujoco.MjData, joints: list[int]
) -> WheeledBase:
    def find(joint_type: mujoco.mjtJoint, axis: int) -> int | None:
        for joint in joints:
            if (
                model.jnt_type[joint] == joint_type
                and abs(data.xaxis[joint][axis]) > 0.99
            ):
                return joint
        return None

    planar = [
        find(mujoco.mjtJoint.mjJNT_SLIDE, 0),
        find(mujoco.mjtJoint.mjJNT_SLIDE, 1),
        find(mujoco.mjtJoint.mjJNT_HINGE, 2),
    ]
    actuators = [
        next(
            (
                a
                for a in range(model.nu)
                if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
                and model.actuator_trnid[a, 0] == joint
                and model.actuator_biasprm[a, 1] < 0  # Position actuator
            ),
            None,
        )
        for joint in planar
    ]
    if None in planar or None in actuators:
        raise ValueError(
            "No wheeled base found: needs a free joint with wheels, or x, y, and yaw joints with position actuators"
        )
    planar_joints = cast(list[int], planar)
    body = int(model.jnt_bodyid[planar_joints[2]])
    qpos_ids = model.jnt_qposadr[planar_joints]
    yaw_sign = np.sign(data.xaxis[planar_joints[2]][2])
    base = WheeledBase(
        kind="planar",
        body_id=body,
        robot_body_ids=_subtree(model, int(model.jnt_bodyid[planar_joints[0]])),
        joint_ids=planar_joints,
        qpos_ids=qpos_ids,
        actuator_ids=np.array(actuators, dtype=np.intp),
        start_qpos=data.qpos[qpos_ids].copy(),
        start_pose=np.zeros(3),
        center=data.xmat[body].reshape(3, 3).T
        @ (data.xanchor[planar_joints[2]] - data.xpos[body]),
        axes=np.array([data.xaxis[j][:2] for j in planar_joints[:2]]),
    )
    base.start_pose = get_base_pose(base, data)
    if yaw_sign < 0:
        raise ValueError("The base's yaw joint must turn counterclockwise")
    return base


def _is_velocity_actuator(model: mujoco.MjModel, actuator: int) -> bool:
    """An actuator whose control is a target velocity: force = kv * (control - velocity)."""
    gain, bias = model.actuator_gainprm[actuator], model.actuator_biasprm[actuator]
    return bool(gain[0] > 0 and bias[0] == 0 and bias[1] == 0 and bias[2] == -gain[0])


def _wheel_radius(model: mujoco.MjModel, body: int) -> float:
    """The largest half extent of the wheel's colliding geoms."""
    geoms = [
        g
        for g in range(model.ngeom)
        if model.geom_bodyid[g] == body
        and (model.geom_contype[g] or model.geom_conaffinity[g])
    ]
    if not geoms:
        raise ValueError(f"Wheel {model.body(body).name} has no colliding geoms")
    return float(max(model.geom_aabb[g, 3:].max() for g in geoms))


def _subtree(model: mujoco.MjModel, root: int) -> set[int]:
    bodies = {root}
    for body in range(root + 1, model.nbody):
        if model.body_parentid[body] in bodies:
            bodies.add(body)
    return bodies


def _turn_and_drive(
    path: npt.NDArray[np.float64], keep_yaw: bool
) -> npt.NDArray[np.float64]:
    """Replace each step of a path with turning in place to face it, forward or in reverse, then driving straight."""
    poses = [path[0]]
    for end in path[1:]:
        x, y, yaw = poses[-1]
        dx, dy = end[0] - x, end[1] - y
        if np.hypot(dx, dy) > 1e-6:
            heading = np.arctan2(dy, dx)
            if abs(_wrap(heading - yaw)) > np.pi / 2:
                heading += np.pi  # Reverse
            poses.append(np.array([x, y, heading]))
            poses.append(np.array([end[0], end[1], heading]))
    if keep_yaw:
        poses.append(np.array([path[-1][0], path[-1][1], path[-1][2]]))
    unique = [poses[0]]
    for pose in poses[1:]:
        if np.any(np.abs(pose - unique[-1]) > 1e-9):
            unique.append(pose)
    return np.array(unique)


def _is_path_collision_free(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    base: WheeledBase,
    path: npt.NDArray[np.float64],
    clearance: float,
) -> bool:
    """Check poses along each straight or turning step, every 2 cm or 2 degrees."""
    for row in range(len(path) - 1):
        start, end = path[row], path[row + 1]
        steps = int(
            max(
                np.hypot(*(end[:2] - start[:2])) / 0.02,
                abs(end[2] - start[2]) / np.radians(2),
                1,
            )
        )
        for fraction in np.linspace(0, 1, steps + 1):
            pose = start + fraction * (end - start)
            if not is_base_collision_free(model, data, base, pose, clearance):
                return False
    return True


def _wrap(angle: npt.ArrayLike) -> npt.NDArray[np.float64]:
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def _yaw(orientation: Orientation) -> float:
    w, x, y, z = orientation.to_array()
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
