"""Motion planning for MuJoCo robots using mink for IK and OMPL for collision-free paths."""

from __future__ import annotations

import importlib.util
import itertools
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import mink
import mujoco
import numpy as np
import numpy.typing as npt

from .message import JointState, Pose, Trajectory
from .simulator import (
    get_joint_actuators,
    get_named_joint_actuators,
    get_robot_joints,
)

if TYPE_CHECKING:
    from ompl import base as ob


def _require_ompl() -> None:
    """Raises an ImportError explaining how to get OMPL, which has no Windows builds, if it is missing."""
    if importlib.util.find_spec("ompl") is None:
        raise ImportError(
            "Path planning needs OMPL, which has no Windows builds on PyPI. "
            "Run this on Linux, macOS, or WSL."
        )


class PlanningError(RuntimeError):
    """Raised when no IK solution or collision-free path is found."""


def joint_limits(
    model: mujoco.MjModel,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Returns the lower and upper position of each joint, using ±pi for unlimited joints."""
    lower = np.where(model.jnt_limited, model.jnt_range[:, 0], -np.pi)
    upper = np.where(model.jnt_limited, model.jnt_range[:, 1], np.pi)
    return lower, upper


def solve_ik(
    model: mujoco.MjModel,
    qpos: npt.ArrayLike,
    frame: str,
    goal: Pose,
    max_iterations: int = 500,
    tolerance: float = 1e-4,
    attempts: int = 10,
    seed: int | None = None,
    joint_ids: npt.ArrayLike | None = None,
) -> npt.NDArray[np.float64]:
    """Returns collision-free joint positions that move a body or site to a position and optional wxyz quaternion.

    Only the joints in joint_ids, or every joint, move. The first attempt starts from qpos and later
    attempts start from random positions of those joints, which a seed makes repeatable.
    """
    is_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, frame) >= 0
    frame_type = "site" if is_site else "body"
    position, orientation = goal.position, goal.orientation
    if orientation is None:
        wxyz = [1, 0, 0, 0]
    else:
        wxyz = [orientation.w, orientation.x, orientation.y, orientation.z]
    xyz = [position.x, position.y, position.z]
    target = mink.SE3(np.array([*wxyz, *xyz], dtype=np.float64))

    task = mink.FrameTask(frame, frame_type, 1.0, 0.0 if orientation is None else 1.0)
    task.set_target(target)
    limits = [mink.ConfigurationLimit(model)]
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)

    qpos = np.asarray(qpos, dtype=np.float64)
    joint_ids = np.arange(model.njnt) if joint_ids is None else np.asarray(joint_ids)
    # Hold joints outside joint_ids still, like a mobile manipulator's base
    frozen = [d for d in range(model.nv) if model.dof_jntid[d] not in joint_ids]
    constraints = [mink.DofFreezingTask(model, frozen)] if frozen else []
    lower, upper = joint_limits(model)
    for attempt in range(attempts):
        initial = qpos.copy()
        if attempt > 0:
            qpos_ids = model.jnt_qposadr[joint_ids]
            initial[qpos_ids] = rng.uniform(lower[joint_ids], upper[joint_ids])
        configuration = mink.Configuration(model, initial)
        for _ in range(max_iterations):
            pose = configuration.get_transform_frame_to_world(frame, frame_type)
            if orientation is None:
                error = pose.translation() - target.translation()
            else:
                error = (target.inverse() @ pose).log()
            if np.linalg.norm(error) < tolerance:
                break
            velocity = mink.solve_ik(
                configuration,
                [task],
                0.1,
                "daqp",
                damping=1e-3,
                limits=limits,
                constraints=constraints,
            )
            configuration.integrate_inplace(velocity, 0.1)
        else:
            continue
        if is_collision_free(model, data, configuration.q):
            solution = configuration.q.copy()
            return solution
    raise PlanningError(f"IK found no collision-free solution for {frame}")


def is_collision_free(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_positions: npt.NDArray[np.float64] | ob.State,
) -> bool:
    """Returns whether the joint positions are free of penetrating contacts."""
    data.qpos[:] = cast("ob.RealVectorStateType", joint_positions)[0 : model.nq]
    mujoco.mj_kinematics(model, data)
    mujoco.mj_collision(model, data)
    # Ignore contacts that only touch, like closed gripper fingers
    collision_free = bool(np.all(data.contact.dist[: data.ncon] > -1e-4))
    return collision_free


def plan_path(
    model: mujoco.MjModel,
    start: npt.ArrayLike,
    goal: npt.ArrayLike,
    timeout: float = 1.0,
    seed: int | None = None,
    joint_ids: npt.ArrayLike | None = None,
) -> npt.NDArray[np.float64]:
    """Returns collision-free waypoints of joint positions from start to goal, repeatable with a seed.

    Only the joints in joint_ids, or every joint, move. The others stay at their start positions.
    """
    _require_ompl()
    from ompl import base as ob
    from ompl import geometric as og
    from ompl import util as ou

    joint_ids = np.arange(model.njnt) if joint_ids is None else np.asarray(joint_ids)
    if np.any(model.jnt_type[joint_ids] < int(mujoco.mjtJoint.mjJNT_SLIDE)):
        raise ValueError("Only hinge and slide joints are supported")
    qpos_ids = model.jnt_qposadr[joint_ids]
    lower, upper = (limits[joint_ids] for limits in joint_limits(model))
    start = np.asarray(start, dtype=np.float64)
    goal = np.asarray(goal, dtype=np.float64)
    # Unlimited joints can wind past ±pi, so search a turn either side of their start and goal
    unlimited = ~model.jnt_limited[joint_ids].astype(bool)
    ends = np.stack([start[qpos_ids], goal[qpos_ids]])
    lower = np.where(unlimited, ends.min(axis=0) - np.pi, lower)
    upper = np.where(unlimited, ends.max(axis=0) + np.pi, upper)
    data = mujoco.MjData(model)

    def is_valid(state: ob.State) -> bool:
        joint_positions = start.copy()
        joint_positions[qpos_ids] = cast(ob.RealVectorStateType, state)[0:dimension]
        return is_collision_free(model, data, joint_positions)

    for name, joint_positions in (("start", start), ("goal", goal)):
        if (
            np.any(joint_positions[qpos_ids] < lower)
            or np.any(joint_positions[qpos_ids] > upper)
            or not is_collision_free(model, data, joint_positions)
        ):
            raise PlanningError(
                f"The {name} is in collision or outside the joint limits"
            )

    dimension = len(qpos_ids)
    bounds = ob.RealVectorBounds(dimension)
    bounds.low = lower.tolist()
    bounds.high = upper.tolist()
    space = ob.RealVectorStateSpace(dimension)
    space.setBounds(bounds)
    start_state = cast(ob.RealVectorStateType, space.allocState())
    start_state[0:dimension] = start[qpos_ids].tolist()
    goal_state = cast(ob.RealVectorStateType, space.allocState())
    goal_state[0:dimension] = goal[qpos_ids].tolist()

    if seed is not None:
        # OMPL logs an error when reseeding after its first use, but new planners still use the seed
        log_level = ou.getLogLevel()
        ou.setLogLevel(ou.LogLevel.LOG_NONE)
        ou.RNG.setSeed(seed)
        ou.setLogLevel(log_level)

    setup = og.SimpleSetup(space)
    setup.setStateValidityChecker(is_valid)
    setup.setStartAndGoalStates(start_state, goal_state)
    setup.getSpaceInformation().setStateValidityCheckingResolution(0.001)
    setup.setPlanner(og.RRTConnect(setup.getSpaceInformation()))
    setup.solve(timeout)
    if not setup.haveExactSolutionPath():
        raise PlanningError(f"No path found within {timeout} seconds")
    setup.simplifySolution()
    path = np.tile(start, (len(setup.getSolutionPath().getStates()), 1))
    for row, state in enumerate(setup.getSolutionPath().getStates()):
        path[row, qpos_ids] = cast(ob.RealVectorStateType, state)[0:dimension]
    return path


def time_path(
    path: npt.ArrayLike,
    max_velocity: npt.ArrayLike = 1.0,
    max_acceleration: npt.ArrayLike = 2.0,
    start_time: float = 0.0,
    time_step: float = 0.01,
) -> Trajectory:
    """Returns a trajectory that stops at each waypoint, moving between them with a trapezoidal velocity profile.

    No joint exceeds its maximum velocity or acceleration. Each segment is sampled every time_step seconds,
    so linearly interpolating the trajectory follows the profile.
    """
    path = np.asarray(path, dtype=np.float64)
    states = [path[0]]
    times = [start_time]
    for segment_start, segment_end in itertools.pairwise(path):
        distance = np.abs(segment_end - segment_start)
        if not np.any(distance > 0):
            continue
        # Limits on the progress, which goes from 0 to 1 along the segment
        with np.errstate(divide="ignore"):
            velocity = np.min(max_velocity / distance)
            acceleration = np.min(max_acceleration / distance)
        # The profile is triangular when the segment is too short to reach full velocity
        acceleration_time = min(velocity / acceleration, np.sqrt(1 / acceleration))
        peak_velocity = acceleration * acceleration_time
        duration = acceleration_time + 1 / peak_velocity

        segment_times = np.linspace(
            0, duration, int(np.ceil(duration / time_step)) + 1
        )[1:]
        accelerating = 0.5 * acceleration * segment_times**2
        cruising = 0.5 * peak_velocity * acceleration_time + peak_velocity * (
            segment_times - acceleration_time
        )
        decelerating = 1 - 0.5 * acceleration * (duration - segment_times) ** 2
        progress = np.where(
            segment_times < acceleration_time,
            accelerating,
            np.where(
                segment_times > duration - acceleration_time, decelerating, cruising
            ),
        )
        states.extend(segment_start + progress[:, None] * (segment_end - segment_start))
        times.extend((times[-1] + segment_times).tolist())
    trajectory = Trajectory([JointState(state.tolist()) for state in states], times)
    return trajectory


def sample_path(trajectory: Trajectory, time: float) -> npt.NDArray[np.float64]:
    """Returns joint positions linearly interpolated between waypoints at a time in seconds."""
    path = np.array([state.positions for state in trajectory.states])
    positions = np.array([np.interp(time, trajectory.times, joint) for joint in path.T])
    return positions


def get_frame_path(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    frame: str,
    trajectory: Trajectory,
) -> npt.NDArray[np.float64]:
    """Returns the world positions a body or site passes through along a trajectory from plan_trajectory.

    Joints the trajectory doesn't name stay at their current positions in data.
    """
    names = trajectory.joint_names or []
    qpos_ids = np.array([model.joint(name).qposadr[0] for name in names], dtype=np.intp)
    is_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, frame) >= 0
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    points = []
    for state in trajectory.states:
        scratch.qpos[qpos_ids] = state.positions
        mujoco.mj_kinematics(model, scratch)
        frame_data = scratch.site(frame) if is_site else scratch.body(frame)
        points.append(frame_data.xpos.copy())
    return np.array(points)


def apply_controls(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ctrl: npt.ArrayLike | Trajectory,
    actuator_ids: npt.NDArray[np.intp] | list[int] | None = None,
) -> None:
    """Write control inputs, or a trajectory sampled at the current time, to the robot's actuators.

    A trajectory drives the actuators of the joints it names, or every actuator if it names none.
    """
    if isinstance(ctrl, Trajectory):
        if actuator_ids is None and ctrl.joint_names:
            actuator_ids = get_named_joint_actuators(model, ctrl.joint_names)
        ctrl = sample_path(ctrl, data.time)
    if actuator_ids is None:
        data.ctrl[:] = ctrl
    else:
        data.ctrl[actuator_ids] = ctrl


def plan_trajectory(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    frame: str,
    goal_pose: Pose,
    max_velocity: npt.ArrayLike = 1.0,
    max_acceleration: npt.ArrayLike = 2.0,
    seed: int | None = None,
    robot: str | None = None,
    fixed_joints: Sequence[int] = (),
) -> Trajectory:
    """Plan a collision-free trajectory from the current joint positions to a frame's goal pose.

    With several robots from add_sim_robot, pass the robot's name to move only its joints. Joints in
    fixed_joints stay where they are, like a mobile manipulator's base from get_wheeled_base.
    """
    joint_ids = np.array(
        [j for j in get_robot_joints(model, robot) if j not in fixed_joints],
        dtype=np.intp,
    )
    # Physics can push joints slightly past their limits, which the planner rejects
    start = data.qpos.copy()
    limited = joint_ids[model.jnt_limited[joint_ids].astype(bool)]
    start[model.jnt_qposadr[limited]] = np.clip(
        start[model.jnt_qposadr[limited]], *model.jnt_range[limited].T
    )
    goal = solve_ik(model, start, frame, goal_pose, seed=seed, joint_ids=joint_ids)
    path = plan_path(model, start, goal, seed=seed, joint_ids=joint_ids)
    actuator_ids, qpos_ids = get_joint_actuators(model, robot)
    moving = ~np.isin(model.actuator_trnid[actuator_ids, 0], fixed_joints)
    actuator_ids, qpos_ids = actuator_ids[moving], qpos_ids[moving]
    trajectory = time_path(path[:, qpos_ids], max_velocity, max_acceleration, data.time)
    joints = model.actuator_trnid[actuator_ids, 0]
    trajectory.joint_names = [model.joint(j).name for j in joints]
    return trajectory
