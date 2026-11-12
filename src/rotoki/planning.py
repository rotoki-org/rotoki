"""Motion planning for MuJoCo robots using mink for IK and OMPL for collision-free paths."""

import itertools
from functools import partial
from typing import cast

import mink
import mujoco
import numpy as np
import numpy.typing as npt
from ompl import base as ob
from ompl import geometric as og
from ompl import util as ou

from .message import JointState, Pose, Trajectory
from .simulator import get_joint_actuators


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
) -> npt.NDArray[np.float64]:
    """Returns collision-free joint positions that move a body or site to a position and optional wxyz quaternion.

    The first attempt starts from qpos and later attempts start from random joint positions,
    which a seed makes repeatable.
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

    for attempt in range(attempts):
        initial = qpos if attempt == 0 else rng.uniform(*joint_limits(model))
        configuration = mink.Configuration(model, np.asarray(initial, dtype=np.float64))
        for _ in range(max_iterations):
            pose = configuration.get_transform_frame_to_world(frame, frame_type)
            if orientation is None:
                error = pose.translation() - target.translation()
            else:
                error = (target.inverse() @ pose).log()
            if np.linalg.norm(error) < tolerance:
                break
            velocity = mink.solve_ik(
                configuration, [task], 0.1, "daqp", damping=1e-3, limits=limits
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
    data.qpos[:] = cast(ob.RealVectorStateType, joint_positions)[0 : model.nq]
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
) -> npt.NDArray[np.float64]:
    """Returns collision-free waypoints of joint positions from start to goal, repeatable with a seed."""
    if np.any(model.jnt_type < int(mujoco.mjtJoint.mjJNT_SLIDE)):
        raise ValueError("Only hinge and slide joints are supported")
    lower, upper = joint_limits(model)
    start = np.asarray(start, dtype=np.float64)
    goal = np.asarray(goal, dtype=np.float64)
    data = mujoco.MjData(model)
    for name, joint_positions in (("start", start), ("goal", goal)):
        if (
            np.any(joint_positions < lower)
            or np.any(joint_positions > upper)
            or not is_collision_free(model, data, joint_positions)
        ):
            raise PlanningError(
                f"The {name} is in collision or outside the joint limits"
            )

    bounds = ob.RealVectorBounds(model.nq)
    bounds.low = lower.tolist()
    bounds.high = upper.tolist()
    space = ob.RealVectorStateSpace(model.nq)
    space.setBounds(bounds)
    start_state = cast(ob.RealVectorStateType, space.allocState())
    start_state[0 : model.nq] = start.tolist()
    goal_state = cast(ob.RealVectorStateType, space.allocState())
    goal_state[0 : model.nq] = goal.tolist()

    if seed is not None:
        # OMPL logs an error when reseeding after its first use, but new planners still use the seed
        log_level = ou.getLogLevel()
        ou.setLogLevel(ou.LogLevel.LOG_NONE)
        ou.RNG.setSeed(seed)
        ou.setLogLevel(log_level)

    setup = og.SimpleSetup(space)
    setup.setStateValidityChecker(partial(is_collision_free, model, data))
    setup.setStartAndGoalStates(start_state, goal_state)
    setup.getSpaceInformation().setStateValidityCheckingResolution(0.001)
    setup.setPlanner(og.RRTConnect(setup.getSpaceInformation()))
    setup.solve(timeout)
    if not setup.haveExactSolutionPath():
        raise PlanningError(f"No path found within {timeout} seconds")
    setup.simplifySolution()
    states = setup.getSolutionPath().getStates()
    path = np.array(
        [cast(ob.RealVectorStateType, state)[0 : model.nq] for state in states]
    )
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


def apply_controls(
    data: mujoco.MjData,
    ctrl: npt.ArrayLike | Trajectory,
    actuator_ids: npt.NDArray[np.intp] | list[int] | None = None,
) -> None:
    """Write control inputs, or a trajectory sampled at the current time, to the robot's actuators."""
    if isinstance(ctrl, Trajectory):
        if actuator_ids is None:
            actuator_ids = ctrl.actuator_ids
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
) -> Trajectory:
    """Plan a collision-free trajectory from the current joint positions to a frame's goal pose."""
    # Physics can push joints slightly past their limits, which the planner rejects
    start = np.clip(data.qpos, *joint_limits(model))
    goal = solve_ik(model, start, frame, goal_pose, seed=seed)
    path = plan_path(model, start, goal, seed=seed)
    actuator_ids, qpos_ids = get_joint_actuators(model)
    trajectory = time_path(path[:, qpos_ids], max_velocity, max_acceleration, data.time)
    trajectory.actuator_ids = actuator_ids.tolist()
    return trajectory
