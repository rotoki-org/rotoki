"""Motion planning for MuJoCo robots using mink for IK and OMPL for collision-free paths."""

from typing import cast

import mink
import mujoco
import numpy as np
import numpy.typing as npt
from ompl import base as ob
from ompl import geometric as og

from .message import JointState, Pose, Trajectory
from .simulator import get_joint_actuators, get_joint_positions


class PlanningError(RuntimeError):
    """Raised when no IK solution or collision-free path is found."""


def solve_ik(
    model: mujoco.MjModel,
    qpos: npt.ArrayLike,
    frame: str,
    goal: Pose,
    max_iterations: int = 500,
    tolerance: float = 1e-4,
) -> npt.NDArray[np.float64]:
    """Returns joint positions that move a body or site to a position and optional wxyz quaternion."""
    frame_type = (
        "site"
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, frame) >= 0
        else "body"
    )
    p, o = goal.position, goal.orientation
    target_position = np.array([p.x, p.y, p.z], dtype=np.float64)
    target_rotation = mink.SO3(
        np.array(
            [o.w, o.x, o.y, o.z] if o is not None else [1, 0, 0, 0],
            dtype=np.float64,
        )
    )
    orientation_cost = 0.0 if goal.orientation is None else 1.0

    configuration = mink.Configuration(model, np.asarray(qpos, dtype=np.float64))
    task = mink.FrameTask(
        frame, frame_type, position_cost=1.0, orientation_cost=orientation_cost
    )
    task.set_target(
        mink.SE3.from_rotation_and_translation(target_rotation, target_position)
    )
    limits = [mink.ConfigurationLimit(model)]
    dt = 0.1

    for _ in range(max_iterations):
        pose = configuration.get_transform_frame_to_world(frame, frame_type)
        error = np.linalg.norm(pose.translation() - target_position)
        if goal.orientation is not None:
            error += np.linalg.norm((target_rotation.inverse() @ pose.rotation()).log())
        if error < tolerance:
            return configuration.q.copy()
        velocity = mink.solve_ik(
            configuration, [task], dt, "daqp", damping=1e-3, limits=limits
        )
        configuration.integrate_inplace(velocity, dt)
    raise PlanningError(f"IK did not reach the target for {frame}")


def plan_path(
    model: mujoco.MjModel,
    start: npt.ArrayLike,
    goal: npt.ArrayLike,
    planner: str = "RRTConnect",
    timeout: float = 1.0,
) -> npt.NDArray[np.float64]:
    """Returns collision-free waypoints of joint positions from start to goal."""
    if np.any(model.jnt_type < int(mujoco.mjtJoint.mjJNT_SLIDE)):
        raise ValueError("Only hinge and slide joints are supported")
    lower = np.where(model.jnt_limited, model.jnt_range[:, 0], -np.pi)
    upper = np.where(model.jnt_limited, model.jnt_range[:, 1], np.pi)
    data = mujoco.MjData(model)

    def is_valid(q: npt.NDArray[np.float64]) -> bool:
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        # Ignore contacts that only touch, like closed gripper fingers
        return bool(np.all(data.contact.dist[: data.ncon] > -1e-4))

    start = np.asarray(start, dtype=np.float64)
    goal = np.asarray(goal, dtype=np.float64)
    for name, q in (("start", start), ("goal", goal)):
        if np.any(q < lower) or np.any(q > upper) or not is_valid(q):
            raise PlanningError(
                f"The {name} is in collision or outside the joint limits"
            )

    space = ob.RealVectorStateSpace(model.nq)
    bounds = ob.RealVectorBounds(model.nq)
    for i in range(model.nq):
        bounds.setLow(i, float(lower[i]))
        bounds.setHigh(i, float(upper[i]))
    space.setBounds(bounds)

    setup = og.SimpleSetup(space)
    setup.setStateValidityChecker(
        lambda state: is_valid(
            np.array(cast(ob.RealVectorStateType, state)[0 : model.nq])
        )
    )
    start_state = cast(ob.RealVectorStateType, space.allocState())
    start_state[0 : model.nq] = start.tolist()
    goal_state = cast(ob.RealVectorStateType, space.allocState())
    goal_state[0 : model.nq] = goal.tolist()
    setup.setStartAndGoalStates(start_state, goal_state)
    setup.getSpaceInformation().setStateValidityCheckingResolution(0.001)
    setup.setPlanner(getattr(og, planner)(setup.getSpaceInformation()))

    setup.solve(timeout)
    if not setup.haveExactSolutionPath():
        raise PlanningError(f"{planner} found no path within {timeout} seconds")
    setup.simplifySolution()

    path = setup.getSolutionPath()
    return np.array(
        [
            cast(ob.RealVectorStateType, path.getState(i))[0 : model.nq]
            for i in range(path.getStateCount())
        ]
    )


def time_path(path: npt.ArrayLike, max_velocity: npt.ArrayLike = 1.0) -> Trajectory:
    """Returns a trajectory that times each waypoint so no joint exceeds its maximum velocity."""
    path = np.asarray(path, dtype=np.float64)
    segment_times = np.max(np.abs(np.diff(path, axis=0)) / max_velocity, axis=1)
    times = np.concatenate([[0.0], np.cumsum(segment_times)])
    return Trajectory([JointState(q.tolist()) for q in path], times.tolist())


def sample_path(trajectory: Trajectory, time: float) -> npt.NDArray[np.float64]:
    """Returns joint positions linearly interpolated between waypoints at a time in seconds."""
    path = np.array([state.positions for state in trajectory.states])
    times = trajectory.times
    return np.array([np.interp(time, times, path[:, j]) for j in range(path.shape[1])])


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
) -> Trajectory:
    """Plan a collision-free trajectory from the current joint positions to a frame's goal pose."""
    joint_positions = get_joint_positions(data)

    # Physics can push joints slightly past their limits, which the planner rejects
    limited = model.jnt_limited.astype(bool)
    qpos_limited = model.jnt_qposadr[limited]
    joint_positions[qpos_limited] = np.clip(
        joint_positions[qpos_limited], *model.jnt_range[limited].T
    )

    goal_state = solve_ik(model, joint_positions, frame, goal_pose)
    path = plan_path(model, joint_positions, goal_state)
    actuator_ids, qpos_ids = get_joint_actuators(model)
    trajectory = time_path(path[:, qpos_ids], max_velocity)
    trajectory.actuator_ids = actuator_ids.tolist()
    return trajectory
