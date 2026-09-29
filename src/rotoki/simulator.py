"""Simulation utilities for MuJoCo robots."""

from collections.abc import Callable

import mujoco
import mujoco_menagerie as mm
import numpy as np
import numpy.typing as npt
import viser
from mjviser import Viewer

from .message import Pose, Trajectory
from .planning import plan_path, sample_path, solve_ik, time_path


def get_robot_names() -> list[str]:
    return mm.names()


def load_robot(
    robot_name: str | None = None, xml_path: str | None = None
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load a robot from either the MuJoCo Menagerie or a custom XML file."""
    if (robot_name is None) == (xml_path is None):
        raise ValueError("Provide exactly one of robot_name or xml_path")
    if robot_name is not None:
        model = mm.load(robot_name)
    elif xml_path is not None:
        model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    reset_keyframe(model, data)
    return model, data


def get_joint_positions(data: mujoco.MjData) -> npt.NDArray[np.float64]:
    return data.qpos.copy()


def get_ee_pose(
    model: mujoco.MjModel, data: mujoco.MjData, body_name: str
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the position and orientation (quaternion) of the end-effector."""
    body_id = model.body(body_name).id
    position = data.xpos[body_id].copy()
    orientation = data.xquat[body_id].copy()
    return position, orientation


def reset_keyframe(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Reset the robot to the state defined in the first keyframe."""
    mujoco.mj_resetDataKeyframe(model, data, 0)


def view_simulation(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    controller: Callable[[mujoco.MjData], None] | None = None,
    server: viser.ViserServer | None = None,
) -> viser.ViserServer:
    """Simulate and control a robot in a viser web viewer until interrupted with Ctrl+C."""
    server = server if server is not None else viser.ViserServer()

    def step(model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if controller is not None:
            controller(data)
        mujoco.mj_step(model, data)

    Viewer(model, data, step_fn=step, server=server).run()
    return server


def get_actuator_ids(model: mujoco.MjModel, names: list[str]) -> npt.NDArray[np.intp]:
    """Resolve actuator names to ids once so they can be reused by apply_controls."""
    return np.array([model.actuator(name).id for name in names], dtype=np.intp)


def get_joint_actuators(
    model: mujoco.MjModel,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Return ids of actuators that drive a single hinge or slide joint and that joint's qpos index."""
    actuator_ids = [
        i
        for i in range(model.nu)
        if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
        and model.jnt_type[model.actuator_trnid[i, 0]]
        in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
    ]
    qpos_ids = model.jnt_qposadr[model.actuator_trnid[actuator_ids, 0]]
    return np.array(actuator_ids, dtype=np.intp), qpos_ids.astype(np.intp)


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
