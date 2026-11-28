"""Simulation utilities for MuJoCo robots."""

from collections.abc import Callable

import mujoco
import numpy as np
import numpy.typing as npt
import viser
from mjviser import Viewer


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


def simulate_robot(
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
        if model.actuator_trntype[i] == int(mujoco.mjtTrn.mjTRN_JOINT)
        and model.jnt_type[model.actuator_trnid[i, 0]]
        in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    ]
    qpos_ids = model.jnt_qposadr[model.actuator_trnid[actuator_ids, 0]]
    return np.array(actuator_ids, dtype=np.intp), qpos_ids.astype(np.intp)
