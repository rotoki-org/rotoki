"""Simulation utilities for MuJoCo robots."""

from collections.abc import Callable, Sequence

import mujoco
import numpy as np
import numpy.typing as npt
import viser
from mjviser import Viewer

from .loader import RobotSource, load_mjcf_spec
from .message import Orientation, Trajectory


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


def open_sim() -> mujoco.MjSpec:
    """Start an editable MuJoCo world with a floor and light to add robots to with add_sim_robot."""
    sim = mujoco.MjSpec()
    sim.worldbody.add_light(
        pos=[0, 0, 3], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    )
    sim.worldbody.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05]
    )
    return sim


def add_sim_robot(
    sim: mujoco.MjSpec,
    robot: str | mujoco.MjSpec,
    name: str,
    position: npt.ArrayLike = (0.0, 0.0, 0.0),
    orientation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    source: RobotSource = "menagerie",
) -> None:
    """Add a robot by name from a source, or from load_mjcf_spec, at a position and roll, pitch, yaw orientation in radians, prefixing its element names with name."""
    if isinstance(robot, str):
        robot = load_mjcf_spec(robot, source=source)
    if not sim.frames:
        # Attaching keeps the world's options, so take them from the first robot
        sim.option = robot.option
    frame = sim.worldbody.add_frame(
        name=name,
        pos=np.asarray(position, dtype=np.float64).tolist(),
        quat=Orientation.from_rpy(*orientation).to_array().tolist(),
    )
    sim.attach(robot, prefix=f"{name}/", frame=frame)


def add_sim_box(
    sim: mujoco.MjSpec,
    name: str,
    position: npt.ArrayLike,
    size: npt.ArrayLike,
    rgba: npt.ArrayLike = (0.6, 0.6, 0.6, 1.0),
) -> None:
    """Add a fixed box obstacle at a position, with size as half extents along x, y, and z."""
    sim.worldbody.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=np.asarray(position, dtype=np.float64).tolist(),
        size=np.asarray(size, dtype=np.float64).tolist(),
        rgba=np.asarray(rgba, dtype=np.float64).tolist(),
    )


def build_sim(sim: mujoco.MjSpec) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile a world into a model and data with each robot at its first keyframe if it has one."""
    model = sim.compile()
    first_keys = {}
    for key in range(model.nkey):
        first_keys.setdefault(model.key(key).name.split("/")[0], key)
    if first_keys:
        qpos = model.qpos0.copy()
        ctrl = np.zeros(model.nu)
        for key in first_keys.values():
            qpos += model.key_qpos[key] - model.qpos0
            ctrl += model.key_ctrl[key]
        for key in list(sim.keys):
            sim.delete(key)
        sim.add_key(name="home", qpos=qpos.tolist(), ctrl=ctrl.tolist())
        model = sim.compile()
    data = mujoco.MjData(model)
    if model.nkey > 0:
        reset_keyframe(model, data)
    mujoco.mj_forward(model, data)
    return model, data


def run_sim(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    controller: Callable[[mujoco.MjData], None]
    | Trajectory
    | Sequence[Trajectory]
    | None = None,
    server: viser.ViserServer | None = None,
) -> viser.ViserServer:
    """Simulate a world's robots in a viser web viewer until interrupted with Ctrl+C, following trajectories or calling a controller each step."""
    from .planning import apply_controls  # planning imports this module

    server = server if server is not None else viser.ViserServer()
    if isinstance(controller, Trajectory):
        controller = [controller]

    def step(model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if isinstance(controller, Sequence):
            for trajectory in controller:
                apply_controls(data, trajectory)
        elif controller is not None:
            controller(data)
        mujoco.mj_step(model, data)

    Viewer(model, data, step_fn=step, server=server).run()
    return server


def get_actuator_ids(model: mujoco.MjModel, names: list[str]) -> npt.NDArray[np.intp]:
    """Resolve actuator names to ids once so they can be reused by apply_controls."""
    return np.array([model.actuator(name).id for name in names], dtype=np.intp)


def get_robot_joints(model: mujoco.MjModel, robot: str | None = None) -> list[int]:
    """Return ids of a robot's joints, named robot/... by add_sim_robot, or of every joint."""
    joints = [
        i
        for i in range(model.njnt)
        if robot is None or model.joint(i).name.startswith(f"{robot}/")
    ]
    if robot is not None and not joints:
        raise ValueError(f"No joints found for robot {robot!r}")
    return joints


def get_joint_actuators(
    model: mujoco.MjModel, robot: str | None = None
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Return ids of actuators that drive a single hinge or slide joint of a robot, or of any robot, and that joint's qpos index."""
    joints = set(get_robot_joints(model, robot))
    actuator_ids = [
        i
        for i in range(model.nu)
        if model.actuator_trntype[i] == int(mujoco.mjtTrn.mjTRN_JOINT)
        and model.actuator_trnid[i, 0] in joints
        and model.jnt_type[model.actuator_trnid[i, 0]]
        in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    ]
    qpos_ids = model.jnt_qposadr[model.actuator_trnid[actuator_ids, 0]]
    return np.array(actuator_ids, dtype=np.intp), qpos_ids.astype(np.intp)
