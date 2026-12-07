"""Simulation utilities for MuJoCo robots."""

import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence

import mujoco
import numpy as np
import numpy.typing as npt
import viser
from mjviser import Viewer

from .loader import RobotSource, load_mjcf_spec
from .message import Orientation, Trajectory
from .viewer import add_camera, set_banner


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
    else:
        robot = robot.copy()  # Leave the caller's spec as it was
    # Attaching keeps the world's options, so take them from the first robot, and give them to
    # the rest so MuJoCo doesn't warn about each option they differ in
    if not sim.frames:
        sim.option = robot.option
    else:
        robot.option = sim.option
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
    mass: float | None = None,
) -> None:
    """Add a box at a position, with size as half extents along x, y, and z, fixed as an obstacle or free to move with a mass in kg."""
    parent = sim.worldbody
    if mass is not None:
        parent = sim.worldbody.add_body(
            name=name, pos=np.asarray(position, dtype=np.float64).tolist()
        )
        parent.add_freejoint(name=name)
        position = (0.0, 0.0, 0.0)
    parent.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=np.asarray(position, dtype=np.float64).tolist(),
        size=np.asarray(size, dtype=np.float64).tolist(),
        rgba=np.asarray(rgba, dtype=np.float64).tolist(),
        **({} if mass is None else {"mass": mass}),
    )


def _place_free_joints(
    sim: mujoco.MjSpec,
    model: mujoco.MjModel,
    robot: str,
    key_qpos: npt.NDArray[np.float64],
    qpos: npt.NDArray[np.float64],
) -> None:
    """Move a robot's floating base poses from its keyframe into the world, by the frame add_sim_robot placed it at.

    A keyframe gives a free joint's pose in the robot's own file, which attaching it doesn't move.
    """
    frame = next((f for f in sim.frames if f.name == robot), None)
    if frame is None:
        return
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, frame.quat)
    for joint in range(model.njnt):
        body = model.body(model.jnt_bodyid[joint]).name
        if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE or not body.startswith(
            f"{robot}/"
        ):
            continue
        adr = model.jnt_qposadr[joint]
        qpos[adr : adr + 3] = (
            frame.pos + rotation.reshape(3, 3) @ key_qpos[adr : adr + 3]
        )
        mujoco.mju_mulQuat(
            qpos[adr + 3 : adr + 7], frame.quat, key_qpos[adr + 3 : adr + 7]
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
        for robot, key in first_keys.items():
            qpos += model.key_qpos[key] - model.qpos0
            ctrl += model.key_ctrl[key]
            _place_free_joints(sim, model, robot, model.key_qpos[key], qpos)
        for key in list(sim.keys):
            sim.delete(key)
        sim.add_key(name="home", qpos=qpos.tolist(), ctrl=ctrl.tolist())
        model = sim.compile()
    data = mujoco.MjData(model)
    if model.nkey > 0:
        reset_keyframe(model, data)
    mujoco.mj_forward(model, data)
    return model, data


_RENDERER_LOCK = threading.Lock()


def add_sim_camera(
    server: viser.ViserServer,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera: str,
    width: int = 320,
    height: int = 240,
    period: float = 0.1,
) -> viser.GuiImageHandle:
    """Add a panel showing what one of the sim's cameras sees, rendered by MuJoCo every period seconds.

    Raises RuntimeError if MuJoCo can't render, like on a machine without a display unless MUJOCO_GL=egl is set.
    """
    camera_id = model.camera(
        camera
    ).id  # Fails now on a wrong name, not later in the thread
    panel = add_camera(server, camera, np.zeros((height, width, 3), dtype=np.uint8))
    started: queue.Queue[Exception | None] = queue.Queue()
    threading.Thread(
        target=_render_sim_camera,
        args=(model, data, camera_id, panel, width, height, period, started),
        daemon=True,
    ).start()
    if (error := started.get()) is not None:
        panel.remove()
        raise RuntimeError(
            f"MuJoCo can't render the {camera} camera: {error}. Without a display, try setting MUJOCO_GL=egl"
        ) from error
    return panel


def _render_sim_camera(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera_id: int,
    panel: viser.GuiImageHandle,
    width: int,
    height: int,
    period: float,
    started: "queue.Queue[Exception | None]",
) -> None:
    # The renderer's OpenGL context only works on the thread that made it, and making two at once can crash
    try:
        with _RENDERER_LOCK:
            renderer = mujoco.Renderer(model, height, width)
    # MuJoCo fails without an OpenGL context, and a missing OpenGL library fails to load
    except (mujoco.FatalError, RuntimeError, ImportError, OSError) as error:
        started.put(error)
        return
    started.put(None)
    # Drawing a scene uses the data's scratch memory, which the sim's own thread is stepping with,
    # so draw from a copy of where everything is instead, posed on this thread
    snapshot = mujoco.MjData(model)
    while True:
        snapshot.qpos[:] = data.qpos
        snapshot.mocap_pos[:] = data.mocap_pos
        snapshot.mocap_quat[:] = data.mocap_quat
        mujoco.mj_fwdPosition(model, snapshot)
        renderer.update_scene(snapshot, camera=camera_id)
        panel.image = renderer.render()
        time.sleep(period)


class Playback:
    """The simulation's recent poses, to show it at a time that keeps pace with the clock."""

    def __init__(
        self, model: mujoco.MjModel, delay: float = 2 / 60, history: float = 0.5
    ) -> None:
        self.model, self.delay = model, delay
        self.shown = mujoco.MjData(model)
        # Each step's time, when it was taken, and the pose it stepped to
        self._poses: deque[tuple[float, float, npt.NDArray[np.float64]]] = deque(
            maxlen=max(int(history / model.opt.timestep), 2)
        )
        self._time: float | None = None  # The time shown
        self._clock = 0.0  # When it was shown

    def record(self, data: mujoco.MjData) -> None:
        """Keep the pose the simulation stepped to, after each step."""
        if self._poses and data.time < self._poses[-1][0]:
            self._poses.clear()  # Reset
            self._time = None
        self._poses.append((data.time, time.perf_counter(), data.qpos.copy()))

    def show(self, data: mujoco.MjData) -> mujoco.MjData:
        """The simulation a delay ago, at a time that has kept pace with the clock since the last frame shown."""
        now = time.perf_counter()
        if len(self._poses) < 2:
            return data
        (first, first_clock, _), (latest, latest_clock, _) = (
            self._poses[0],
            self._poses[-1],
        )
        target = latest - self.delay
        if self._time is None or abs(target - self._time) > 4 * self.delay:
            self._time = target  # Starting, or far off after a pause or a stall: jump
        else:
            # Simulated seconds a second, over the poses kept, as the viewer runs it
            rate = (latest - first) / max(latest_clock - first_clock, 1e-6)
            # Keep pace with the clock, and draw gently back to the delay behind
            self._time += rate * (now - self._clock)
            self._time += 0.1 * (target - self._time)
        self._clock = now
        self._time = float(np.clip(self._time, first, latest))
        self._pose_at(self._time)
        self.shown.mocap_pos[:] = data.mocap_pos
        self.shown.mocap_quat[:] = data.mocap_quat
        self.shown.time = self._time
        mujoco.mj_kinematics(self.model, self.shown)
        return self.shown

    def _pose_at(self, at: float) -> None:
        """Set the shown pose to the recorded poses interpolated at a time."""
        times = [t for t, _, _ in self._poses]
        after = min(int(np.searchsorted(times, at)), len(times) - 1)
        before = max(after - 1, 0)
        (start, _, first), (end, _, second) = self._poses[before], self._poses[after]
        fraction = 0.0 if end <= start else (at - start) / (end - start)
        velocity = np.zeros(self.model.nv)
        mujoco.mj_differentiatePos(self.model, velocity, 1.0, first, second)
        self.shown.qpos[:] = first
        mujoco.mj_integratePos(self.model, self.shown.qpos, velocity, fraction)


def run_sim(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    controller: Callable[[mujoco.MjData], None]
    | Trajectory
    | Sequence[Trajectory]
    | None = None,
    server: viser.ViserServer | None = None,
    on_render: Callable[[mujoco.MjData], None] | None = None,
    smooth: bool = False,
) -> viser.ViserServer:
    """Simulate a world's robots in a viser web viewer until interrupted with Ctrl+C, following trajectories or calling a controller each step."""
    from .planning import apply_controls  # planning imports this module

    server = server if server is not None else viser.ViserServer()
    set_banner(server, "Simulator")
    if isinstance(controller, Trajectory):
        controller = [controller]

    def step(model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if isinstance(controller, Sequence):
            for trajectory in controller:
                apply_controls(model, data, trajectory)
        elif controller is not None:
            controller(data)
        mujoco.mj_step(model, data)
        if playback is not None:
            playback.record(data)

    playback = Playback(model) if smooth else None

    def render(scene) -> None:
        shown = data if playback is None else playback.show(data)
        if on_render is None:
            scene.update_from_mjdata(shown)
            return
        # Send the robots and what on_render shows, such as a camera, in one batch, so the browser shows them in
        # the same frame
        with server.atomic():
            scene.update_from_mjdata(shown)
            on_render(shown)
        server.flush()

    Viewer(model, data, step_fn=step, render_fn=render, server=server).run()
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


def get_named_joint_actuators(
    model: mujoco.MjModel, joint_names: Sequence[str]
) -> npt.NDArray[np.intp]:
    """Return the id of the actuator that drives each named hinge or slide joint, in the same order."""
    actuator_ids, _ = get_joint_actuators(model)
    by_joint = {int(model.actuator_trnid[i, 0]): int(i) for i in actuator_ids}
    joint_ids = [model.joint(name).id for name in joint_names]
    if missing := [n for n, j in zip(joint_names, joint_ids) if j not in by_joint]:
        raise ValueError(f"No actuator drives the joints {missing}")
    return np.array([by_joint[j] for j in joint_ids], dtype=np.intp)
