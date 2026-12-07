import time
from unittest.mock import ANY, MagicMock, patch

import mujoco
import numpy as np
import pytest

from rotoki.message import JointState, Orientation, Trajectory
from rotoki.simulator import (
    Playback,
    add_sim_box,
    add_sim_camera,
    add_sim_robot,
    build_sim,
    get_joint_actuators,
    get_robot_joints,
    open_sim,
    run_sim,
)

XML = """
<mujoco>
  <worldbody>
    <body>
      <joint name="j0" type="hinge"/>
      <geom size="0.1"/>
      <body>
        <joint name="j1" type="hinge"/>
        <geom size="0.1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="a0" joint="j0"/>
    <motor name="a1" joint="j1"/>
  </actuator>
</mujoco>
"""


def test_run_sim():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    server = MagicMock()

    def controller(data):
        data.ctrl[:] = [1.0, -1.0]

    with patch("rotoki.simulator.Viewer") as mock_viewer:
        result = run_sim(model, data, controller=controller, server=server)

    mock_viewer.assert_called_once_with(
        model, data, step_fn=ANY, render_fn=ANY, server=server
    )
    mock_viewer.return_value.run.assert_called_once_with()
    assert result is server
    theme = server.gui.configure_theme.call_args.kwargs
    assert theme["titlebar_content"]["image"]["image_alt"] == "Simulator"

    step_fn = mock_viewer.call_args.kwargs["step_fn"]
    step_fn(model, data)

    np.testing.assert_array_equal(data.ctrl, [1.0, -1.0])
    assert data.time == model.opt.timestep


def test_run_sim_calls_on_render_after_the_robots_move():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    calls = []
    scene = MagicMock()
    scene.update_from_mjdata.side_effect = lambda _: calls.append("robots")

    with patch("rotoki.simulator.Viewer") as mock_viewer:
        run_sim(
            model, data, server=MagicMock(), on_render=lambda _: calls.append("camera")
        )

    mock_viewer.call_args.kwargs["render_fn"](scene)

    scene.update_from_mjdata.assert_called_once_with(data)
    assert calls == ["robots", "camera"]


FREE = """
<mujoco>
  <option timestep="0.001"/>
  <worldbody>
    <body><freejoint/><geom size="0.1"/></body>
  </worldbody>
</mujoco>
"""


def test_playback_shows_the_robot_a_delay_behind_at_the_clock_s_pace():
    model = mujoco.MjModel.from_xml_string(FREE)
    data = mujoco.MjData(model)
    model.opt.gravity[:] = 0
    data.qvel[0] = 1.0  # 1 m/s along x
    clock = [0.0]
    playback = Playback(model, delay=0.02)
    shown_x, shown_times = [], []
    with patch("rotoki.simulator.time.perf_counter", lambda: clock[0]):
        # Frames 16.7 ms apart, each after a whole number of steps, more one frame and fewer the next
        for frame in range(120):
            steps = 14 if frame % 2 else 19
            for _ in range(steps):
                mujoco.mj_step(model, data)
                clock[0] += 0.001
                playback.record(data)
            clock[0] += 1 / 60 - steps * 0.001
            shown = playback.show(data)
            shown_x.append(shown.xpos[1, 0])
            shown_times.append(shown.time)
    # Once settled, it moves the same each frame though the simulation doesn't, and stays the delay behind
    moved = np.diff(shown_x[60:])
    assert np.ptp(moved) < 0.1 * moved.mean()
    assert data.time - shown_times[-1] == pytest.approx(0.02, abs=0.01)
    # Its pose is the simulation's at the time it shows
    assert shown_x[-1] == pytest.approx(shown_times[-1], abs=1e-6)


def test_playback_jumps_after_a_reset():
    model = mujoco.MjModel.from_xml_string(FREE)
    data = mujoco.MjData(model)
    playback = Playback(model)
    for _ in range(100):
        mujoco.mj_step(model, data)
        playback.record(data)
    playback.show(data)
    mujoco.mj_resetData(model, data)
    for _ in range(50):
        mujoco.mj_step(model, data)
        playback.record(data)
    assert playback.show(data).time <= data.time


def test_get_joint_actuators():
    model = mujoco.MjModel.from_xml_string(
        """
<mujoco>
  <worldbody>
    <body>
      <freejoint/>
      <geom size="0.1"/>
      <body>
        <joint name="j0" type="hinge"/>
        <geom size="0.1"/>
        <site name="s"/>
      </body>
      <body>
        <joint name="j1" type="slide"/>
        <geom size="0.1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a0" joint="j1"/>
    <motor name="a1" site="s"/>
    <position name="a2" joint="j0"/>
  </actuator>
</mujoco>
"""
    )

    actuator_ids, qpos_ids = get_joint_actuators(model)

    np.testing.assert_array_equal(actuator_ids, [0, 2])
    np.testing.assert_array_equal(qpos_ids, [8, 7])


ARM = """
<mujoco>
  <option timestep="0.005"/>
  <worldbody>
    <body name="link" pos="0 0 0.5">
      <joint name="j" type="hinge" axis="0 0 1"/>
      <geom type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
  <actuator>
    <position name="a" joint="j"/>
  </actuator>
  <keyframe>
    <key name="home" qpos="0.5" ctrl="0.5"/>
    <key name="other" qpos="1.0" ctrl="1.0"/>
  </keyframe>
</mujoco>
"""


def test_build_sim_with_two_robots():
    sim = open_sim()
    add_sim_robot(sim, mujoco.MjSpec.from_string(ARM), "left")
    add_sim_robot(
        sim,
        mujoco.MjSpec.from_string(ARM.replace('"0.5"', '"0.25"')),
        "right",
        (2, 0, 0),
        (0, 0, np.pi),
    )

    model, data = build_sim(sim)

    # The first robot's options are kept
    assert model.opt.timestep == 0.005
    # Element names are prefixed and robots are placed at their frames
    np.testing.assert_allclose(data.body("right/link").xpos, [2, 0, 0.5])
    # The half turn adds to the right robot's 0.25 rad joint angle
    angle = np.pi + 0.25
    expected = [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]
    np.testing.assert_allclose(data.body("right/link").xquat, expected, atol=1e-6)
    # Each robot's first keyframe is combined into one
    assert [model.key(i).name for i in range(model.nkey)] == ["home"]
    np.testing.assert_allclose(data.qpos, [0.5, 0.25])
    np.testing.assert_allclose(data.ctrl, [0.5, 0.25])


def test_build_sim_without_keyframes():
    sim = open_sim()
    add_sim_robot(
        sim, mujoco.MjSpec.from_string(ARM.split("<keyframe>")[0] + "</mujoco>"), "arm"
    )

    model, data = build_sim(sim)

    assert model.nkey == 0
    np.testing.assert_array_equal(data.qpos, [0])


def test_get_joint_actuators_for_robot():
    sim = open_sim()
    add_sim_robot(sim, mujoco.MjSpec.from_string(ARM), "left")
    add_sim_robot(sim, mujoco.MjSpec.from_string(ARM), "right", (2, 0, 0))
    model, _ = build_sim(sim)

    actuator_ids, qpos_ids = get_joint_actuators(model, "right")

    np.testing.assert_array_equal(actuator_ids, [1])
    np.testing.assert_array_equal(qpos_ids, [1])


def test_run_sim_follows_trajectory():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    trajectory = Trajectory([JointState([0.5]), JointState([1.5])], [0.0, 1.0], ["j1"])

    with patch("rotoki.simulator.Viewer") as mock_viewer:
        run_sim(model, data, trajectory, server=MagicMock())

    data.time = 0.5
    mock_viewer.call_args.kwargs["step_fn"](model, data)

    # Only the trajectory's actuator is driven, sampled at the current time
    np.testing.assert_array_equal(data.ctrl, [0.0, 1.0])


def test_add_sim_robot_by_name():
    sim = open_sim()
    spec = mujoco.MjSpec.from_string(ARM)

    with patch("rotoki.simulator.load_mjcf_spec", return_value=spec) as mock_load:
        add_sim_robot(sim, "arm_name", "arm", source="robot_descriptions")

    mock_load.assert_called_once_with("arm_name", source="robot_descriptions")
    model, _ = build_sim(sim)
    assert model.body("arm/link") is not None


def test_run_sim_follows_trajectories():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    first = Trajectory([JointState([0.5]), JointState([1.5])], [0.0, 1.0], ["j0"])
    second = Trajectory([JointState([-1.0]), JointState([-3.0])], [0.0, 1.0], ["j1"])

    with patch("rotoki.simulator.Viewer") as mock_viewer:
        run_sim(model, data, [first, second], server=MagicMock())

    data.time = 0.5
    mock_viewer.call_args.kwargs["step_fn"](model, data)

    # Each trajectory drives its own actuator
    np.testing.assert_array_equal(data.ctrl, [1.0, -2.0])


def test_get_robot_joints_unknown_robot():
    sim = open_sim()
    add_sim_robot(sim, mujoco.MjSpec.from_string(ARM), "left")
    model, _ = build_sim(sim)

    with pytest.raises(ValueError, match="'right'"):
        get_robot_joints(model, "right")


def test_add_sim_box_fixed_and_movable():
    sim = mujoco.MjSpec()
    add_sim_box(sim, "table", (0, 0, 0.5), (0.5, 0.5, 0.5))
    add_sim_box(sim, "cube", (0, 0, 1.1), (0.05, 0.05, 0.05), mass=0.2)
    model = sim.compile()
    data = mujoco.MjData(model)

    assert model.geom("table").bodyid == 0  # Fixed to the world
    assert model.nq == 7 and model.body("cube").mass == pytest.approx(0.2)
    for _ in range(500):
        mujoco.mj_step(model, data)
    # The cube falls onto the table and rests there
    np.testing.assert_allclose(data.body("cube").xpos, [0, 0, 1.05], atol=2e-3)


CAMERA_SCENE = """
<mujoco>
  <worldbody>
    <light pos="0 0 3"/>
    <geom type="box" size="1 1 0.1" rgba="1 0 0 1"/>
    <camera name="top" pos="0 0 2"/>
  </worldbody>
</mujoco>
"""


def wait_for_image(panel: MagicMock) -> np.ndarray:
    for _ in range(500):  # Wait for the thread's first render
        if isinstance(panel.image, np.ndarray):
            return panel.image
        time.sleep(0.01)
    raise AssertionError("The camera thread never rendered an image")


def test_add_sim_camera_updates_panel():
    model = mujoco.MjModel.from_xml_string(CAMERA_SCENE)
    data = mujoco.MjData(model)
    server = MagicMock()
    frame = np.full((24, 32, 3), 7, dtype=np.uint8)

    # A stand-in renderer, so this runs without OpenGL
    with patch("rotoki.simulator.mujoco.Renderer") as renderer:
        renderer.return_value.render.return_value = frame
        add_sim_camera(server, model, data, "top", width=32, height=24, period=0.01)
        image = wait_for_image(server.gui.add_image.return_value)

    assert server.gui.add_image.call_args.kwargs["label"] == "top"
    renderer.assert_called_once_with(model, 24, 32)
    # It draws a copy of the sim's state, never the data the sim is stepping
    drawn = renderer.return_value.update_scene.call_args.args[0]
    assert drawn is not data
    assert renderer.return_value.update_scene.call_args.kwargs == {"camera": 0}
    assert image is frame


def test_add_sim_camera_reports_when_it_cant_render():
    model = mujoco.MjModel.from_xml_string(CAMERA_SCENE)
    server = MagicMock()

    with (
        patch(
            "rotoki.simulator.mujoco.Renderer",
            side_effect=mujoco.FatalError("no OpenGL"),
        ),
        pytest.raises(RuntimeError, match="no OpenGL.*MUJOCO_GL=egl"),
    ):
        add_sim_camera(server, model, mujoco.MjData(model), "top")

    server.gui.add_image.return_value.remove.assert_called_once_with()


def test_add_sim_camera_renders_the_scene():
    model = mujoco.MjModel.from_xml_string(CAMERA_SCENE)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    server = MagicMock()

    try:
        add_sim_camera(server, model, data, "top", width=32, height=24, period=0.01)
    except RuntimeError as error:
        pytest.skip(f"No OpenGL to render with here: {error}")
    image = wait_for_image(server.gui.add_image.return_value)

    assert image.shape == (24, 32, 3)
    # The camera looks straight down at the red box
    red, green, blue = image.reshape(-1, 3).mean(axis=0)
    assert red > 50 and red > 2 * green and red > 2 * blue


def test_add_sim_camera_unknown_name():
    model = mujoco.MjModel.from_xml_string("<mujoco/>")

    with pytest.raises(KeyError):
        add_sim_camera(MagicMock(), model, mujoco.MjData(model), "missing")


FLOATING = """
<mujoco>
  <option timestep="0.005" impratio="10"/>
  <worldbody>
    <body name="base">
      <freejoint/>
      <geom size="0.1"/>
    </body>
  </worldbody>
  <keyframe>
    <key name="home" qpos="0.5 0 1 1 0 0 0"/>
  </keyframe>
</mujoco>
"""


def test_build_sim_places_floating_robots_where_added():
    sim = open_sim()
    add_sim_robot(
        sim, mujoco.MjSpec.from_string(FLOATING), "bot", (2, 3, 0), (0, 0, np.pi / 2)
    )
    _, data = build_sim(sim)

    # The keyframe's pose, turned and moved to where the robot was added
    np.testing.assert_allclose(data.qpos[:3], [2, 3.5, 1], atol=1e-9)
    np.testing.assert_allclose(
        data.qpos[3:], Orientation.from_rpy(0, 0, np.pi / 2).to_array(), atol=1e-9
    )


def test_add_sim_robot_keeps_first_robots_options_without_changing_specs():
    sim = open_sim()
    first = mujoco.MjSpec.from_string(ARM)
    second = mujoco.MjSpec.from_string(FLOATING)
    add_sim_robot(sim, first, "arm")
    add_sim_robot(sim, second, "bot")

    model = sim.compile()

    assert model.opt.timestep == first.option.timestep
    assert second.option.timestep == 0.005 and second.option.impratio == 10
