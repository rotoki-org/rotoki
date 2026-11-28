from unittest.mock import ANY, MagicMock, patch

import mujoco
import numpy as np

from rotoki.simulator import (
    add_sim_robot,
    build_sim,
    get_joint_actuators,
    open_sim,
    simulate_robot,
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


def test_simulate_robot():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    server = MagicMock()

    def controller(data):
        data.ctrl[:] = [1.0, -1.0]

    with patch("rotoki.simulator.Viewer") as mock_viewer:
        result = simulate_robot(model, data, controller=controller, server=server)

    mock_viewer.assert_called_once_with(model, data, step_fn=ANY, server=server)
    mock_viewer.return_value.run.assert_called_once_with()
    assert result is server

    step_fn = mock_viewer.call_args.kwargs["step_fn"]
    step_fn(model, data)

    np.testing.assert_array_equal(data.ctrl, [1.0, -1.0])
    assert data.time == model.opt.timestep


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
