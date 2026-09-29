from unittest.mock import ANY, MagicMock, patch

import mujoco
import numpy as np

from rotoki.simulator import (
    apply_controls,
    get_actuator_ids,
    load_robot,
    view_simulation,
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


def test_load_robot():
    model = MagicMock()
    data = MagicMock()

    with (
        patch("rotoki.simulator.mm.load", return_value=model) as mock_load,
        patch("rotoki.simulator.mujoco.MjData", return_value=data) as mock_data,
    ):
        result = load_robot(robot_name="unitree_go2")

    mock_load.assert_called_once_with("unitree_go2")
    mock_data.assert_called_once_with(model)
    assert result == (model, data)


def test_view_simulation():
    model = MagicMock()
    data = MagicMock()
    server = MagicMock()

    with patch("rotoki.simulator.Viewer") as mock_viewer:
        result = view_simulation(model, data, server=server)

    mock_viewer.assert_called_once_with(model, data, step_fn=ANY, server=server)
    mock_viewer.return_value.run.assert_called_once_with()
    assert result is server


def test_view_simulation_controller():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)

    def controller(model, data):
        apply_controls(data, [1.0, -1.0])

    with patch("rotoki.simulator.Viewer") as mock_viewer:
        view_simulation(model, data, controller=controller, server=MagicMock())

    step_fn = mock_viewer.call_args.kwargs["step_fn"]
    step_fn(model, data)

    np.testing.assert_array_equal(data.ctrl, [1.0, -1.0])
    assert data.time == model.opt.timestep


def test_apply_controls_all_actuators():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)

    apply_controls(data, [0.5, -0.25])

    np.testing.assert_array_equal(data.ctrl, [0.5, -0.25])


def test_apply_controls_by_id():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    actuator_ids = get_actuator_ids(model, ["a1"])

    apply_controls(data, [2.0], actuator_ids)

    np.testing.assert_array_equal(data.ctrl, [0.0, 2.0])
