from unittest.mock import ANY, MagicMock, patch

import mujoco
import numpy as np
import pytest

from rotoki.simulator import (
    get_joint_actuators,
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


@pytest.mark.parametrize("kwargs", [{}, {"robot_name": "a", "xml_path": "b"}])
def test_load_robot_requires_one_source(kwargs):
    with pytest.raises(ValueError):
        load_robot(**kwargs)


def test_view_simulation():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    server = MagicMock()

    def controller(data):
        data.ctrl[:] = [1.0, -1.0]

    with patch("rotoki.simulator.Viewer") as mock_viewer:
        result = view_simulation(model, data, controller=controller, server=server)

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
