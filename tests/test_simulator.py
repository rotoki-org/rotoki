from unittest.mock import MagicMock, patch

from rotoki.simulator import simulate_robot


def test_simulate_robot():
    model = MagicMock()
    data = MagicMock()
    server = MagicMock()

    with (
        patch("rotoki.simulator.mm.load", return_value=model) as mock_load,
        patch("rotoki.simulator.mujoco.MjData", return_value=data) as mock_data,
        patch("rotoki.simulator.viser.ViserServer", return_value=server),
        patch("rotoki.simulator.Viewer") as mock_viewer,
    ):
        result = simulate_robot(robot_name="unitree_go2")

    mock_load.assert_called_once_with("unitree_go2")
    mock_data.assert_called_once_with(model)
    mock_viewer.assert_called_once_with(model, data, server=server)
    mock_viewer.return_value.run.assert_called_once_with()

    assert result == (model, data, server)
