import itertools

import mujoco
import numpy as np
import pytest

from rotoki.message import JointState, Orientation, Pose, Position, Trajectory
from rotoki.planning import (
    PlanningError,
    apply_controls,
    plan_path,
    plan_trajectory,
    sample_path,
    solve_ik,
    time_path,
)
from rotoki.simulator import get_actuator_ids

ARM = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="upper">
      <joint name="j0" type="hinge" axis="0 0 1" range="-3 3"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.05" contype="0"/>
      <body name="lower" pos="0.5 0 0">
        <joint name="j1" type="hinge" axis="0 0 1" range="-3 3"/>
        <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.05" contype="0"/>
        <site name="tip" pos="0.5 0 0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

ACTUATED = """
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

BALL = """
<mujoco>
  <worldbody>
    <geom name="wall" type="box" pos="0 0 0" size="0.1 0.1 1"/>
    <body name="ball">
      <joint name="x" type="slide" axis="1 0 0" range="-1 1"/>
      <joint name="y" type="slide" axis="0 1 0" range="-1 1"/>
      <geom type="sphere" size="0.05"/>
    </body>
  </worldbody>
</mujoco>
"""


def tip_position(model, qpos):
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    return data.site("tip").xpos


def test_solve_ik_position():
    model = mujoco.MjModel.from_xml_string(ARM)

    qpos = solve_ik(model, [0.1, 0.1], "tip", Pose(Position(0.5, 0.5, 0)))

    np.testing.assert_allclose(tip_position(model, qpos), [0.5, 0.5, 0], atol=1e-4)


def test_solve_ik_pose():
    model = mujoco.MjModel.from_xml_string(ARM)
    data = mujoco.MjData(model)
    data.qpos[:] = [0.3, -0.6]
    mujoco.mj_kinematics(model, data)
    body = model.body("lower").id

    goal = Pose(Position(*data.xpos[body]), Orientation(*data.xquat[body]))

    qpos = solve_ik(model, [0, 0], "lower", goal)

    np.testing.assert_allclose(qpos, [0.3, -0.6], atol=1e-3)


def test_solve_ik_unreachable():
    model = mujoco.MjModel.from_xml_string(ARM)

    with pytest.raises(PlanningError):
        solve_ik(model, [0.1, 0.1], "tip", Pose(Position(5, 0, 0)), max_iterations=50)


def test_plan_path_around_wall():
    model = mujoco.MjModel.from_xml_string(BALL)

    path = plan_path(model, [-0.5, 0], [0.5, 0])

    np.testing.assert_allclose(path[0], [-0.5, 0])
    np.testing.assert_allclose(path[-1], [0.5, 0])
    data = mujoco.MjData(model)
    for a, b in itertools.pairwise(path):
        for s in np.linspace(0, 1, 50):
            data.qpos[:] = a + s * (b - a)
            mujoco.mj_kinematics(model, data)
            mujoco.mj_collision(model, data)
            assert np.all(data.contact.dist[: data.ncon] > -1e-4)


@pytest.mark.parametrize("goal", [[0, 0], [2, 0]])
def test_plan_path_invalid_goal(goal):
    model = mujoco.MjModel.from_xml_string(BALL)

    with pytest.raises(PlanningError, match="goal"):
        plan_path(model, [-0.5, 0], goal)


def test_time_path():
    trajectory = time_path([[0, 0], [1, -2], [1, -1]], 2.0)

    assert [state.positions for state in trajectory.states] == [
        [0, 0],
        [1, -2],
        [1, -1],
    ]
    np.testing.assert_allclose(trajectory.times, [0, 1, 1.5])


def test_sample_path():
    trajectory = Trajectory([JointState([0, 0]), JointState([1, -2])], [0, 1])

    np.testing.assert_allclose(sample_path(trajectory, -1), [0, 0])
    np.testing.assert_allclose(sample_path(trajectory, 0.25), [0.25, -0.5])
    np.testing.assert_allclose(sample_path(trajectory, 5), [1, -2])


def test_apply_controls_all_actuators():
    model = mujoco.MjModel.from_xml_string(ACTUATED)
    data = mujoco.MjData(model)

    apply_controls(data, [0.5, -0.25])

    np.testing.assert_array_equal(data.ctrl, [0.5, -0.25])


def test_apply_controls_by_id():
    model = mujoco.MjModel.from_xml_string(ACTUATED)
    data = mujoco.MjData(model)
    actuator_ids = get_actuator_ids(model, ["a1"])

    apply_controls(data, [2.0], actuator_ids)

    np.testing.assert_array_equal(data.ctrl, [0.0, 2.0])


def test_apply_controls_trajectory():
    model = mujoco.MjModel.from_xml_string(ACTUATED)
    data = mujoco.MjData(model)
    data.time = 0.25
    trajectory = Trajectory([JointState([0]), JointState([2])], [0, 1], [1])

    apply_controls(data, trajectory)

    np.testing.assert_array_equal(data.ctrl, [0.0, 0.5])


def test_plan_trajectory():
    model = mujoco.MjModel.from_xml_string(
        """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body>
      <joint name="j0" type="hinge" axis="0 0 1" range="-1 1"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.05" contype="0"/>
      <body pos="0.5 0 0">
        <joint name="j1" type="hinge" axis="0 0 1" range="-2 2"/>
        <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.05" contype="0"/>
        <site name="tip" pos="0.5 0 0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="j1"/>
    <position name="a0" joint="j0"/>
  </actuator>
</mujoco>
"""
    )
    data = mujoco.MjData(model)
    # Start slightly past the joint limit, as physics can leave it
    data.qpos[:] = [1.01, 0.1]

    trajectory = plan_trajectory(model, data, "tip", Pose.from_xyz(0.5, 0.8, 0))

    assert trajectory.actuator_ids == [0, 1]
    data.qpos[:] = trajectory.states[-1].positions[::-1]
    mujoco.mj_kinematics(model, data)
    np.testing.assert_allclose(data.site("tip").xpos, [0.5, 0.8, 0], atol=1e-3)
