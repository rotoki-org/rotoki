import itertools

import mujoco
import numpy as np
import pytest

from rotoki.message import JointState, Orientation, Pose, Position, Trajectory
from rotoki.planning import (
    PlanningError,
    plan_path,
    sample_path,
    solve_ik,
    time_path,
)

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


def test_plan_path_goal_in_collision():
    model = mujoco.MjModel.from_xml_string(BALL)

    with pytest.raises(PlanningError, match="goal"):
        plan_path(model, [-0.5, 0], [0, 0])


def test_plan_path_goal_outside_limits():
    model = mujoco.MjModel.from_xml_string(BALL)

    with pytest.raises(PlanningError, match="goal"):
        plan_path(model, [-0.5, 0], [2, 0])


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
