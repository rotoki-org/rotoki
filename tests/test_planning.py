import itertools

import mujoco
import numpy as np
import pytest

from rotoki.message import JointState, Orientation, Pose, Position, Trajectory
from rotoki.planning import (
    PlanningError,
    apply_controls,
    get_frame_path,
    plan_path,
    plan_trajectory,
    sample_path,
    solve_ik,
    time_path,
)
from rotoki.simulator import add_sim_robot

# The obstacle blocks the elbow-right way to reach (0.5, 0.5, 0)
ARM = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <geom type="sphere" pos="0.5 0.25 0" size="0.05"/>
    <body>
      <joint name="j0" type="hinge" axis="0 0 1" range="-3 3"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.05"/>
      <body name="lower" pos="0.5 0 0">
        <joint name="j1" type="hinge" axis="0 0 1" range="-3 3"/>
        <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.05"/>
        <site name="tip" pos="0.5 0 0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position joint="j1"/>
    <position joint="j0"/>
  </actuator>
</mujoco>
"""

BALL = """
<mujoco>
  <worldbody>
    <geom type="box" size="0.1 0.1 1"/>
    <body>
      <joint type="slide" axis="1 0 0" range="-1 1"/>
      <joint type="slide" axis="0 1 0" range="-1 1"/>
      <geom type="sphere" size="0.05"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_solve_ik_pose():
    model = mujoco.MjModel.from_xml_string(ARM)
    data = mujoco.MjData(model)
    data.qpos[:] = [-0.3, 0.6]
    mujoco.mj_kinematics(model, data)
    goal = Pose(
        Position(*data.body("lower").xpos), Orientation(*data.body("lower").xquat)
    )

    qpos = solve_ik(model, [0, 0], "lower", goal)

    np.testing.assert_allclose(qpos, [-0.3, 0.6], atol=1e-3)


def test_solve_ik_avoids_collision():
    model = mujoco.MjModel.from_xml_string(ARM)
    goal = Pose(Position(0.5, 0.5, 0))

    # Starts near the blocked solution, so the answer comes from a seeded random restart
    solutions = [solve_ik(model, [0.1, 1.4], "tip", goal, seed=1) for _ in range(2)]

    np.testing.assert_allclose(solutions[0], [np.pi / 2, -np.pi / 2], atol=1e-3)
    np.testing.assert_array_equal(solutions[0], solutions[1])


def test_solve_ik_unreachable():
    model = mujoco.MjModel.from_xml_string(ARM)

    with pytest.raises(PlanningError):
        solve_ik(model, [0, 0], "tip", Pose(Position(5, 0, 0)), max_iterations=50)


def test_plan_path_around_wall():
    model = mujoco.MjModel.from_xml_string(BALL)

    path, other, same = [
        plan_path(model, [-0.5, 0], [0.5, 0], seed=s) for s in (1, 2, 1)
    ]

    np.testing.assert_array_equal(path, same)
    assert not np.array_equal(path, other)
    np.testing.assert_allclose(path[[0, -1]], [[-0.5, 0], [0.5, 0]])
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
    trajectory = time_path([[0, 0], [1, -2], [1, -1]], 2.0, 4.0, start_time=3.0)

    path = np.array([state.positions for state in trajectory.states])
    times = np.array(trajectory.times)
    assert any(np.allclose(q, [1, -2]) for q in path)
    np.testing.assert_allclose(path[[0, -1]], [[0, 0], [1, -1]])
    np.testing.assert_allclose(times[[0, -1]], [3.0, 5.5])
    velocity = np.diff(path, axis=0) / np.diff(times)[:, None]
    assert np.all(np.abs(velocity) <= 2.0 + 1e-9)
    acceleration = np.diff(velocity, axis=0) / np.diff(times)[1:, None]
    assert np.all(np.abs(acceleration) <= 4.0 * 1.05)


def test_sample_path():
    trajectory = Trajectory([JointState([0, 0]), JointState([1, -2])], [0, 1])

    np.testing.assert_allclose(sample_path(trajectory, -1), [0, 0])
    np.testing.assert_allclose(sample_path(trajectory, 0.25), [0.25, -0.5])
    np.testing.assert_allclose(sample_path(trajectory, 5), [1, -2])


def test_apply_controls():
    model = mujoco.MjModel.from_xml_string(ARM)
    data = mujoco.MjData(model)
    data.time = 0.25

    apply_controls(model, data, [0.5, -0.25])
    np.testing.assert_array_equal(data.ctrl, [0.5, -0.25])
    apply_controls(model, data, [2.0], [1])
    np.testing.assert_array_equal(data.ctrl, [0.5, 2.0])
    # Actuator 0 drives j1
    trajectory = Trajectory([JointState([0]), JointState([2])], [0, 1], ["j1"])
    apply_controls(model, data, trajectory)
    np.testing.assert_array_equal(data.ctrl, [0.5, 2.0])
    # A joint without an actuator can't be driven
    model = mujoco.MjModel.from_xml_string(MOBILE_ARM)
    trajectory = Trajectory([JointState([0])], [0], ["shoulder"])
    with pytest.raises(ValueError, match="shoulder"):
        apply_controls(model, mujoco.MjData(model), trajectory)


def test_plan_trajectory():
    model = mujoco.MjModel.from_xml_string(ARM)
    data = mujoco.MjData(model)
    # Start slightly past the joint limit, as physics can leave it
    data.qpos[:] = [3.01, 0.1]
    data.time = 2.0

    trajectory = plan_trajectory(model, data, "tip", Pose.from_xyz(0.5, 0.8, 0), seed=0)

    assert trajectory.joint_names == ["j1", "j0"]
    assert trajectory.times[0] == 2.0
    # The actuators are listed in reverse joint order
    data.qpos[:] = trajectory.states[-1].positions[::-1]
    mujoco.mj_kinematics(model, data)
    np.testing.assert_allclose(data.site("tip").xpos, [0.5, 0.8, 0], atol=1e-3)


def two_arms() -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Two copies of ARM, a and b, one above the other so they can't touch."""
    world = mujoco.MjSpec()
    add_sim_robot(world, mujoco.MjSpec.from_string(ARM), "a")
    add_sim_robot(world, mujoco.MjSpec.from_string(ARM), "b", (0, 0, 1))
    model = world.compile()
    return model, mujoco.MjData(model)


def test_solve_ik_restarts_only_joint_ids():
    model, _ = two_arms()

    # a starts near its blocked solution, so the answer comes from a random restart, which mustn't move b
    qpos = solve_ik(
        model,
        [0.1, 1.4, 0.7, -0.4],
        "a/tip",
        Pose(Position(0.5, 0.5, 0)),
        seed=1,
        joint_ids=[0, 1],
    )

    np.testing.assert_allclose(qpos[:2], [np.pi / 2, -np.pi / 2], atol=1e-3)
    np.testing.assert_array_equal(qpos[2:], [0.7, -0.4])


def test_plan_trajectory_for_one_robot():
    model, data = two_arms()
    data.qpos[:] = [1.2, 0.3, 0.7, -0.4]

    trajectory = plan_trajectory(
        model, data, "a/tip", Pose.from_xyz(0.5, 0.5, 0), seed=1, robot="a"
    )

    assert trajectory.joint_names == ["a/j1", "a/j0"]
    data.qpos[:2] = trajectory.states[-1].positions[::-1]
    mujoco.mj_kinematics(model, data)
    np.testing.assert_allclose(data.site("a/tip").xpos, [0.5, 0.5, 0], atol=1e-3)
    np.testing.assert_array_equal(data.qpos[2:], [0.7, -0.4])


def test_plan_path_moves_only_joint_ids():
    model, _ = two_arms()

    path = plan_path(
        model, [0, 0, 0.7, -0.4], [-1, 1, 0.7, -0.4], seed=0, joint_ids=[0, 1]
    )

    np.testing.assert_allclose(path[[0, -1], :2], [[0, 0], [-1, 1]])
    assert np.all(path[:, 2:] == [0.7, -0.4])


MOBILE_ARM = """
<mujoco>
  <worldbody>
    <body name="base">
      <joint name="x" type="slide" axis="1 0 0" range="-5 5"/>
      <geom type="box" size="0.1 0.1 0.05" contype="0" conaffinity="0"/>
      <body name="link" pos="0 0 0.1">
        <joint name="shoulder" type="hinge" axis="0 0 1"/>
        <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.02" contype="0" conaffinity="0"/>
        <site name="tip" pos="0.5 0 0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def test_solve_ik_holds_joints_outside_joint_ids():
    model = mujoco.MjModel.from_xml_string(MOBILE_ARM)

    # Reachable by sliding the base, but only the shoulder may move, so the arm swings to it instead
    qpos = solve_ik(
        model, [1.0, 0.0], "tip", Pose(Position(1.0, 0.5, 0.1)), joint_ids=[1]
    )

    assert qpos[0] == 1.0
    assert qpos[1] == pytest.approx(np.pi / 2, abs=1e-3)


def test_plan_path_unlimited_joint_past_pi():
    model = mujoco.MjModel.from_xml_string(MOBILE_ARM)

    # The shoulder is unlimited, so it can start and end past pi
    path = plan_path(model, [0.0, 3.3], [0.0, 3.6], joint_ids=[1], seed=0)

    np.testing.assert_allclose(path[[0, -1], 1], [3.3, 3.6])


def test_get_frame_path():
    model = mujoco.MjModel.from_xml_string(ARM)
    data = mujoco.MjData(model)
    # Only the elbow bends, from straight to a right angle
    trajectory = Trajectory(
        states=[JointState([0.0]), JointState([np.pi / 2])],
        times=[0.0, 1.0],
        joint_names=["j1"],
    )

    points = get_frame_path(model, data, "tip", trajectory)

    np.testing.assert_allclose(points, [[1.0, 0, 0], [0.5, 0.5, 0]], atol=1e-9)
    np.testing.assert_array_equal(data.qpos, [0, 0])  # The data is left as it was
