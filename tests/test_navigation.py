import mujoco
import numpy as np
import pytest

from rotoki.message import JointState, Orientation, Pose, Position, Trajectory
from rotoki.navigation import (
    drive_route,
    get_base_pose,
    get_route_path,
    get_wheeled_base,
    is_base_collision_free,
    plan_route,
)
from rotoki.planning import PlanningError

WALL = '<geom name="wall" type="box" pos="1 0 0.2" size="0.1 0.5 0.2"/>'

DIFFERENTIAL = f"""
<mujoco>
  <option integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.05"/>
    {WALL}
    <body name="bot/base" pos="0 0 0.05">
      <freejoint/>
      <geom type="box" size="0.15 0.1 0.03" pos="0 0 0.03" mass="2"/>
      <geom type="sphere" size="0.02" pos="0.12 0 -0.03" condim="1" priority="1"/>
      <geom type="sphere" size="0.02" pos="-0.12 0 -0.03" condim="1" priority="1"/>
      <body name="bot/left" pos="0 0.13 0" euler="-90 0 0">
        <joint name="bot/left" type="hinge" axis="0 0 1" armature="0.01"/>
        <geom type="cylinder" size="0.05 0.01" mass="0.5"/>
      </body>
      <body name="bot/right" pos="0 -0.13 0" euler="90 0 0">
        <joint name="bot/right" type="hinge" axis="0 0 1" armature="0.01"/>
        <geom type="cylinder" size="0.05 0.01" mass="0.5"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <velocity joint="bot/left" kv="5" gear="2"/>
    <velocity joint="bot/right" kv="5" gear="2"/>
  </actuator>
</mujoco>
"""

PLANAR = f"""
<mujoco>
  <option integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.05"/>
    {WALL}
    <body name="bot/base" pos="0 0 0.1">
      <joint name="bot/x" type="slide" axis="1 0 0"/>
      <joint name="bot/y" type="slide" axis="0 1 0"/>
      <joint name="bot/yaw" type="hinge" axis="0 0 1"/>
      <geom type="box" size="0.15 0.1 0.05" mass="20"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="bot/x" kp="10000" kv="1000"/>
    <position joint="bot/y" kp="10000" kv="1000"/>
    <position joint="bot/yaw" kp="500" kv="50"/>
  </actuator>
</mujoco>
"""


def load(xml):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def test_differential_base():
    model, data = load(DIFFERENTIAL)
    base = get_wheeled_base(model, data, "bot")
    assert base.kind == "differential"
    assert base.wheel_offsets == pytest.approx([0.13, -0.13])
    # Both wheels roll forward for positive control: radius / gear, with the right wheel's axis flipped
    assert base.wheel_scales == pytest.approx([0.025, -0.025])
    assert get_base_pose(base, data) == pytest.approx([0, 0, 0], abs=1e-9)


def test_planar_base():
    model, data = load(PLANAR)
    base = get_wheeled_base(model, data, "bot")
    assert base.kind == "planar"
    assert get_base_pose(base, data) == pytest.approx([0, 0, 0])


def test_no_wheeled_base():
    model, data = load(
        '<mujoco><worldbody><body name="bot/arm"><joint name="bot/j"/>'
        '<geom size="0.1"/></body></worldbody></mujoco>'
    )
    with pytest.raises(ValueError, match="No wheeled base"):
        get_wheeled_base(model, data, "bot")


def test_collision_ignores_floor():
    model, data = load(PLANAR)
    base = get_wheeled_base(model, data, "bot")
    scratch = mujoco.MjData(model)
    assert is_base_collision_free(model, scratch, base, [0, 0, 0])
    assert not is_base_collision_free(model, scratch, base, [1, 0, 0])


@pytest.mark.parametrize("xml", [DIFFERENTIAL, PLANAR])
def test_drive_around_wall(xml):
    model, data = load(xml)
    base = get_wheeled_base(model, data, "bot")
    goal = Pose(Position(2.0, 0.0, 0.0), Orientation.from_rpy(0, 0, np.pi / 2))
    route = plan_route(model, data, base, goal, seed=0)
    path = np.array([state.positions for state in route.states])
    assert np.abs(path[:, 1]).max() > 0.5  # Goes around the wall
    wall = model.geom("wall").id
    for _ in range(int((route.times[-1] + 2) / model.opt.timestep)):
        drive_route(base, data, route)
        mujoco.mj_step(model, data)
        touching = data.contact.geom[: data.ncon] == wall
        assert not np.any(
            touching.any(axis=1) & (data.contact.dist[: data.ncon] < -1e-3)
        )
    assert data.time == pytest.approx(
        route.times[-1] + 2, abs=0.01
    )  # Never went unstable
    x, y, yaw = get_base_pose(base, data)
    assert [x, y] == pytest.approx([2.0, 0.0], abs=0.02)
    assert yaw == pytest.approx(np.pi / 2, abs=0.05)


def test_plan_route_goal_in_collision():
    model, data = load(PLANAR)
    base = get_wheeled_base(model, data, "bot")
    with pytest.raises(PlanningError, match="goal"):
        plan_route(model, data, base, Pose.from_xyz(1.0, 0.0, 0.0))


def test_get_route_path():
    route = Trajectory(
        states=[JointState([0.0, 0.0, 0.0]), JointState([1.0, 2.0, 1.5])],
        times=[0.0, 1.0],
    )

    np.testing.assert_allclose(
        get_route_path(route, height=0.1), [[0, 0, 0.1], [1, 2, 0.1]]
    )
