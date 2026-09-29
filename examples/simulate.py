"""Simulate a Franka Panda from MuJoCo Menagerie following a planned trajectory."""

from rotoki import (
    Orientation,
    Pose,
    Position,
    apply_controls,
    get_actuator_ids,
    get_ee_pose,
    get_joint_positions,
    load_robot,
    plan_path,
    sample_path,
    solve_ik,
    time_path,
    view_simulation,
)

model, data = load_robot("franka_emika_panda")
joint_positions = get_joint_positions(data)
orientation = get_ee_pose(model, data, "hand")[1]
goal_pose = Pose(Position(0.5, 0.5, 0.5), Orientation(*orientation))

arm_actuator_ids = get_actuator_ids(model, [f"actuator{i}" for i in range(1, 8)])
goal_state = solve_ik(model, joint_positions, "hand", goal_pose)
path = plan_path(model, joint_positions, goal_state)
times = time_path(path, max_velocity=0.5)


def follow_path(data):
    apply_controls(data, sample_path(path, times, data.time)[:7], arm_actuator_ids)


view_simulation(model, data, controller=follow_path)
