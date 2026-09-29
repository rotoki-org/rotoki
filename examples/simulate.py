"""Simulate a Franka Panda from MuJoCo Menagerie following a planned trajectory."""

from rotoki import (
    Pose,
    Position,
    apply_controls,
    load_robot,
    plan_trajectory,
    view_simulation,
)

model, data = load_robot("franka_emika_panda")
goal = Pose(Position(0.5, 0.5, 0.5))
trajectory = plan_trajectory(model, data, "hand", goal, 0.5)
view_simulation(model, data, lambda data: apply_controls(data, trajectory))
