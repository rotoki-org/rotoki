"""Simulate a Franka Panda from MuJoCo Menagerie following a planned trajectory."""

import mujoco
import mujoco_menagerie as mm
import numpy as np

from rotoki import (
    apply_controls,
    get_actuator_ids,
    plan_path,
    sample_path,
    simulate_robot,
    solve_ik,
    time_path,
)

model = mm.load("franka_emika_panda")
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)
home = data.qpos.copy()
arm_actuator_ids = get_actuator_ids(model, [f"actuator{i}" for i in range(1, 8)])

# Move the hand to the side while keeping it pointing down
goal = solve_ik(model, home, "hand", [0.4, 0.3, 0.4], data.xquat[model.body("hand").id])
path = np.vstack([plan_path(model, home, goal), plan_path(model, goal, home)[1:]])
times = time_path(path, max_velocity=0.5)


def follow_path(model, data):
    apply_controls(data, sample_path(path, times, data.time)[:7], arm_actuator_ids)


simulate_robot(robot_name="franka_emika_panda", controller=follow_path)
