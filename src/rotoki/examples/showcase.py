"""Simulate a lineup of robots: a humanoid and quadrupeds standing, arms swaying, and a drone hovering. Hit Ctrl+C to stop."""

import mujoco
import numpy as np

from rotoki import *

# Robots face -y, toward where the viewer looks from
STANDING = [  # Legged robots in a row behind, holding a standing pose
    # The sim takes its physics options from the first robot. Spot's suit them all: its stiff
    # legs need the implicitfast integrator, and the quadrupeds' feet need elliptic friction to grip
    ("boston_dynamics_spot", (1.4, 1.0)),
    ("unitree_g1", (0.0, 1.0)),
    ("anybotics_anymal_c", (-1.4, 1.0)),
]
ARMS = [  # Fixed arms in a row in front
    ("franka_fr3", (1.8, -0.6)),
    ("kinova_gen3", (0.6, -0.6)),
    ("universal_robots_ur10e", (-0.6, -0.6)),
    ("unitree_z1", (-1.8, -0.6)),
]
DRONE = "skydio_x2"
DRONE_HEIGHT = 2.0
# ANYmal has no keyframe, so bend its knees into a stance like the others start in
ANYMAL_STANCE = {"HFE": (0.4, -0.4), "KFE": (-0.8, 0.8)}  # Front and hind legs

sim = open_sim()
for name, (x, y) in STANDING + ARMS:
    add_sim_robot(sim, name, name, (x, y, 0.0), (0, 0, -np.pi / 2))
add_sim_robot(sim, DRONE, DRONE, (0.0, 0.2, DRONE_HEIGHT))
model, data = build_sim(sim)

for leg in ("LF", "RF", "LH", "RH"):
    for joint, (front, hind) in ANYMAL_STANCE.items():
        name = f"anybotics_anymal_c/{leg}_{joint}"
        data.joint(name).qpos = front if leg.endswith("F") else hind
mujoco.mj_forward(model, data)

home = data.ctrl.copy()
for name, _ in STANDING:
    # Hold the pose each starts in
    actuators, qpos_ids = get_joint_actuators(model, name)
    home[actuators] = data.qpos[qpos_ids]
swaying = [get_joint_actuators(model, name)[0] for name, _ in ARMS]
drone_body = model.body(f"{DRONE}/x2").id
propellers = [a for a in range(model.nu) if model.actuator(a).name.startswith(DRONE)]
low, high = model.actuator_ctrlrange.T
limited = model.actuator_ctrllimited.astype(bool)


def animate(data):
    t = data.time
    data.ctrl[:] = home
    for arm, actuators in enumerate(swaying):
        # Each joint swings a little around home, out of step with the next
        phase = arm + np.arange(len(actuators))
        data.ctrl[actuators] += 0.3 * np.sin(0.8 * t + phase)
    # Hold the drone at a gently bobbing height with the same thrust on every propeller
    height = DRONE_HEIGHT + 0.2 * np.sin(0.5 * t)
    climb = data.cvel[drone_body][5]
    error = height - data.xpos[drone_body][2]
    data.ctrl[propellers] += 4.0 * error - 2.0 * climb
    data.ctrl[limited] = np.clip(data.ctrl[limited], low[limited], high[limited])


run_sim(model, data, animate)
