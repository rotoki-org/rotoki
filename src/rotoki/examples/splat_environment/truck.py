"""Simulate a Unitree Go2 trotting around a truck in a Gaussian splat of a real street. Hit Ctrl+C to stop.

Pass --ply to use your own 3D Gaussian splatting .ply instead, with --scale in meters per splat unit.
"""

from rotoki import add_sim_robot, build_sim, open_sim, open_viewer, run_sim
from rotoki.examples.splat_environment.camera import FollowCamera
from rotoki.examples.splat_environment.gait import Follow, Trot
from rotoki.examples.splat_environment.lighting import ContactShadows
from rotoki.examples.splat_environment.scene import (
    add_scene_terrain,
    load_scene,
    scene_arguments,
    show_scene,
)
from rotoki.examples.splat_environment.splat import remove_floor

SCALE = 1.25  # Meters per splat unit, from the truck's size
# A loop around the truck, clear of it and the curb and posts nearby
LOOP = [
    (-2.0, -1.4),
    (4.4, -1.4),
    (5.2, -0.7),
    (5.2, 2.2),
    (4.6, 2.8),
    (-4.4, 2.8),
    (-5.0, 2.2),
    (-5.0, -0.8),
    (-4.4, -1.4),
]
TERRAIN_SIZE = 12.0  # Half the width of the collision terrain, in m
FEET = ["go2/FL", "go2/FR", "go2/RL", "go2/RR"]

args = scene_arguments(__doc__.splitlines()[0], "truck").parse_args()
splat = load_scene(args, "truck", SCALE)
loop = LOOP if args.ply is None else None

sim = open_sim()
remove_floor(sim)  # The viewer draws it as a grid over the splat's ground
terrain = add_scene_terrain(sim, splat, TERRAIN_SIZE, args.flat)
start = loop[0] if loop else (0.0, 0.0)
add_sim_robot(sim, "unitree_go2", "go2", (*start, terrain.ground(*start)))
model, data = build_sim(sim)
# Start the view near the robot rather than taking in the whole terrain
model.stat.extent = 3.0
model.stat.center = (*start, 0.3)

trot = Trot(model, "go2")
follow = Follow(trot, loop) if loop else None
server = open_viewer(port=args.port)
scene = show_scene(
    server,
    splat,
    FollowCamera(server, model, "go2/base", ground=terrain.ground),
    ContactShadows(server, model, "go2/base", terrain.ground, FEET),
    follow=args.follow,
)
with server.gui.add_folder("Go2"):
    modes = (["Patrol"] if loop else []) + ["Drive", "Stand"]
    mode = server.gui.add_dropdown("Mode", modes, initial_value=modes[0])
    speed = server.gui.add_slider(
        "Patrol speed", 0.1, 0.7, 0.05, 0.4, visible=bool(loop)
    )
    forward = server.gui.add_slider("Forward", -0.3, 0.7, 0.05, 0.0, visible=not loop)
    turn = server.gui.add_slider("Turn", -1.0, 1.0, 0.05, 0.0, visible=not loop)


@mode.on_update
def _(_) -> None:
    speed.visible = mode.value == "Patrol"
    forward.visible = turn.visible = mode.value == "Drive"


last_time = [0.0]


def control(data) -> None:
    scene(data)
    if data.time < last_time[0] and follow is not None:
        follow.nearest(data)  # The sim was reset: head for the waypoint ahead
    last_time[0] = data.time
    if mode.value == "Patrol" and follow is not None:
        follow.speed = speed.value
        follow(data)
        return
    driving = mode.value == "Drive"
    trot.forward = forward.value if driving else 0.0
    trot.turn = turn.value if driving else 0.0
    trot(data)


print(f"Open http://localhost:{args.port} to watch")
run_sim(model, data, control, server)
