"""Simulate a Skydio X2 drone flying an inspection lap around a train in a Gaussian splat. Hit Ctrl+C to stop.

Pass --ply to use your own outdoor 3D Gaussian splatting .ply instead, with --scale in meters per splat unit; the drone
then laps around the middle of it.
"""

from rotoki import add_sim_robot, build_sim, open_sim, open_viewer, run_sim
from rotoki.examples.splat_environment.camera import FollowCamera
from rotoki.examples.splat_environment.drone import Flight, inspection_lap, take_off
from rotoki.examples.splat_environment.scene import (
    add_scene_terrain,
    load_scene,
    scene_arguments,
    show_scene,
)
from rotoki.examples.splat_environment.splat import remove_floor

SCALE = 2.4  # Meters per splat unit, from the locomotive's 4.4 m height and 14 m length
TERRAIN_SIZE = 25.0  # Half the width of the collision terrain, in m
MAX_HEIGHT = 8.0  # Taller than the trees and the locomotive, so the terrain has their full height
TRAIN = (-1.16, -1.35, 0.0)  # The middle of the locomotive, on the ground
TRAIN_AXIS = 0.495  # The direction it points, in radians from x
# The lap: 10 m along the train each way and 5 m out to its sides, 2.5 m up along its sides and 6 m over its ends, to
# clear what stands past them. It keeps 1.7 m above anything within 1.2 m.
RADII = (10.0, 5.0)
HEIGHTS = (2.5, 6.0)
SPEED = 1.5  # m/s

args = scene_arguments(__doc__.splitlines()[0], "train").parse_args()
splat = load_scene(args, "train", SCALE, crop_radius=80.0)
center = TRAIN if args.ply is None else (0.0, 0.0, 0.0)

sim = open_sim()
remove_floor(sim)  # The viewer draws it as a grid over the splat's ground
terrain = add_scene_terrain(sim, splat, TERRAIN_SIZE, args.flat, max_height=MAX_HEIGHT)
lap = inspection_lap(center, TRAIN_AXIS, RADII, HEIGHTS, speed=1.0)
pad, _ = lap(0.0)  # Take off from the ground under where the lap starts
pad[2] = terrain.ground(*pad[:2])
add_sim_robot(sim, "skydio_x2", "drone", pad)
# The X2 model steps every 10 ms, which beats against the viewer's 60 frames a second, so the drone advances one
# step one frame and two the next and judders as it flies past. Fine steps move it nearly the same each frame.
sim.option.timestep = 0.002
model, data = build_sim(sim)
model.stat.extent = 8.0  # Start the view near the drone and the train
model.stat.center = (*center[:2], 2.0)

flight = Flight(model, "drone/x2", take_off(lap, pad + [0.0, 0.0, 0.3]))
server = open_viewer(port=args.port)
scene = show_scene(
    server,
    splat,
    FollowCamera(
        server, model, "drone/x2", distance=3.0, height=1.2, ground=terrain.ground
    ),
    follow=args.follow,
    environment="park",
)
with server.gui.add_folder("Drone"):
    speed = server.gui.add_slider(
        "Lap speed", 0.0, 3.0, 0.1, SPEED, hint="m/s; 0 hovers"
    )

clock = [0.0, 0.0]  # Time along the lap, and the sim's time at the last step


def control(data) -> None:
    scene(data)
    elapsed = data.time - clock[1]
    clock[1] = data.time
    if elapsed < 0:  # The sim was reset to the ground
        clock[0] = 0.0
    else:
        clock[0] += speed.value * elapsed
    flight(data, clock[0], speed.value)


print(f"Open http://localhost:{args.port} to watch")
run_sim(model, data, control, server)
