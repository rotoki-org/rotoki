"""Simulate a Hello Robot Stretch 3 tidying a cube into a basket in a children's playroom in a Gaussian splat. Hit Ctrl+C
to stop.

It drives routes around the furniture to the cube, picks it up, and drops it in the basket, and then a child takes it
out again. Shift+click the floor to put the cube there. Pass --ply to use your own indoor 3D Gaussian splatting .ply
instead, with --scale in meters per splat unit.
"""

import numpy as np

from rotoki import (
    add_paths,
    add_sim_box,
    add_sim_robot,
    build_sim,
    open_sim,
    open_viewer,
    run_sim,
)
from rotoki.examples.splat_environment.camera import FollowCamera
from rotoki.examples.splat_environment.lighting import ContactShadows
from rotoki.examples.splat_environment.route import FloorMap
from rotoki.examples.splat_environment.scene import (
    add_scene_terrain,
    load_scene,
    scene_arguments,
    show_scene,
)
from rotoki.examples.splat_environment.splat import remove_floor
from rotoki.examples.splat_environment.stretch import (
    Stretch,
    add_basket,
    basket_spot,
    with_basket,
)

SCALE = 0.33  # Meters per splat unit, from the children's table and chairs
TERRAIN_SIZE = 2.5  # Half the width of the collision terrain, in m, taking in the room
RESOLUTION = 0.05  # The terrain's cells, in m, fine enough for gaps between furniture
RADIUS = 0.25  # How far the base's center keeps from things, in m: its half diagonal
START = (0.0, 0.0)  # Open floor in the middle of the room
CUBE = (-0.3, 0.4)  # Where the cube starts, on the floor
CUBE_SIZE = 0.025  # Half its width, in m: a 5 cm toy block

args = scene_arguments(__doc__.splitlines()[0], "playroom").parse_args()
splat = load_scene(args, "playroom", SCALE, crop_radius=10.0)

sim = open_sim()
remove_floor(sim)  # The viewer draws it as a grid over the splat's floor
terrain = add_scene_terrain(sim, splat, TERRAIN_SIZE, args.flat, resolution=RESOLUTION)
open_floor = FloorMap(terrain.heights, terrain.half_size, RADIUS, START)
x, y = basket_spot(open_floor, START)
basket = (x, y, terrain.ground(x, y))
add_basket(sim, basket)
cube = open_floor.nearest_free(*CUBE)
add_sim_box(
    sim,
    "cube",
    (*cube, terrain.ground(*cube) + CUBE_SIZE + 0.001),
    (CUBE_SIZE,) * 3,
    (0.85, 0.15, 0.15, 1.0),
    mass=0.05,
)
add_sim_robot(sim, "hello_robot_stretch_3", "stretch", (*START, terrain.ground(*START)))
model, data = build_sim(sim)
# Start the view near the robot rather than taking in the whole terrain
model.stat.extent = 2.0
model.stat.center = (*START, 0.6)
floor = FloorMap(
    with_basket(terrain.heights, terrain.half_size, basket),
    terrain.half_size,
    RADIUS,
    START,
)

server = open_viewer(port=args.port)
scene = show_scene(
    server,
    splat,
    FollowCamera(
        server,
        model,
        "stretch/base_link",
        distance=1.6,
        height=1.0,
        look_height=0.6,
        ground=terrain.ground,
    ),
    ContactShadows(
        server, model, "stretch/base_link", terrain.ground, footprint=(0.45, 0.42)
    ),
    follow=args.follow,
    environment="apartment",
)
paths = add_paths(server)
with server.gui.add_folder("Stretch"):
    status = server.gui.add_markdown("")
    toss = server.gui.add_button(
        "Toss the cube", hint="Put the cube somewhere else on the floor"
    )


def say(text: str) -> None:
    status.content = text


def show_route(points: np.ndarray) -> None:
    paths.draw("route", np.c_[points, np.full(len(points), 0.08)], (0, 150, 255))


stretch = Stretch(
    model, data, "stretch", "cube", basket, floor, terrain.ground, say, show_route
)


@toss.on_click
def _(_) -> None:
    for _ in range(50):
        spot = floor.random_free(stretch.rng)
        if np.linalg.norm(spot - np.array(basket[:2])) > 0.8:
            stretch.put_cube(*spot)
            return


@server.scene.on_click(modifier="shift")
def _(event) -> None:
    origin, direction = np.array(event.ray_origin), np.array(event.ray_direction)
    if direction[2] >= 0:
        return  # Pointing up, away from the floor
    point = origin - origin[2] / direction[2] * direction
    stretch.put_cube(*point[:2])


def control(data) -> None:
    scene(data)
    stretch(data)


print(
    f"Open http://localhost:{args.port} to watch, and Shift+click the floor to put the cube there"
)
run_sim(model, data, control, server)
