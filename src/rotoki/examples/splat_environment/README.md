# Splat environment

Robots simulated in MuJoCo inside Gaussian splats of real places, shown in a web viewer at http://localhost:8080. Each scene downloads its splat once, to `~/.cache/rotoki/splats`, levels it, gives the sim collision terrain taken from it, and lights the robot to match it.

- `truck.py`: a Unitree Go2 trotting a loop around a truck on a street (Tanks and Temples, 510 MB). Pick Drive in the Go2 folder to steer it with sliders instead
- `playroom.py`: a Hello Robot Stretch 3 tidying a children's playroom (Deep Blending, 475 MB). It drives around the furniture to a cube on the floor, picks it up, and drops it in a basket, and then a child takes it out again. Shift+click the floor to put the cube there, or press Toss the cube in the Stretch folder
- `train.py`: a Skydio X2 drone flying an inspection lap around a locomotive (Tanks and Temples, 270 MB), low along its sides and up over its ends. Set its speed, or 0 to hover, in the Drone folder

What they share:

- `scene.py` has their command line, loads a scene and its terrain, and shows it with a Scene folder to hide the splat and turn on the follow camera
- `splat.py` loads a 3D Gaussian splatting `.ply`, levels it so its floor is at z = 0, shows it in the viewer, and turns it into a MuJoCo heightfield, or flat ground
- `lighting.py` lights the robot like the place: it swaps the viewer's studio lights for soft light in the colours of the splat's sky, or ceiling, and floor, and puts soft shadows under the robot. The shadows are dark Gaussians, since the splat can't show a mesh's shadow
- `camera.py` is a chase camera that keeps the view behind the robot as it moves and turns, coming in closer when a wall would hide it. Tick Follow camera in the Scene folder, or pass `--follow`

And how each robot moves:

- `gait.py` is a trotting gait for the Go2's torque motors, with a follower that steers it through waypoints
- `stretch.py` picks the cube up and puts it in the basket: the Stretch parks beside the cube, square to it, lines its fingers up over it, and reaches across
- `route.py` plans routes for a wheeled base across the height map's floor with A*, which rotoki's `drive_route` follows
- `drone.py` flies a quadrotor along a path by setting its rotors' thrusts, and has the inspection lap and a take-off

To use your own capture, pass a `.ply` from 3D Gaussian splatting and its scale in meters per splat unit, which a capture can't know:

```sh
uvx --python 3.13 --from rotoki rotoki-splat-truck --ply scene.ply --scale 1.0  # The Go2, driven with sliders
uvx --python 3.13 --from rotoki rotoki-splat-playroom --ply room.ply --scale 1.0  # The Stretch, from the middle, with a basket on open floor
uvx --python 3.13 --from rotoki rotoki-splat-train --ply site.ply --scale 1.0  # The drone, around the middle
uvx --python 3.13 --from rotoki rotoki-splat-truck --flat  # Collide with flat ground instead of terrain
```

The collision terrain is hidden; tick geom group 3 in the viewer's Groups tab to see it. Leave the viewer's own Track camera off with the follow camera on. Cameras added with `add_sim_camera` are rendered by MuJoCo, which doesn't draw the splat.
