# Splat environment

Robots simulated in MuJoCo inside Gaussian splats of real places, shown in a web viewer at http://localhost:8080. Each scene downloads its splat once, to `~/.cache/rotoki/splats`, levels it, gives the sim collision terrain taken from it, and lights the robot to match it.

- `truck.py`: a Unitree Go2 trotting a loop around a truck on a street (Tanks and Temples, 510 MB). Pick Drive in the Go2 folder to steer it with sliders instead
- `playroom.py`: a Hello Robot Stretch 3 tidying a children's playroom (Deep Blending, 475 MB). It drives around the furniture to a cube on the floor, picks it up, and drops it in a basket, and then a child takes it out again. Shift+click the floor to put the cube there, or press Toss the cube in the Stretch folder
- `train.py`: a Skydio X2 drone flying an inspection lap around a locomotive (Tanks and Temples, 270 MB), low along its sides and up over its ends. Set its speed, or 0 to hover, in the Drone folder

To use your own capture, pass a `.ply` from 3D Gaussian splatting and its scale in meters per splat unit:

```sh
uvx --python 3.13 --from rotoki rotoki-splat-truck --ply scene.ply --scale 1.0  # The Go2, driven with sliders
uvx --python 3.13 --from rotoki rotoki-splat-playroom --ply room.ply --scale 1.0  # The Stretch, from the middle, with a basket on open floor
uvx --python 3.13 --from rotoki rotoki-splat-train --ply site.ply --scale 1.0  # The drone, around the middle
uvx --python 3.13 --from rotoki rotoki-splat-truck --flat  # Collide with flat ground instead of terrain
```

The collision terrain is hidden; tick geom group 3 in the viewer's Groups tab to see it. Leave the viewer's own Track camera off with the follow camera on. Cameras added with `add_sim_camera` are rendered by MuJoCo, which doesn't draw the splat.
