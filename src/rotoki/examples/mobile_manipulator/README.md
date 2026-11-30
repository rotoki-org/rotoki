# Mobile manipulator

A TidyBot that carries a cube between two tables, then replays its recording on a loop. Run it with `rotoki-demo`.

- `main.py` runs the other programs here at once, as separate processes
- `sim.py` simulates the TidyBot, picking up the cube and carrying it to each goal it receives, with a wrist camera, planned paths, and a Teleop Mode to drive it yourself
- `commander.py` sends goals that carry the cube back and forth between the tables
- `recorder.py` records the TidyBot's joint states for two trips to `recording.msgpack` in the current directory, then replays them on a loop
- `bridge.py` bridges joint states and goal poses to ROS 2, which needs `ros2 run rmw_zenoh_cpp rmw_zenohd` running
