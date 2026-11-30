# Communication

Nodes that send and receive messages over the network. Run `rotoki-communicate` to send, receive, record, and replay together.

- `main.py` runs the send, receive, and record examples at once, as separate processes
- `send.py` sends Position messages to two channels on a schedule
- `receive.py` prints the Position messages it receives on those channels
- `record.py` records messages on every channel, then replays them when you press Enter
- `bridge.py` bridges messages to and from ROS 2, which needs `ros2 run rmw_zenoh_cpp rmw_zenohd` running
