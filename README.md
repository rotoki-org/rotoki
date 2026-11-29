Robotics tool kit to rapidly develop performant, cross-platform software.

In under 10 lines of code you can:
- [Simulate](src/rotoki/examples/showcase.py) and [view](src/rotoki/examples/view.py) over 200 existing robots, or your own
- [Plan a trajectory](src/rotoki/examples/plan.py) for a robot arm
- [Navigate](src/rotoki/examples/navigate.py) a mobile base to a goal location 
- [Send](src/rotoki/examples/send.py), [receive](src/rotoki/examples/receive.py), [graph](src/rotoki/examples/graph.py), [record](src/rotoki/examples/record.py), and [replay](src/rotoki/examples/record.py) robot data on a network
- [Compose](src/rotoki/examples/compose.py) the launch of multiple programs from a single file
- Create custom robotics [messages](src/rotoki/message.py)
- [Bridge](src/rotoki/examples/bridge.py) messages to ROS 2 (rmw_zenoh)

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/). Supports Linux, macOS, and Windows.

Try it out by running the [mobile manipulator](src/rotoki/examples/mobile_manipulator/main.py) example:

```sh
uvx --python 3.13 --from rotoki rotoki-demo
```

<details>
<summary>Run the other examples</summary>

```sh
uvx --python 3.13 --from rotoki rotoki-showcase  # A lineup of robots in the sim
uvx --python 3.13 --from rotoki rotoki-view      # Two Unitree Go2s with joint sliders and cameras
uvx --python 3.13 --from rotoki rotoki-plan      # Two Franka arms following planned trajectories
uvx --python 3.13 --from rotoki rotoki-navigate  # A Stretch 3 driving around a box to a goal
uvx --python 3.13 --from rotoki rotoki-send      # Send Position messages once
uvx --python 3.13 --from rotoki rotoki-receive   # Receive Position messages
uvx --python 3.13 --from rotoki rotoki-schedule  # Send Position messages on a schedule
uvx --python 3.13 --from rotoki rotoki-record    # Record messages, then replay them
uvx --python 3.13 --from rotoki rotoki-graph     # Write a Mermaid graph of the nodes running
uvx --python 3.13 --from rotoki rotoki-compose   # Run the schedule and receive examples together
uvx --python 3.13 --from rotoki rotoki-bridge    # Bridge messages to ROS 2 running rmw_zenohd
```

</details>

Install by running `uv init` and `uv add rotoki`. If you prefer pip, `pip install rotoki`.


