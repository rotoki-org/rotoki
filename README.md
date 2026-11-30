Robotics tool kit to rapidly develop performant, cross-platform software.

In under 10 lines of code you can:
- [Simulate](src/rotoki/examples/simulation/plan.py) and [view](src/rotoki/examples/visualization/view.py) over 200 existing robots, or your own
- [Plan a trajectory](src/rotoki/examples/simulation/plan.py) for a robot arm
- [Navigate](src/rotoki/examples/simulation/navigate.py) a mobile base to a goal location 
- [Send](src/rotoki/examples/communication/send.py), [receive](src/rotoki/examples/communication/receive.py), [record](src/rotoki/examples/communication/record.py), [replay](src/rotoki/examples/communication/record.py), and [graph](src/rotoki/examples/visualization/view.py) robot data on a network
- [Compose](src/rotoki/examples/communication/main.py) the launch of multiple programs from a single file
- Create custom robotics [messages](src/rotoki/message.py)
- [Bridge](src/rotoki/examples/communication/bridge.py) messages to ROS 2 (rmw_zenoh)

Try it out by running the [mobile manipulator](src/rotoki/examples/mobile_manipulator/main.py) example:

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/). Supports Linux, macOS, and Windows.

> [!NOTE]
> On Windows, trajectory planning and navigation are unavailable because [OMPL](https://pypi.org/project/ompl/) has no Windows builds on PyPI. This includes `rotoki-demo`, `rotoki-plan`, and `rotoki-navigate`. Run them on Linux, macOS, or [WSL](https://learn.microsoft.com/windows/wsl/install). Everything else works on Windows.
```sh
uvx --python 3.13 --from rotoki rotoki-demo
```

<details>
<summary>Run the other examples</summary>

```sh
uvx --python 3.13 --from rotoki rotoki-showcase     # A lineup of robots in the sim
uvx --python 3.13 --from rotoki rotoki-view         # Two Unitree Go2s with joint sliders, cameras, and a network graph
uvx --python 3.13 --from rotoki rotoki-plan         # Two Franka arms following planned trajectories
uvx --python 3.13 --from rotoki rotoki-navigate     # A Stretch 3 driving around a box to a goal
uvx --python 3.13 --from rotoki rotoki-communicate  # Send, receive, record, and replay messages
uvx --python 3.13 --from rotoki rotoki-bridge       # Bridge messages to ROS 2 running rmw_zenohd
```

</details>

Browse the [examples](src/rotoki/examples/) by topic, each with a README describing its files.

Add to your uv project by running `uv add rotoki`


