Robotics tool kit to rapidly develop performant, cross-platform software.

In under 10 lines of code you can:
- [Simulate](examples/showcase.py) and [view](examples/view.py) over 200 existing robots, or your own
- [Plan a trajectory](examples/plan.py) for a robot arm
- [Navigate](examples/navigate.py) a mobile base to a goal location 
- [Send](examples/send.py), [receive](examples/receive.py), [graph](examples/graph.py), [record](examples/record.py), and [replay](examples/record.py) robot data on a network
- [Compose](examples/compose.py) the launch of multiple programs from a single file
- Create custom robotics [messages](src/rotoki/message.py)
- [Bridge](examples/bridge.py) messages to ROS 2 (rmw_zenoh)

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/). Supports Linux, macOS, and Windows.

Try it out by running the [mobile manipulator](src/rotoki/examples/mobile_manipulator/main.py) example:

```sh
uvx --python 3.13 --from rotoki rotoki-demo
```

Install by running `uv init` and `uv add rotoki`. If you prefer pip, `pip install rotoki`.


