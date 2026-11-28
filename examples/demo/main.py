"""Runs the live demo, or with --replay, replays its recording into the twin. Stop with Ctrl+C."""

import sys

from rotoki import compose

if "--replay" in sys.argv:
    compose(
        "examples/demo/replay.py",
        "examples/demo/twin.py",
    )
else:
    compose(
        "examples/demo/arm.py",
        "examples/demo/bridge.py",
        "examples/demo/commander.py",
        "examples/demo/graph.py",
        "examples/demo/recorder.py",
    )
