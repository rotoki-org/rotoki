"""Runs the demo: 35 seconds live, then a replay of the recording on a loop. Stop with Ctrl+C."""

from rotoki import compose

compose(
    "examples/demo/arm.py",
    "examples/demo/bridge.py",
    "examples/demo/commander.py",
    "examples/demo/graph.py",
    "examples/demo/recorder.py",
)
