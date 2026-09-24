"""Runs multiple processes concurrently."""

from rotoki import Process, compose

compose(
    Process("examples/schedule.py"),
    Process("examples/receive.py"),
)
