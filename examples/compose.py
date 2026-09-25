"""Runs multiple processes concurrently."""

from rotoki import compose

compose("examples/schedule.py", "examples/receive.py")
