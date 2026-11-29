"""Runs multiple processes concurrently."""

from pathlib import Path

from rotoki import compose

here = Path(__file__).parent  # Find the examples wherever rotoki is installed
compose(str(here / "schedule.py"), str(here / "receive.py"))
