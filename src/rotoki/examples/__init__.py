"""Examples to read and copy, also runnable as commands like `rotoki-showcase` once installed."""

import runpy


def _run(example: str) -> None:
    """Run an example module as if it were launched directly."""
    runpy.run_module(f"rotoki.examples.{example}", run_name="__main__")


def showcase() -> None:
    _run("simulation.showcase")


def view() -> None:
    _run("visualization.view")


def plan() -> None:
    _run("simulation.plan")


def navigate() -> None:
    _run("simulation.navigate")


def splat_truck() -> None:
    _run("splat_environment.truck")


def splat_playroom() -> None:
    _run("splat_environment.playroom")


def splat_train() -> None:
    _run("splat_environment.train")


def send() -> None:
    _run("communication.send")


def receive() -> None:
    _run("communication.receive")


def record() -> None:
    _run("communication.record")


def bridge() -> None:
    _run("communication.bridge")
