"""Examples to read and copy, also runnable as commands like `rotoki-showcase` once installed."""

import runpy


def _run(example: str) -> None:
    """Run an example module as if it were launched directly."""
    runpy.run_module(f"rotoki.examples.{example}", run_name="__main__")


def showcase() -> None:
    _run("showcase")


def view() -> None:
    _run("view")


def plan() -> None:
    _run("plan")


def navigate() -> None:
    _run("navigate")


def send() -> None:
    _run("send")


def receive() -> None:
    _run("receive")


def schedule() -> None:
    _run("schedule")


def record() -> None:
    _run("record")


def graph() -> None:
    _run("graph")


def compose() -> None:
    _run("compose")


def bridge() -> None:
    _run("bridge")
