"""Togglable node capable of sending and receiving messages using Zenoh."""

import asyncio
from collections.abc import Callable
from functools import partial
from pathlib import Path

import zenoh

from .message import Message


class Node:
    def __init__(self, name: str, active: bool | None = None):
        self.name = name
        self.session = zenoh.open(zenoh.Config())
        self.active = active if active is not None else True
        self.liveliness_tokens: list[zenoh.LivelinessToken] = []
        self.publishers: dict[str, zenoh.Publisher] = {}
        self.timers: set[asyncio.Task] = set()

        if self.active:
            self.__declare_liveliness(self.name)

    def send(self, channel: str, message: Message) -> None:
        if self.active:
            if channel not in self.publishers:
                self.publishers[channel] = self.session.declare_publisher(channel)
                self.__declare_liveliness(f"{self.name}/sends to/{channel}")
            data = message.encode()
            timestamp = self.session.new_timestamp()
            self.publishers[channel].put(data, timestamp=timestamp)

    def receive(self, channel: str, function) -> None:
        if self.active:
            self.session.declare_subscriber(channel, function)
            self.__declare_liveliness(f"{self.name}/receives from/{channel}")

    def schedule(self, period: float, callback, *args) -> asyncio.Task:
        """Schedules a periodic callback to be executed at the specified interval in seconds."""
        callback = partial(callback, *args)
        task = asyncio.create_task(self._timer_loop(period, callback))
        self.timers.add(task)
        task.add_done_callback(self.timers.discard)
        return task

    async def _timer_loop(
        self,
        period: float,
        callback: Callable[[], None],
    ) -> None:
        while True:
            callback()
            await asyncio.sleep(period)

    def activate(self) -> None:
        if not self.active:
            self.session = zenoh.open(zenoh.Config())
            self.active = True

    def deactivate(self) -> None:
        if self.active:
            self.session.close()
            self.liveliness_tokens.clear()
            self.publishers.clear()
            self.active = False

    def graph(self, mermaid_path: str | None = None) -> list[tuple[str, str, str]]:
        """Returns a graph of node connections in the Zenoh network. Optionally output a Mermaid diagram."""
        edges = self.__get_edges()

        if mermaid_path is not None:
            self.__write_mermaid(edges, mermaid_path)

        return edges

    def __get_edges(self) -> list[tuple[str, str, str]]:
        edges: list[tuple[str, str, str]] = []
        for reply in self.session.liveliness().get("**"):
            sample = reply.ok
            if not sample:
                continue

            parts = str(sample.key_expr).split("/")
            if len(parts) == 3:
                node, direction, channel = parts
                edges.append((node, direction, channel))

        return sorted(edges)

    def __write_mermaid(
        self, edges: list[tuple[str, str, str]], mermaid_path: str
    ) -> None:
        publishers: dict[str, list[str]] = {}
        subscribers: dict[str, list[str]] = {}

        for node, direction, channel in edges:
            if direction == "sends to":
                publishers.setdefault(channel, []).append(node)
            elif direction == "receives from":
                subscribers.setdefault(channel, []).append(node)

        lines = ["```mermaid", "graph TD"]

        # Define channels as hexagonal nodes.
        channels = publishers.keys() | subscribers.keys()
        for channel in channels:
            lines.append(f"    {channel}{{{{{channel}}}}}")

        # Connect publishers -> channels.
        for channel, publisher_nodes in publishers.items():
            for publisher in publisher_nodes:
                lines.append(f"    {publisher} --> {channel}")

        # Connect channels -> subscribers.
        for channel, subscriber_nodes in subscribers.items():
            for subscriber in subscriber_nodes:
                lines.append(f"    {channel} --> {subscriber}")

        lines.append("```")

        path = Path(mermaid_path)
        path.write_text("\n".join(lines))
        print(f"Mermaid diagram written to {path.absolute()}")

    def __declare_liveliness(self, token_name: str):
        token = self.session.liveliness().declare_token(token_name)
        self.liveliness_tokens.append(token)
