"""Togglable node capable of sending and receiving messages using Zenoh."""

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
        graph: list[tuple[str, str, str]] = []

        for reply in self.session.liveliness().get("**"):
            sample = reply.ok
            if sample:
                key = str(sample.key_expr)
                parts = key.split("/")
                if len(parts) == 3:
                    node, direction, channel = parts
                    graph.append((node, direction, channel))

        if mermaid_path is not None:
            publishers = {
                channel: node
                for node, direction, channel in graph
                if direction == "sends to"
            }

            subscribers = {
                channel: node
                for node, direction, channel in graph
                if direction == "receives from"
            }

            mermaid_lines = ["```mermaid", "graph TD"]

            for channel, publisher in publishers.items():
                if channel in subscribers:
                    subscriber = subscribers[channel]
                    mermaid_lines.append(f"    {publisher} -->|{channel}| {subscriber}")

            mermaid_lines.append("```")

            path = Path(mermaid_path)
            path.write_text("\n".join(mermaid_lines))
            print(f"Mermaid diagram written to {path.absolute()}")

        return sorted(graph)

    def __declare_liveliness(self, token_name: str):
        token = self.session.liveliness().declare_token(token_name)
        self.liveliness_tokens.append(token)
