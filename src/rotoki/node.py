"""Togglable node capable of sending and receiving messages using Zenoh."""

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
                self.__declare_liveliness(f"{self.name}/publishes/{channel}")
            data = message.encode()
            timestamp = self.session.new_timestamp()
            self.publishers[channel].put(data, timestamp=timestamp)

    def receive(self, channel: str, function) -> None:
        if self.active:
            self.session.declare_subscriber(channel, function)
            self.__declare_liveliness(f"{self.name}/subscribes/{channel}")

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

    def __declare_liveliness(self, token_name: str):
        self.liveliness_tokens.append(
            self.session.liveliness().declare_token(token_name)
        )
