"""Node implementation capable of sending and receiving messages using Zenoh."""

import zenoh

from .message import Message


class Node:
    def __init__(self, name: str):
        self.name = name
        self.session = zenoh.open(zenoh.Config())
        self.channels: dict[str, list[str]] = {
            "publish": [],
            "subscribe": [],
        }

    def send(self, channel: str, message: Message) -> None:
        if channel not in self.channels["publish"]:
            self.channels["publish"].append(channel)

        data = message.encode()
        timestamp = self.session.new_timestamp()
        self.session.put(channel, data, timestamp=timestamp)

    def receive(self, channel: str, function) -> None:
        if channel not in self.channels["subscribe"]:
            self.channels["subscribe"].append(channel)

        self.session.declare_subscriber(channel, function)
