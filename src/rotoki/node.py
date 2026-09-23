"""Node implementation capable of sending and receiving messages using Zenoh."""

import zenoh

from .message import Message


class Node:
    def __init__(self):
        self.session = zenoh.open(zenoh.Config())

    def send(self, channel: str, message: Message) -> None:
        data = message.encode()
        timestamp = self.session.new_timestamp()
        self.session.put(channel, data, timestamp=timestamp)

    def receive(self, channel: str, function) -> None:
        self.session.declare_subscriber(channel, function)
