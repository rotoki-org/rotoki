import threading

import msgspec
import zenoh


class Node:
    def __init__(self):
        self.session = zenoh.open(zenoh.Config())

    def send(self, channel, message):
        self.session.put(channel, message)

    def receive(self, channel, handler):
        self.session.declare_subscriber(channel, handler)

    def wait(self):
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            self.session.close()


class Message(msgspec.Struct):
    """Base class for all messages."""

    def encode(self) -> bytes:
        return msgspec.msgpack.encode(self)

    def decode(self, data: bytes) -> "Message":
        return msgspec.msgpack.decode(data, type=self.__class__)
