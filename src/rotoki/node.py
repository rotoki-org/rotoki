import threading

import zenoh

from .message import Message


class Node:
    def __init__(self):
        self.session = zenoh.open(zenoh.Config())

    def send(self, channel: str, message: Message):
        data = message.encode()
        timestamp = self.session.new_timestamp()
        self.session.put(channel, data, timestamp=timestamp)

    def receive(self, channel: str, function):
        self.session.declare_subscriber(channel, function)

    def wait(self):
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            self.session.close()
