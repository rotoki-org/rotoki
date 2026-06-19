import threading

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
