import threading

import zenoh


class Node:
    def __init__(self):
        self.session = zenoh.open(zenoh.Config())

    def send(self, key_expr, payload):
        self.session.put(key_expr, payload)

    def receive(self, key_expr, handler):
        self.session.declare_subscriber(key_expr, handler)

    def wait(self):
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            self.session.close()
