"""Togglable node capable of sending and receiving messages using Zenoh."""

import threading
from collections.abc import Callable
from functools import partial
from typing import Self

import zenoh

from .message import Message


class Node:
    def __init__(
        self, name: str, active: bool | None = None, config: zenoh.Config | None = None
    ):
        self.name = name
        self.config = config
        self.session = zenoh.open(self.__new_config())
        self.active = active if active is not None else True
        self.liveliness_tokens: list[zenoh.LivelinessToken] = []
        self.publishers: dict[str, zenoh.Publisher] = {}
        self.timers: list[threading.Thread] = []
        self.stopping = threading.Event()

        if self.active:
            self.__declare_liveliness(self.name)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info) -> None:
        self.deactivate()

    def send(
        self,
        channel: str,
        message: Message | bytes,
        attachment: bytes | None = None,
    ) -> None:
        """Sends a message, or an already encoded payload, to a channel, with optional attached metadata."""
        if self.active:
            if channel not in self.publishers:
                self.publishers[channel] = self.session.declare_publisher(channel)
                self.__declare_liveliness(f"{self.name}/sends to/{channel}")
            data = message if isinstance(message, bytes) else message.encode()
            timestamp = self.session.new_timestamp()
            self.publishers[channel].put(
                data, attachment=attachment, timestamp=timestamp
            )

    def receive(self, channel: str, function: Callable[[zenoh.Sample], None]) -> None:
        if self.active:
            self.session.declare_subscriber(channel, function)
            self.__declare_liveliness(f"{self.name}/receives from/{channel}")

    def schedule(self, period: float, callback, *args) -> threading.Thread:
        """Schedules a periodic callback, on its own thread, to be executed at the specified interval in seconds."""
        callback = partial(callback, *args)
        timer = threading.Thread(
            target=self.__timer_loop, args=(period, callback), daemon=True
        )
        self.timers.append(timer)
        timer.start()
        return timer

    def spin(self) -> None:
        """Blocks until interrupted with Ctrl+C or the node is deactivated."""
        try:
            while not self.stopping.wait(0.1):
                pass
        except KeyboardInterrupt:
            pass

    def __timer_loop(self, period: float, callback: Callable[[], None]) -> None:
        while not self.stopping.is_set():
            callback()
            self.stopping.wait(period)

    def activate(self) -> None:
        if not self.active:
            self.session = zenoh.open(self.__new_config())
            self.stopping.clear()
            self.active = True

    def deactivate(self) -> None:
        if self.active:
            self.stopping.set()
            for timer in self.timers:
                if timer is not threading.current_thread():
                    timer.join()
            self.timers.clear()
            self.session.close()
            self.liveliness_tokens.clear()
            self.publishers.clear()
            self.active = False

    def __new_config(self) -> zenoh.Config:
        """A fresh copy of the node's config, since opening a session consumes it."""
        if self.config is None:
            return zenoh.Config()
        return zenoh.Config.from_json5(str(self.config))

    def __declare_liveliness(self, token_name: str):
        token = self.session.liveliness().declare_token(token_name)
        self.liveliness_tokens.append(token)
