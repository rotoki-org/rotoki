"""Togglable node capable of sending and receiving messages using Zenoh."""

import asyncio
from collections.abc import Callable
from functools import partial

import zenoh

from .message import Message


class Node:
    def __init__(
        self, name: str, active: bool | None = None, config: zenoh.Config | None = None
    ):
        self.name = name
        self.session = zenoh.open(config if config is not None else zenoh.Config())
        self.active = active if active is not None else True
        self.liveliness_tokens: list[zenoh.LivelinessToken] = []
        self.publishers: dict[str, zenoh.Publisher] = {}
        self.timers: set[asyncio.Task] = set()

        if self.active:
            self.__declare_liveliness(self.name)

    def send(self, channel: str, message: Message | bytes) -> None:
        """Sends a message, or an already encoded payload, to a channel."""
        if self.active:
            if channel not in self.publishers:
                self.publishers[channel] = self.session.declare_publisher(channel)
                self.__declare_liveliness(f"{self.name}/sends to/{channel}")
            data = message if isinstance(message, bytes) else message.encode()
            timestamp = self.session.new_timestamp()
            self.publishers[channel].put(data, timestamp=timestamp)

    def receive(self, channel: str, function: Callable[[zenoh.Sample], None]) -> None:
        if self.active:
            self.session.declare_subscriber(channel, function)
            self.__declare_liveliness(f"{self.name}/receives from/{channel}")

    def schedule(self, period: float, callback, *args) -> asyncio.Task:
        """Schedules a periodic callback to be executed at the specified interval in seconds."""
        callback = partial(callback, *args)
        task = asyncio.create_task(self.__timer_loop(period, callback))
        self.timers.add(task)
        task.add_done_callback(self.timers.discard)
        return task

    async def __timer_loop(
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

    def __declare_liveliness(self, token_name: str):
        token = self.session.liveliness().declare_token(token_name)
        self.liveliness_tokens.append(token)
