"""Node that records messages from channels and replays them back out, similar to a ROS bag."""

import pathlib
import time

import msgspec
import zenoh

from .node import Node


class Record(msgspec.Struct):
    """A recorded message: seconds since recording started, its channel, and its encoded payload."""

    time: float
    channel: str
    payload: bytes


class Recorder(Node):
    """Records messages received on channels and replays them with their original timing."""

    def __init__(
        self,
        name: str,
        channels: str | list[str] = "**",
        active: bool | None = None,
        config: zenoh.Config | None = None,
    ):
        super().__init__(name, active, config)
        self.records: list[Record] = []
        self.recording = False
        self.playing = False
        self.start_time = 0.0

        for channel in [channels] if isinstance(channels, str) else channels:
            self.receive(channel, self.__on_sample)

    def record(self) -> None:
        """Starts recording, discarding any previous records."""
        self.records = []
        self.start_time = time.monotonic()
        self.recording = True

    def stop(self) -> None:
        """Stops recording and playing."""
        self.recording = False
        self.playing = False

    def play(self, speed: float = 1.0, loop: bool = False) -> None:
        """Sends the records back out with their original timing, scaled by speed, blocking until done."""
        self.recording = False
        self.playing = True

        while self.playing:
            start = time.monotonic()
            for record in list(self.records):
                delay = start + record.time / speed - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                if not self.playing:
                    return
                self.send(record.channel, record.payload)
            if not loop:
                break

        self.playing = False

    def save(self, file_path: str) -> None:
        """Saves the records to a MessagePack file."""
        pathlib.Path(file_path).write_bytes(msgspec.msgpack.encode(self.records))

    def load(self, file_path: str) -> None:
        """Loads records from a MessagePack file, replacing any current records."""
        self.records = msgspec.msgpack.decode(
            pathlib.Path(file_path).read_bytes(), type=list[Record]
        )

    def __on_sample(self, sample: zenoh.Sample) -> None:
        if self.recording:
            self.records.append(
                Record(
                    time=time.monotonic() - self.start_time,
                    channel=str(sample.key_expr),
                    payload=sample.payload.to_bytes(),
                )
            )
