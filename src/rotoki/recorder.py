"""Node that records messages from channels and replays them back out, similar to a ROS bag."""

import pathlib
import threading
import time
from collections import deque
from collections.abc import Iterable

import msgspec
import zenoh

from .node import Node


class Record(msgspec.Struct):
    """A recorded message: seconds since recording started, its channel, and its encoded payload."""

    time: float
    channel: str
    payload: bytes

    @property
    def size(self) -> int:
        """Approximate bytes this record holds, counting its channel and payload."""
        return len(self.channel) + len(self.payload)


class Recorder(Node):
    """Records messages received on channels and replays them with their original timing.

    Keeps at most max_bytes of channels and payloads, dropping the oldest records to make room,
    or keeps everything when max_bytes is None.
    """

    def __init__(
        self,
        name: str,
        channels: str | list[str] = "**",
        active: bool | None = None,
        config: zenoh.Config | None = None,
        max_bytes: int | None = 1024**3,
    ):
        if max_bytes is not None and max_bytes <= 0:
            raise ValueError("max_bytes must be positive or None")
        super().__init__(name, active, config)
        self.max_bytes = max_bytes
        self.__lock = threading.Lock()
        self.__records: deque[Record] = deque()
        self.size = 0
        self.recording = False
        self.playing = False
        self.start_time = 0.0

        for channel in [channels] if isinstance(channels, str) else channels:
            self.receive(channel, self.__on_sample)

    @property
    def records(self) -> deque[Record]:
        """The records, oldest first. Assigning any records keeps the newest within max_bytes."""
        return self.__records

    @records.setter
    def records(self, records: Iterable[Record]) -> None:
        self.__set_records(records)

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
            records = self.__copy_records()
            # Time from the first record, which is later than the recording's start once old ones drop
            first_time = records[0].time if records else 0.0
            start = time.monotonic()
            for record in records:
                delay = start + (record.time - first_time) / speed - time.monotonic()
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
        pathlib.Path(file_path).write_bytes(
            msgspec.msgpack.encode(self.__copy_records())
        )

    def load(self, file_path: str) -> None:
        """Loads records from a MessagePack file, replacing any current records and keeping the newest within max_bytes."""
        self.records = msgspec.msgpack.decode(
            pathlib.Path(file_path).read_bytes(), type=list[Record]
        )

    def __on_sample(self, sample: zenoh.Sample) -> None:
        if self.recording:
            with self.__lock:
                self.__append(
                    Record(
                        time=time.monotonic() - self.start_time,
                        channel=str(sample.key_expr),
                        payload=sample.payload.to_bytes(),
                    )
                )

    def __copy_records(self) -> list[Record]:
        with self.__lock:
            return list(self.__records)

    def __set_records(self, records: Iterable[Record]) -> None:
        with self.__lock:
            self.__records = deque()
            self.size = 0
            for record in records:
                self.__append(record)

    def __append(self, record: Record) -> None:
        """Adds a record, dropping the oldest ones past max_bytes. Call while holding the lock."""
        if self.max_bytes is not None and record.size > self.max_bytes:
            return  # Larger than the whole limit, so keeping it would drop everything else
        self.__records.append(record)
        self.size += record.size
        while self.max_bytes is not None and self.size > self.max_bytes:
            self.size -= self.__records.popleft().size
