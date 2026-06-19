import msgspec


class Message(msgspec.Struct):
    """Base class for all messages."""

    def encode(self) -> bytes:
        return msgspec.msgpack.encode(self)

    def decode(self, data: bytes) -> "Message":
        return msgspec.msgpack.decode(data, type=self.__class__)
