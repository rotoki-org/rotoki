from unittest.mock import MagicMock, patch

from rotoki.message import Message
from rotoki.node import Node


@patch("rotoki.node.zenoh.open")
def test_send(mock_open):
    session = MagicMock()
    message = MagicMock(spec=Message)
    timestamp = MagicMock()

    mock_open.return_value = session
    message.encode.return_value = b"hello"
    session.new_timestamp.return_value = timestamp

    node = Node("sender")
    node.send("test/channel", message)

    message.encode.assert_called_once_with()
    session.new_timestamp.assert_called_once_with()
    session.put.assert_called_once_with(
        "test/channel",
        b"hello",
        timestamp=timestamp,
    )


@patch("rotoki.node.zenoh.open")
def test_receive(mock_open):
    session = MagicMock()
    callback = MagicMock()

    mock_open.return_value = session

    node = Node("receiver")
    node.receive("test/channel", callback)

    session.declare_subscriber.assert_called_once_with(
        "test/channel",
        callback,
    )
