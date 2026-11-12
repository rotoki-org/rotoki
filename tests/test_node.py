import time
from unittest.mock import MagicMock, patch

from rotoki.message import Message
from rotoki.node import Node


@patch("rotoki.node.zenoh.open")
def test_send(mock_open):
    session = MagicMock()
    publisher = MagicMock()
    message = MagicMock(spec=Message)
    timestamp = MagicMock()

    mock_open.return_value = session
    session.declare_publisher.return_value = publisher
    session.new_timestamp.return_value = timestamp
    message.encode.return_value = b"hello"

    node = Node("sender")
    node.send("test/channel", message)

    session.declare_publisher.assert_called_once_with("test/channel")
    publisher.put.assert_called_once_with(
        b"hello",
        attachment=None,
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


@patch("rotoki.node.zenoh.open")
def test_context_manager_closes_session(mock_open):
    session = MagicMock()

    mock_open.return_value = session

    with Node("node") as node:
        assert node.active

    session.close.assert_called_once()
    assert not node.active


@patch("rotoki.node.zenoh.open")
def test_activate_restores_liveliness(mock_open):
    session = MagicMock()
    mock_open.return_value = session

    node = Node("node")
    node.deactivate()
    node.activate()

    declare_token = session.liveliness.return_value.declare_token
    assert [call.args for call in declare_token.call_args_list] == [
        ("node",),
        ("node",),
    ]
    assert node.active


@patch("rotoki.node.zenoh.open")
def test_schedule_stops_on_deactivate(mock_open):
    callback = MagicMock()

    mock_open.return_value = MagicMock()

    with Node("node") as node:
        timer = node.schedule(0.01, callback, "arg")
        time.sleep(0.05)

    calls = callback.call_count
    time.sleep(0.05)

    assert not timer.is_alive()
    assert calls > 0
    assert callback.call_count == calls
    callback.assert_called_with("arg")
