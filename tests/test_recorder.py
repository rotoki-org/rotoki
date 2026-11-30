from unittest.mock import MagicMock, patch

import pytest

from rotoki.recorder import Record, Recorder


def make_sample(channel: str, payload: bytes) -> MagicMock:
    sample = MagicMock()
    sample.key_expr = channel
    sample.payload.to_bytes.return_value = payload
    return sample


@patch("rotoki.node.zenoh.open")
def test_record_only_while_recording(mock_open):
    session = MagicMock()
    mock_open.return_value = session

    recorder = Recorder("recorder", "test/channel")
    callback = session.declare_subscriber.call_args.args[1]

    callback(make_sample("test/channel", b"ignored"))
    recorder.record()
    callback(make_sample("test/channel", b"hello"))
    recorder.stop()
    callback(make_sample("test/channel", b"ignored"))

    assert [(r.channel, r.payload) for r in recorder.records] == [
        ("test/channel", b"hello")
    ]


@patch("rotoki.node.zenoh.open")
def test_play(mock_open):
    session = MagicMock()
    publisher = MagicMock()
    mock_open.return_value = session
    session.declare_publisher.return_value = publisher

    recorder = Recorder("recorder", [])
    recorder.records = [
        Record(time=0.0, channel="test/channel", payload=b"a"),
        Record(time=0.01, channel="test/channel", payload=b"b"),
    ]
    recorder.play(speed=2.0)

    assert [call.args[0] for call in publisher.put.call_args_list] == [b"a", b"b"]
    assert not recorder.playing


@patch("rotoki.node.zenoh.open")
def test_save_and_load(mock_open, tmp_path):
    mock_open.return_value = MagicMock()
    records = [Record(time=0.5, channel="test/channel", payload=b"hello")]
    file_path = str(tmp_path / "recording.msgpack")

    recorder = Recorder("recorder", [])
    recorder.records = records
    recorder.save(file_path)
    recorder.records = []
    recorder.load(file_path)

    assert list(recorder.records) == records


@patch("rotoki.node.zenoh.open")
def test_record_drops_oldest_past_max_bytes(mock_open):
    session = MagicMock()
    mock_open.return_value = session

    # Each record is a 1-byte channel and a 9-byte payload, so 10 bytes
    recorder = Recorder("recorder", "c", max_bytes=25)
    callback = session.declare_subscriber.call_args.args[1]
    recorder.record()
    for payload in [b"000000001", b"000000002", b"000000003"]:
        callback(make_sample("c", payload))

    assert [r.payload for r in recorder.records] == [b"000000002", b"000000003"]
    assert recorder.size == 20


@patch("rotoki.node.zenoh.open")
def test_record_skips_a_message_larger_than_max_bytes(mock_open):
    session = MagicMock()
    mock_open.return_value = session

    recorder = Recorder("recorder", "c", max_bytes=10)
    callback = session.declare_subscriber.call_args.args[1]
    recorder.record()
    callback(make_sample("c", b"small"))
    callback(make_sample("c", b"far too large for the limit"))

    assert [r.payload for r in recorder.records] == [b"small"]


@patch("rotoki.node.zenoh.open")
def test_record_keeps_everything_without_max_bytes(mock_open):
    session = MagicMock()
    mock_open.return_value = session

    recorder = Recorder("recorder", "c", max_bytes=None)
    callback = session.declare_subscriber.call_args.args[1]
    recorder.record()
    for _ in range(1000):
        callback(make_sample("c", b"x" * 1000))

    assert len(recorder.records) == 1000


@patch("rotoki.node.zenoh.open")
def test_play_starts_from_the_first_record(mock_open):
    session = MagicMock()
    mock_open.return_value = session

    # Records that remain after older ones were dropped, long after recording started
    recorder = Recorder("recorder", [])
    recorder.records = [
        Record(time=60.0, channel="test/channel", payload=b"a"),
        Record(time=60.01, channel="test/channel", payload=b"b"),
    ]
    with patch("rotoki.recorder.time.sleep") as sleep:
        recorder.play()

    assert all(call.args[0] < 1.0 for call in sleep.call_args_list)


@patch("rotoki.node.zenoh.open")
def test_load_keeps_the_newest_within_max_bytes(mock_open, tmp_path):
    mock_open.return_value = MagicMock()
    file_path = str(tmp_path / "recording.msgpack")
    writer = Recorder("writer", [], max_bytes=None)
    writer.records = [
        Record(time=i, channel="c", payload=b"123456789") for i in range(5)
    ]
    writer.save(file_path)

    reader = Recorder("reader", [], max_bytes=20)
    reader.load(file_path)

    assert [r.time for r in reader.records] == [3, 4]
    assert reader.size == 20


@pytest.mark.parametrize("max_bytes", [0, -1])
@patch("rotoki.node.zenoh.open")
def test_max_bytes_must_be_positive(mock_open, max_bytes):
    mock_open.return_value = MagicMock()
    with pytest.raises(ValueError):
        Recorder("recorder", [], max_bytes=max_bytes)
