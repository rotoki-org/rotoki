from unittest.mock import MagicMock, patch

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

    assert recorder.records == records
