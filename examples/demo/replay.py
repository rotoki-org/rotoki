"""Replays recording.msgpack on a loop until interrupted with Ctrl+C."""

from pathlib import Path

from rotoki import Recorder

with Recorder("replay", []) as recorder:
    recorder.load(str(Path(__file__).parent / "recording.msgpack"))
    recorder.play(loop=True)
