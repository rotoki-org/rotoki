"""Records 30 seconds of the arm's joint states to recording.msgpack, then tells the arm to replay them and plays them on a loop."""

import time
from contextlib import suppress
from pathlib import Path

from rotoki import Recorder

with Recorder("recorder", "joint_states") as recorder:
    time.sleep(5)  # Give the arm time to load before recording
    recorder.record()
    time.sleep(30)
    recorder.stop()
    recorder.save(str(Path(__file__).parent / "recording.msgpack"))
    print(f"recorder: saved {len(recorder.records)} messages, now replaying")
    recorder.send("replay", b"")
    with suppress(KeyboardInterrupt):
        recorder.play(loop=True)
