"""Records the first 30 seconds of goals and joint states to recording.msgpack, for main.py --replay."""

import time
from pathlib import Path

from rotoki import Recorder

with Recorder("recorder", ["goal", "joint_states"]) as recorder:
    recorder.record()
    time.sleep(30)
    recorder.stop()
    recorder.save(str(Path(__file__).parent / "recording.msgpack"))
    print(f"recorder: saved {len(recorder.records)} messages")
