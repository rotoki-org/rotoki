"""Records the arm's joint states while it carries the cube there and back to recording.msgpack in the current directory, then replays them on a loop."""

import threading
import time
from contextlib import suppress

from rotoki import Recorder

placements = threading.Semaphore(0)

with Recorder("recorder", "joint_states") as recorder:
    recorder.receive("placed", lambda sample: placements.release())
    time.sleep(5)  # Give the arm time to load before recording
    recorder.record()
    # Stop once the cube is back where it started, so the replay loops without a pause
    for _ in range(2):
        placements.acquire(timeout=60)
    recorder.stop()
    recorder.save("recording.msgpack")
    print(f"recorder: saved {len(recorder.records)} messages, now replaying")
    recorder.send("replay", b"")
    with suppress(KeyboardInterrupt):
        recorder.play(loop=True)
