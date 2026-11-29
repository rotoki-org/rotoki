"""Records messages sent on any channel, then replays them. Run `rotoki-receive` to see the replay."""

from rotoki import Recorder

with Recorder("recorder") as recorder:
    recorder.record()
    input("Recording, run an example that sends data and press Enter to replay...")
    recorder.stop()
    recorder.play()
