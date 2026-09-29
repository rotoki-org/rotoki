"""Records Position messages from examples/send.py on channel_0, then replays them. Run examples/receive.py to see the replay."""

from rotoki import Recorder

recorder = Recorder("recorder", "channel_0")
recorder.record()
input("Recording, run examples/send.py then press Enter to replay...")
recorder.stop()
recorder.play()
