"""Carries the cube there and back, then replays the recording on a loop. Stop with Ctrl+C."""

from pathlib import Path

from rotoki import compose


def main() -> None:
    here = Path(__file__).parent
    programs = ["sim.py", "bridge.py", "commander.py", "recorder.py"]
    compose(*[str(here / program) for program in programs])


if __name__ == "__main__":
    main()
