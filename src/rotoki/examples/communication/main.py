"""Sends data from one process to another, records it, and replays."""

from pathlib import Path

from rotoki import compose


def main() -> None:
    here = Path(__file__).parent
    programs = ["receive.py", "record.py", "send.py"]
    compose([here / program for program in programs])


if __name__ == "__main__":
    main()
