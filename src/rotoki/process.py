import os
import subprocess
import sys
from collections.abc import Sequence

type StrPath = str | os.PathLike[str]


def compose(programs: Sequence[StrPath | Sequence[StrPath]]) -> None:
    """Run Python files as processes side by side until they all finish, stopping them all on Ctrl+C.

    Each program is a file path, or a sequence of a file path and the arguments to pass it,
    like compose(["sim.py", ["send.py", "--rate", "10"]]).
    """
    # Check every program before starting any, so a bad one doesn't leave the others running
    commands = [[sys.executable, *_command(program)] for program in programs]
    processes = [subprocess.Popen(command) for command in commands]
    try:
        for process in processes:
            process.wait()
    except KeyboardInterrupt:
        for process in processes:
            process.terminate()


def _command(program: StrPath | Sequence[StrPath]) -> list[StrPath]:
    """Returns the file path and arguments of a program given to compose."""
    if isinstance(program, (str, os.PathLike)):
        return [program]
    if not program:
        raise ValueError("A program's arguments must start with its file path")
    return list(program)
