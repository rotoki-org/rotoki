import os
import subprocess
import sys
from collections.abc import Sequence


def compose(file_paths: Sequence[str | os.PathLike[str]]) -> None:
    """Run Python files as processes side by side until they all finish, stopping them all on Ctrl+C."""
    processes = [subprocess.Popen([sys.executable, path]) for path in file_paths]
    try:
        for process in processes:
            process.wait()
    except KeyboardInterrupt:
        for process in processes:
            process.terminate()
