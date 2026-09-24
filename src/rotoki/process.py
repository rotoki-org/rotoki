import subprocess
import sys
from pathlib import Path


class Process:
    def __init__(self, path: str):
        self.path = Path(path)

    def start(self) -> subprocess.Popen:
        return subprocess.Popen([sys.executable, self.path])


def compose(*processes: Process) -> None:
    running_processes = [process.start() for process in processes]

    try:
        for process in running_processes:
            process.wait()
    except KeyboardInterrupt:
        for process in running_processes:
            process.terminate()
