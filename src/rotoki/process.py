import subprocess
import sys


def compose(*file_paths: str) -> None:
    processes = [subprocess.Popen([sys.executable, path]) for path in file_paths]
    try:
        for process in processes:
            process.wait()
    except KeyboardInterrupt:
        for process in processes:
            process.terminate()
