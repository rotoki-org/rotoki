import sys
from pathlib import Path
from unittest.mock import patch

from rotoki.process import compose


def test_compose_runs_each_file():
    with patch("rotoki.process.subprocess.Popen") as popen:
        compose(["a.py", Path("b.py")])

    assert [call.args[0] for call in popen.call_args_list] == [
        [sys.executable, "a.py"],
        [sys.executable, Path("b.py")],
    ]
    assert popen.return_value.wait.call_count == 2


def test_compose_stops_every_process_on_ctrl_c():
    with patch("rotoki.process.subprocess.Popen") as popen:
        popen.return_value.wait.side_effect = KeyboardInterrupt
        compose(["a.py", "b.py"])

    assert popen.return_value.terminate.call_count == 2
