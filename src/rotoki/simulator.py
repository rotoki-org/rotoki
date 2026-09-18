import re
from pathlib import Path

import mujoco
import requests
import viser
from mjviser import Viewer
from robot_descriptions.loaders.mujoco import load_robot_description

# For retrieving the list of available MJCF robot descriptions
README_URL = (
    "https://raw.githubusercontent.com/"
    "robot-descriptions/robot_descriptions.py/main/README.md"
)


def find_project_root() -> Path:
    """Find the project root containing pyproject.toml."""
    path = Path(__file__).resolve()

    for parent in [path.parent, *path.parents]:
        if (parent / "pyproject.toml").exists():
            return parent

    raise RuntimeError(
        "Could not find project root: no parent directory contains pyproject.toml"
    )


def get_mjcf_robot_names() -> set[str]:
    """Get the available MJCF robot description names."""
    response = requests.get(README_URL, timeout=10)
    response.raise_for_status()
    mjcf_names = set()

    for line in response.text.splitlines():
        match = re.search(r"`([^`]+)`\s+\|", line)
        if "| MJCF" not in line:
            continue
        if match:
            mjcf_names.add(match.group(1))

    return mjcf_names


def simulate_robot(robot: str):
    """
    Simulate a robot from either a robot description name or a custom MJCF path.

    Examples:
        simulate_robot("go2_mj_description")
        simulate_robot("models/my_robot.xml")
    """
    project_root = find_project_root()

    custom_path = project_root / robot
    if custom_path.exists():
        # Treat the argument as a custom path if it exists or looks like a path.
        if not custom_path.is_file():
            raise ValueError(
                f"Custom robot path exists but is not a file: {custom_path}"
            )

        print(f"Loading custom MJCF: {custom_path}")
        model: mujoco.MjModel = mujoco.MjModel.from_xml_path(str(custom_path))  # ty: ignore[unresolved-attribute]

    else:
        # Otherwise, treat it as a robot description name.
        mjcf_names = get_mjcf_robot_names()

        if robot not in mjcf_names:
            raise ValueError(
                f"Robot description {robot!r} was not found.\n"
                f"It is neither a valid path relative to the project root "
                f"({project_root}) nor an available MJCF robot description.\n\n"
                f"Available MJCF descriptions:\n"
                + "\n".join(f"  - {name}" for name in sorted(mjcf_names))
            )

        print(f"Loading robot description: {robot}")
        model: mujoco.MjModel = load_robot_description(robot)  # ty: ignore[unresolved-attribute]

    data: mujoco.MjData = mujoco.MjData(model)  # ty: ignore[unresolved-attribute]
    server = viser.ViserServer()
    Viewer(model, data, server=server).run()

    return model, data, server
