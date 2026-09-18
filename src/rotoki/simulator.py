import re
import tempfile
from pathlib import Path

import mujoco
import requests
import viser
from mjviser import Viewer

README_URL = (
    "https://raw.githubusercontent.com/"
    "robot-descriptions/robot_descriptions.py/main/README.md"
)


def _find_project_root() -> Path:
    """Find the project root by looking for pyproject.toml."""
    current = Path(__file__).resolve()

    for directory in [current.parent, *current.parents]:
        if (directory / "pyproject.toml").exists():
            return directory

    raise RuntimeError("Could not find project root containing pyproject.toml.")


def get_robot_names() -> list[str]:
    """Get available MJCF robot description names without downloading models."""
    response = requests.get(README_URL, timeout=10)
    response.raise_for_status()
    names = set()

    for line in response.text.splitlines():
        if "| MJCF" not in line:
            continue
        match = re.search(r"`([^`]+)`\s+\|", line)
        if match:
            names.add(match.group(1))

    sorted_names = sorted(names)
    return sorted_names


def _get_robot_mjcf_path(robot_name: str) -> Path:
    """Get the MJCF path for a robot_descriptions robot."""
    import importlib

    try:
        description = importlib.import_module(f"robot_descriptions.{robot_name}")
    except ModuleNotFoundError as exc:
        raise ValueError(f"Unknown robot description: {robot_name!r}") from exc

    if not hasattr(description, "MJCF_PATH"):
        raise ValueError(
            f"Robot description {robot_name!r} does not provide MJCF_PATH."
        )

    return Path(description.MJCF_PATH)


def _load_with_floor(mjcf_path: Path) -> mujoco.MjModel:
    """Load an MJCF model with a floor while preserving asset paths."""

    mjcf_path = mjcf_path.resolve()

    scene_xml = f"""
<mujoco model="rotoki_scene">

    <include file="{mjcf_path.name}"/>

    <worldbody>
        <geom
            name="floor"
            type="plane"
            size="10 10 0.1"
            rgba="0.2 0.2 0.2 1"
            friction="1 0.5 0.1"/>

        <light
            name="main_light"
            pos="0 0 5"
            dir="0 0 -1"
            diffuse="1 1 1"
            specular="0.2 0.2 0.2"/>
    </worldbody>

</mujoco>
"""

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".xml",
        dir=mjcf_path.parent,
        delete=False,
    ) as f:
        f.write(scene_xml)
        scene_path = Path(f.name)

    try:
        return mujoco.MjModel.from_xml_path(str(scene_path))
    finally:
        scene_path.unlink()


def simulate_robot(robot: str):
    """
    Simulate a robot from either:

    1. A robot_descriptions name. You can find available names with `get_robot_names()`:
        simulate_robot("go2_mj_description")

    2. A path relative to the UV project root:
        simulate_robot("assets/robots/go2.xml")

    Custom paths must have an .xml or .mjcf extension.
    """

    project_root = _find_project_root()
    suffix = Path(robot).suffix.lower()

    if suffix in {".xml", ".mjcf"}:
        mjcf_path = (project_root / robot).resolve()

        if not mjcf_path.is_file():
            raise FileNotFoundError(f"Custom MJCF file does not exist:\n  {mjcf_path}")

        print("Loading custom MJCF:")
        print(f"  {mjcf_path}")

    else:
        # Validate the robot name against the repository README first.
        mjcf_names = get_robot_names()

        if robot not in mjcf_names:
            raise ValueError(
                f"Unknown MJCF robot description: {robot!r}\n\n"
                f"Available MJCF descriptions:\n"
                + "\n".join(f"  - {name}" for name in mjcf_names)
            )

        mjcf_path = _get_robot_mjcf_path(robot)

    model = _load_with_floor(mjcf_path)
    data = mujoco.MjData(model)
    server = viser.ViserServer()

    Viewer(
        model,
        data,
        server=server,
    ).run()

    return model, data, server
