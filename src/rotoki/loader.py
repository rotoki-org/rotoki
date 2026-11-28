"""Load robots as MuJoCo models for simulation or as URDFs for viewing."""

from importlib import import_module
from typing import Literal

import mujoco
import mujoco_menagerie as mm
import yourdfpy
from robot_descriptions import DESCRIPTIONS
from robot_descriptions.loaders import mujoco as rd_mujoco
from robot_descriptions.loaders import yourdfpy as rd_yourdfpy

from .simulator import reset_keyframe

RobotSource = Literal["menagerie", "robot_descriptions"]


def get_mjcf_names(source: RobotSource = "menagerie") -> list[str]:
    """List robots that load_mjcf can load from a source."""
    if source == "menagerie":
        return mm.names()
    if source == "robot_descriptions":
        return sorted(name for name, d in DESCRIPTIONS.items() if d.has_mjcf)
    raise ValueError(f"Unknown robot source: {source}")


def get_urdf_names() -> list[str]:
    """List robot_descriptions robots that load_urdf can load."""
    return sorted(name for name, d in DESCRIPTIONS.items() if d.has_urdf)


def load_mjcf(
    robot_name: str | None = None,
    xml_path: str | None = None,
    source: RobotSource = "menagerie",
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load a MuJoCo robot by name from a source or an MJCF file."""
    if (robot_name is None) == (xml_path is None):
        raise ValueError("Provide exactly one of robot_name or xml_path")
    if robot_name is None:
        model = mujoco.MjModel.from_xml_path(str(xml_path))
    elif source == "menagerie":
        model = mm.load(robot_name)
    elif source == "robot_descriptions":
        model = rd_mujoco.load_robot_description(robot_name)
    else:
        raise ValueError(f"Unknown robot source: {source}")
    data = mujoco.MjData(model)
    if model.nkey > 0:
        reset_keyframe(model, data)
    return model, data


def load_mjcf_spec(
    robot_name: str | None = None,
    xml_path: str | None = None,
    source: RobotSource = "menagerie",
) -> mujoco.MjSpec:
    """Load an editable MuJoCo robot without its scene, by name from a source or from an MJCF file, for add_sim_robot."""
    if (robot_name is None) == (xml_path is None):
        raise ValueError("Provide exactly one of robot_name or xml_path")
    if robot_name is None:
        return mujoco.MjSpec.from_file(str(xml_path))
    if source == "menagerie":
        robot = mm.get(robot_name)
        return robot.spec(robot.default_model)
    if source == "robot_descriptions":
        module = import_module(f"robot_descriptions.{robot_name}")
        if not hasattr(module, "MJCF_PATH"):
            raise ValueError(f"{robot_name} is not an MJCF description")
        return mujoco.MjSpec.from_file(module.MJCF_PATH)
    raise ValueError(f"Unknown robot source: {source}")


def load_urdf(
    robot_name: str | None = None, urdf_path: str | None = None
) -> yourdfpy.URDF:
    """Load a URDF robot by name from robot_descriptions or a URDF file."""
    if (robot_name is None) == (urdf_path is None):
        raise ValueError("Provide exactly one of robot_name or urdf_path")
    if robot_name is None:
        return yourdfpy.URDF.load(str(urdf_path))
    return rd_yourdfpy.load_robot_description(robot_name)
