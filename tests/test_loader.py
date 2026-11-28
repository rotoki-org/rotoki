from unittest.mock import patch

import mujoco
import pytest

from rotoki.loader import (
    get_mjcf_names,
    get_urdf_names,
    load_mjcf,
    load_urdf,
)

XML = """
<mujoco>
  <worldbody>
    <body>
      <joint type="hinge"/>
      <geom size="0.1"/>
    </body>
  </worldbody>
  <keyframe>
    <key qpos="0.5"/>
  </keyframe>
</mujoco>
"""


def test_get_mjcf_names():
    assert "franka_emika_panda" in get_mjcf_names()
    names = get_mjcf_names("robot_descriptions")
    assert "go2_mj_description" in names
    assert "go2_description" not in names


def test_get_urdf_names():
    names = get_urdf_names()
    assert "go2_description" in names
    assert "go2_mj_description" not in names


@pytest.mark.parametrize("load", [load_mjcf, load_urdf])
@pytest.mark.parametrize("args", [(), ("a", "b")])
def test_load_requires_one_source(load, args):
    with pytest.raises(ValueError):
        load(*args)


@pytest.mark.parametrize(
    "call",
    [
        lambda: get_mjcf_names("nowhere"),  # ty: ignore[invalid-argument-type]
        lambda: load_mjcf("a", source="nowhere"),  # ty: ignore[invalid-argument-type]
    ],
)
def test_unknown_source(call):
    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize(
    ("source", "target"),
    [
        ("menagerie", "rotoki.loader.mm.load"),
        ("robot_descriptions", "rotoki.loader.rd_mujoco.load_robot_description"),
    ],
)
def test_load_mjcf_from_source(source, target):
    with patch(target, return_value=mujoco.MjModel.from_xml_string(XML)) as load:
        _, data = load_mjcf("arm", source=source)

    load.assert_called_once_with("arm")
    assert data.qpos[0] == 0.5  # Reset to the first keyframe


def test_load_mjcf_without_keyframe(tmp_path):
    path = tmp_path / "arm.xml"
    path.write_text(XML.split("<keyframe>")[0] + "</mujoco>")

    model, data = load_mjcf(xml_path=str(path))

    assert model.nkey == 0
    assert data.qpos[0] == 0.0


def test_load_urdf_from_robot_descriptions():
    with patch("rotoki.loader.rd_yourdfpy.load_robot_description") as load:
        urdf = load_urdf("go2_description")

    load.assert_called_once_with("go2_description")
    assert urdf is load.return_value


def test_load_urdf_from_file(tmp_path):
    path = tmp_path / "arm.urdf"
    path.write_text('<robot name="arm"><link name="base"/></robot>')

    urdf = load_urdf(urdf_path=str(path))

    assert urdf.robot.name == "arm"
