"""This module provides type hints for MuJoCo Python bindings."""

import enum

import numpy as np
import numpy.typing as npt

class mjtJoint(enum.IntEnum):
    mjJNT_FREE = 0
    mjJNT_BALL = 1
    mjJNT_SLIDE = 2
    mjJNT_HINGE = 3

class mjtTrn(enum.IntEnum):
    mjTRN_JOINT = 0
    mjTRN_JOINTINPARENT = 1
    mjTRN_SLIDERCRANK = 2
    mjTRN_TENDON = 3
    mjTRN_SITE = 4
    mjTRN_BODY = 5

class mjtObj(enum.IntEnum):
    mjOBJ_BODY = 1
    mjOBJ_SITE = 6

class _MjModelActuatorViews:
    id: int

class _MjModelBodyViews:
    id: int

class MjOption:
    timestep: float

class MjModel:
    nq: int
    nu: int
    opt: MjOption
    jnt_type: npt.NDArray[np.int32]
    jnt_qposadr: npt.NDArray[np.int32]
    jnt_limited: npt.NDArray[np.uint8]
    jnt_range: npt.NDArray[np.float64]
    actuator_trntype: npt.NDArray[np.int32]
    actuator_trnid: npt.NDArray[np.int32]
    def actuator(self, name: str) -> _MjModelActuatorViews: ...
    def body(self, name: str) -> _MjModelBodyViews: ...
    @classmethod
    def from_xml_path(cls, filename: str) -> MjModel: ...
    @classmethod
    def from_xml_string(cls, xml: str) -> MjModel: ...

class _MjDataSiteViews:
    xpos: npt.NDArray[np.float64]

class _MjContactList:
    dist: npt.NDArray[np.float64]

class MjData:
    ctrl: npt.NDArray[np.float64]
    qpos: npt.NDArray[np.float64]
    xpos: npt.NDArray[np.float64]
    xquat: npt.NDArray[np.float64]
    time: float
    ncon: int
    contact: _MjContactList
    def __init__(self, model: MjModel) -> None: ...
    def site(self, name: str) -> _MjDataSiteViews: ...

def mj_step(model: MjModel, data: MjData) -> None: ...
def mj_kinematics(model: MjModel, data: MjData) -> None: ...
def mj_collision(model: MjModel, data: MjData) -> None: ...
def mj_resetDataKeyframe(model: MjModel, data: MjData, key: int) -> None: ...
def mj_name2id(model: MjModel, type: mjtObj, name: str) -> int: ...
