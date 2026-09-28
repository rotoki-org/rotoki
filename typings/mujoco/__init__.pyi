"""This module provides type hints for MuJoCo Python bindings."""

import numpy as np
import numpy.typing as npt

class _MjModelActuatorViews:
    id: int

class MjOption:
    timestep: float

class MjModel:
    nu: int
    opt: MjOption
    def actuator(self, name: str) -> _MjModelActuatorViews: ...
    @classmethod
    def from_xml_path(cls, filename: str) -> MjModel: ...
    @classmethod
    def from_xml_string(cls, xml: str) -> MjModel: ...

class MjData:
    ctrl: npt.NDArray[np.float64]
    time: float
    def __init__(self, model: MjModel) -> None: ...

def mj_step(model: MjModel, data: MjData) -> None: ...
