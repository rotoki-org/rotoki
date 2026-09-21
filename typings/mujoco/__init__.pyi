"""This module provides type hints for MuJoCo Python bindings."""

class MjModel:
    @classmethod
    def from_xml_path(cls, filename: str) -> MjModel: ...

class MjData:
    def __init__(self, model: MjModel) -> None: ...

def mj_step(model: MjModel, data: MjData) -> None: ...
