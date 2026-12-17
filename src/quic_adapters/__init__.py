from aenum import extend_enum
from peft.utils import PeftType, register_peft_method

from .compound import CompoundConfig, CompoundModel

__all__ = ["CompoundConfig", "CompoundModel"]

# PEFT checks enum membership before registering an external tuner.
if "COMPOUND" not in PeftType.__members__:
    extend_enum(PeftType, "COMPOUND", "COMPOUND")
    register_peft_method(name="compound", config_cls=CompoundConfig, model_cls=CompoundModel, prefix=CompoundModel.prefix)
