from dataclasses import dataclass, field
from typing import List, Optional, Union

from peft.config import PeftConfig
from peft.utils import PeftType

@dataclass
class CompoundConfig(PeftConfig):
    """
    This is the configuration class to store the configuration of a [`CompoundModel`].

    Args:
        target_modules (`Optional[Union[List[str], str]]`):
            The names of the modules to apply the adapter to.
        init_weights (`bool`):
            Whether to initialize weights orthogonally.
        layers_to_transform (`Union[List[int], int]`):
            The layer indices to transform.
        layers_pattern (`str`):
            The layer pattern name, used only if `layers_to_transform` is different from `None`.
        modules_to_save (`List[str]`):
            List of modules apart from adapter layers to be set as trainable and saved in the final checkpoint.
    """
    r: int = field(default=8, metadata={"help": "Compound rank"})
    module_dropout: float = field(default=0.0, metadata={"help": "Dropout probability for compound modules"})
    target_modules: Optional[Union[List[str], str]] = field(
        default=None,
        metadata={"help": "List of module names or regex expression of the module names to replace with Compound Adapters."},
    )
    init_weights: bool = field(default=True, metadata={"help": "Whether to initialize weights orthogonally"})
    layers_to_transform: Optional[Union[List[int], int]] = field(
        default=None,
        metadata={"help": "The layer indices to transform"},
    )
    layers_pattern: Optional[str] = field(
        default=None,
        metadata={"help": "The layer pattern name"},
    )
    modules_to_save: Optional[List[str]] = field(
        default=None,
        metadata={"help": "List of modules apart from compound adapter layers to be set as trainable and saved"},
    )
    compound_pattern: Optional[List[str]] = field(default=None, metadata={"help": "Compound orders to be use"})
    compound_type: Optional[str] = field(default='comp', metadata={"help": "Type of operation to be performed: comp/max/avg"})
    block_share: bool = field(
        default=False,
        metadata={"help": "Whether to share the compound parameters between blocks or not."},
    )
    use_orthogonal: bool = field(
        default=True,
        metadata={"help": "Whether to initialise and keep the base matrix Orthogonal."},
    )
    
    num_adapters: int = field(
        default=1,
        metadata={"help": "Number of adapters to multiply together."},
    )
    
    adapter_multiplicative: bool = field(
        default = True,
        metadata = { "help": "Whether to multiply adapters or add them before combining with pretrained weights."},
    )
    
    vqc_adapter: bool = field(
        default = False,
        metadata = { "help": "Whether to use VQC adapter or not."},
    )
    vqc_adapter_type: Optional[str] = field(
        default = 'RBS',
        metadata = { "help": "Type of VQC adapter to be used between RBS or BS."},
    )
    use_scaling: bool = field(
        default=False,
        metadata={"help": "Add learnable per-dimension scaling vector after rotation (like BOFT boft_s)."},
    )
    use_offset_blocks: bool = field(
        default=False,
        metadata={
            "help": (
                "When num_adapters>1, adapter i applies a row/col permutation before composing, "
                "so successive adapters cover different subspaces and their product is a full "
                "orthogonal matrix rather than block-diagonal. See offset_type for permutation choice."
            )
        },
    )
    offset_type: str = field(
        default="circular",
        metadata={
            "help": (
                "Permutation type for offset blocks. 'circular': shift by i*d//num_adapters (default). "
                "'butterfly': BOFT-style butterfly interleaving — with C1 this exactly recovers BOFT. "
                "Butterfly requires r divisible by 2^(num_adapters-1) and even block_size."
            )
        },
    )
    mult_dropout: float = field(
        default=0.0,
        metadata={
            "help": (
                "Multiplicative dropout: during training, each diagonal block is independently replaced "
                "with an identity matrix with this probability. Unlike standard dropout (which zeros), "
                "this preserves orthogonality of the overall weight matrix. Inspired by BOFT."
            )
        },
    )
    rotation_mode: str = field(
        default="right",
        metadata={
            "help": (
                "How the rotation matrix R is applied. "
                "'right': output = (x @ W^T) @ R — rotates output activations (original compound behavior). "
                "'left': output = x @ R @ W^T — rotates input before linear transform (matches OFT/BOFT). "
                "When 'left', the rotation dimension uses in_features (matching BOFT), "
                "and the adapter left-multiplies the weight matrix."
            )
        },
    )



    def __post_init__(self):
        self.peft_type = PeftType.COMPOUND
        self.target_modules = (
            set(self.target_modules) if isinstance(self.target_modules, list) else self.target_modules
        )  