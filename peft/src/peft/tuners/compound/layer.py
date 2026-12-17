# Copyright 2023-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import warnings
from typing import Any, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import numpy as np
import itertools
from peft.tuners.lycoris_utils import LycorisLayer, check_adapters_to_merge
from .RBS_Circuit import RBS_VQC_Multiple_Subspace_State_Vector

def modified_PQNN(m, num_layers=1):
    """This function defines gates with expanding connectivity.
    Starting with nearest neighbors, then next-nearest, etc.
    
    Args:
        - m: number of modes
        - num_layers: number of circuit layers
    
    Outputs:
        - gates: list of gates (list of tuples (m1,m2))
    """
    gates = []
    
    # First, let's count how many gates the original function produces per layer
    # to ensure we maintain the same count
    original_gates_per_layer = 0
    for i in range(1, m):
        original_gates_per_layer += 1  # (i-1, i) gate
        k = i - 2
        while k > 0:
            original_gates_per_layer += 1  # (k-1, k) gate
            k = k - 2
    for i in range(m - 2, 0, -1):
        original_gates_per_layer += 1  # (i-1, i) gate
        k = i - 2
        while k > 0:
            original_gates_per_layer += 1  # (k-1, k) gate
            k = k - 2
    
    for layer in range(num_layers):
        layer_gates = []
        
        # We'll iterate through different distances (strides)
        # Starting with distance=1 (nearest neighbors), then distance=2, etc.
        distance = 1
        while len(layer_gates) < original_gates_per_layer and distance < m:
            # Add gates with current distance
            for i in range(m - distance):
                gate = (i, i + distance)
                layer_gates.append(gate)
                
                # Break if we've reached our target gate count
                if len(layer_gates) >= original_gates_per_layer:
                    break
            
            # Increase distance for next iteration
            distance += 1
        
        # Trim if we somehow got more gates than needed
        layer_gates = layer_gates[:original_gates_per_layer]
        gates.extend(layer_gates)
    
    return gates


class CompoundLayer(nn.Module, LycorisLayer):
    # All names of layers that may contain adapter weights
    adapter_layer_names = ("compound", "compound_vqc_angles", "compound_s")
    # other_param_names is defined on parent class

    def __init__(self, base_layer: nn.Module):
        super().__init__()
        LycorisLayer.__init__(self, base_layer)

        # compound info
        self.compound = nn.ParameterDict({})
        self.block_share = {}
        self.use_orthogonal = {}
        self.compound_pattern = {}
        self.compound_type = {}

        self.num_adapters = {}
        self.adapter_multiplicative = {}

        self.compound_vqc_angles = nn.ParameterDict({})
        self.vqc_adapter = {}
        self.vqc_adapter_type = {}
        self.compound_s = nn.ParameterDict({})
        self.use_scaling = {}
        self.use_offset_blocks = {}
        self.offset_type = {}
        self.mult_dropout = {}
        self.rotation_mode = {}
        self._butterfly_perms = {}  # Pre-computed butterfly permutation indices
        self._combinations_cache = {}  # Cache for itertools.combinations keyed by (n, k)

    @property
    def _available_adapters(self) -> Set[str]:
            return {*self.compound, *self.compound_vqc_angles, *self.compound_s}

    def SON(self, x, n):
        # Create a complex tensor for X
        X = torch.zeros((n, n), dtype=torch.complex64, device=x.device)
        triu_indices = torch.triu_indices(n, n, offset=1)

        # Convert x to complex if it's not already
        x_complex = x.to(torch.complex64) if x.dtype != torch.complex64 else x

        # Assign values to the upper triangular part
        X[triu_indices[0], triu_indices[1]] = x_complex
        X = X - X.conj().T  # Use conj().T for complex conjugate transpose

        # Compute matrix exponential
        V = torch.matrix_exp(X).real.to(torch.float32)

        return V

    @staticmethod
    def find_closest_binomial(target, compound_pattern):
        binom_map = {"comp_1": lambda x: x,
                     "comp_2": lambda x: math.comb(x, 2), 
                     "comp_3": lambda x: math.comb(x, 3)}
        n = 2
        prev_binom = 1
        while True:
            binom_value = sum(binom_map[pattern](n) for pattern in compound_pattern if pattern in binom_map)
            if binom_value > target:
                return n - 1, prev_binom
            prev_binom = binom_value
            n += 1

    @staticmethod
    def find_closest_binomial_bosonic(target, compound_pattern):
        binom_map = {
            "comp_1": lambda x: x,
            "comp_2": lambda x: math.comb(x + 1, 2),
            "comp_3": lambda x: math.comb(x + 2, 3),
        }
        n = 2
        prev_binom = 1
        while True:
            binom_value = sum(binom_map[pattern](n) for pattern in compound_pattern if pattern in binom_map)
            if binom_value > target:
                return n - 1, prev_binom
            prev_binom = binom_value
            n += 1

    def create_adapter_parameters(
        self,
        adapter_name: str,
        r: int,
        shape: Tuple[int, ...],
        compound_pattern: Optional[List[str]],
        block_share: bool,
        num_adapters: int,
        vqc_adapter: bool,
        vqc_adapter_type: Optional[str],
        use_scaling: bool = False,
    ):
        self.shape = shape
        # For left rotation mode, use in_features (shape[1]) to match BOFT
        rot_dim = shape[1] if self.rotation_mode.get(adapter_name, "right") == "left" else shape[0]
        if not vqc_adapter:
            self.compound_n, _ = self.find_closest_binomial(
                target=int(rot_dim / r), compound_pattern=compound_pattern
            )
            if block_share:
                self.compound[adapter_name] = nn.Parameter(
                    torch.empty(num_adapters, 1, self.compound_n, self.compound_n)
                )
            else:
                self.compound[adapter_name] = nn.Parameter(
                    torch.empty(num_adapters, r, self.compound_n, self.compound_n)
                )
        else:
            # subspaces = sorted([int(p.split('_')[1]) for p in compound_pattern if p.startswith('comp_')])
            if vqc_adapter_type == "RBS":
                self.vqc_n, _ = self.find_closest_binomial(target=int(shape[0] / r), compound_pattern=compound_pattern)
                # VQC = RBS_VQC_Multiple_Subspace_State_Vector(self.vqc_n, subspaces, List_gates, self.vqc_n.device, angles=external_angles_subspace)
            elif vqc_adapter_type == "BS":
                self.vqc_n, _ = self.find_closest_binomial_bosonic(
                    target=int(shape[0] / r), compound_pattern=compound_pattern
                )

                # VQC = BS_VQC_Multiple_Subspace_State_Vector(subspaces, self.vqc_n, List_gates, self.vqc_n.device, angles=external_angles_subspace)
            List_gates = modified_PQNN(self.vqc_n, 8)
            if block_share:
                external_angles_subspace = nn.Parameter(torch.empty(num_adapters, 1, len(List_gates)))
            else:
                external_angles_subspace = nn.Parameter(torch.empty(num_adapters, r, len(List_gates)))
            self.compound_vqc_angles[adapter_name] = external_angles_subspace

        if use_scaling:
            self.compound_s[adapter_name] = nn.Parameter(torch.ones(shape[0], 1))

    def reset_adapter_parameters(self, adapter_name: str):
        if adapter_name in self.compound:
            nn.init.zeros_(self.compound[adapter_name])
        if adapter_name in self.compound_vqc_angles:
            nn.init.zeros_(self.compound_vqc_angles[adapter_name])
        if adapter_name in self.compound_s:
            nn.init.ones_(self.compound_s[adapter_name])

    # def reset_adapter_parameters_random(self, adapter_name: str):
    #     nn.init.kaiming_uniform_(self.compound[adapter_name], a=math.sqrt(5))
    def reset_adapter_parameters_random(self, adapter_name: str):
        if adapter_name in self.compound:
            nn.init.xavier_uniform_(self.compound[adapter_name], gain=nn.init.calculate_gain("linear"))
        if adapter_name in self.compound_vqc_angles:
            nn.init.uniform_(self.compound_vqc_angles[adapter_name], a=0, b=2 * np.pi)
        if adapter_name in self.compound_s:
            nn.init.normal_(self.compound_s[adapter_name], mean=1.0, std=0.1)

    @staticmethod
    def _block_butterfly_perm(n, b, r, n_butterfly_factor):
        """Compute butterfly permutation indices matching BOFT's block_butterfly_perm.

        Args:
            n: total dimension (e.g. 768)
            b: number of super-blocks at this level
            r: half the block size (e.g. block_size//2)
            n_butterfly_factor: number of butterfly factors minus 1 (internal BOFT convention)
        Returns:
            Permutation index tensor of shape (n,)
        """
        if n_butterfly_factor == 0:
            return torch.arange(n)

        block_size = int(n // b)
        indices = torch.arange(n)

        step = block_size / r
        initial_order = torch.arange(block_size)
        sorted_order = torch.empty(block_size, dtype=torch.long)
        evens = torch.arange(0, step, 2)
        odds = torch.arange(1, step, 2)
        sorted_seq = torch.cat((evens, odds), dim=0)
        for i, pos in enumerate(sorted_seq):
            sorted_order[int(i * r) : int(i * r + r)] = initial_order[int(pos * r) : int(pos * r + r)]

        for i in range(0, n, block_size):
            block_end = i + block_size
            tmp_indices = indices[i:block_end].clone()
            indices[i:block_end] = tmp_indices[sorted_order]
        return indices

    def _compute_butterfly_perms(self, d, r, num_adapters):
        """Pre-compute butterfly permutation indices for all adapter components.

        Matches BOFT's permutation construction (boft/layer.py lines 332-341).
        Component 0 gets identity (no permutation), components 1..m-1 get
        progressively coarser butterfly interleaving.

        Args:
            d: layer dimension (e.g. 768)
            r: number of blocks (= boft_block_num)
            num_adapters: number of adapter components (= boft_n_butterfly_factor in paper notation)
        Returns:
            List of permutation index tensors, one per adapter component.
        """
        block_size = d // r
        n_bf = num_adapters - 1  # Internal BOFT convention: m_paper - 1
        perms = []
        for i in range(num_adapters):
            perm = self._block_butterfly_perm(
                d,
                int(r / (2 ** i)),        # halve blocks at each level
                int(block_size / 2),       # r_param = half block size
                n_bf,
            )
            perms.append(perm)
        return perms

    def update_layer(
        self,
        r: int,
        adapter_name: str,
        module_dropout: float,
        init_weights: bool,
        compound_pattern: Optional[List[str]],
        compound_type: Optional[str],
        block_share: bool = False,
        use_orthogonal: bool = True,
        num_adapters: int = 1,
        adapter_multiplicative: bool = True,
        vqc_adapter: bool = False,
        vqc_adapter_type: Optional[str] = None,
        use_scaling: bool = False,
        use_offset_blocks: bool = False,
        mult_dropout: float = 0.0,
        **kwargs,
    ) -> None:
        """Internal function to create compound adapter

        Args:
            adapter_name (`str`): Name for the adapter to add.
            module_dropout (`float`): The dropout probability for disabling adapter during training.
            init_weights (`bool`): Whether to initialize weights.
            mult_dropout (`float`): Per-block multiplicative dropout probability.
        """
        self.module_dropout[adapter_name] = module_dropout
        self.block_share[adapter_name] = block_share
        self.use_orthogonal[adapter_name] = use_orthogonal
        self.compound_pattern[adapter_name] = compound_pattern
        self.compound_type[adapter_name] = compound_type
        self.num_adapters[adapter_name] = num_adapters
        self.adapter_multiplicative[adapter_name] = adapter_multiplicative
        self.vqc_adapter[adapter_name] = vqc_adapter
        self.vqc_adapter_type[adapter_name] = vqc_adapter_type
        self.use_scaling[adapter_name] = use_scaling
        self.use_offset_blocks[adapter_name] = use_offset_blocks
        self.offset_type[adapter_name] = kwargs.get("offset_type", "circular")
        self.mult_dropout[adapter_name] = mult_dropout
        self.rotation_mode[adapter_name] = kwargs.get("rotation_mode", "right")
        self.r = r
        # Determine shape of compound weights
        base_layer = self.get_base_layer()
        if isinstance(base_layer, nn.Linear):
            shape = tuple(base_layer.weight.shape)
        elif isinstance(base_layer, nn.Conv2d):
            shape = (
                base_layer.out_channels,
                base_layer.in_channels * base_layer.kernel_size[0] * base_layer.kernel_size[1],
            )
        else:
            raise TypeError(f"Compound is not implemented for base layers of type {type(base_layer).__name__}")

        # Create weights with provided shape
        self.create_adapter_parameters(
            adapter_name,
            r,
            shape,
            compound_pattern,
            block_share,
            num_adapters,
            vqc_adapter,
            vqc_adapter_type,
            use_scaling,
        )

        # Pre-compute butterfly permutation indices if needed
        if use_offset_blocks and self.offset_type.get(adapter_name, "circular") == "butterfly":
            base_layer = self.get_base_layer()
            rot_mode = self.rotation_mode.get(adapter_name, "right")
            if isinstance(base_layer, nn.Linear):
                d = base_layer.in_features if rot_mode == "left" else base_layer.weight.shape[0]
            elif isinstance(base_layer, nn.Conv2d):
                d = base_layer.in_channels if rot_mode == "left" else base_layer.out_channels
            else:
                d = shape[1] if rot_mode == "left" else shape[0]
            self._butterfly_perms[adapter_name] = self._compute_butterfly_perms(
                d, r, num_adapters
            )

        # Initialize weights
        if init_weights:
            self.reset_adapter_parameters(adapter_name)
        else:
            self.reset_adapter_parameters_random(adapter_name)

        # Move new weights to device
        self._move_adapter_to_device_of_base_layer(adapter_name)
        self.set_adapter(self.active_adapters)

    def unscale_layer(self, scale=None) -> None:
        # scale is not used
        pass

    def merge(self, safe_merge: bool = False, adapter_names: Optional[List[str]] = None) -> None:
        """
        Merge the active adapter weights into the base weights

        Args:
            safe_merge (`bool`, *optional*):
                If `True`, the merge operation will be performed in a copy of the original weights and check for NaNs
                before merging the weights. This is useful if you want to check if the merge operation will produce
                NaNs. Defaults to `False`.
            adapter_names (`List[str]`, *optional*):
                The list of adapter names that should be merged. If `None`, all active adapters will be merged.
                Defaults to `None`.
        """

        adapter_names = check_adapters_to_merge(self, adapter_names)
        if not adapter_names:
            # no adapter to merge
            return

        for active_adapter in adapter_names:
            if active_adapter in self._available_adapters:
                base_layer = self.get_base_layer()

                orig_weights = base_layer.weight.data
                if isinstance(base_layer, nn.Linear):
                    orig_weights = torch.transpose(orig_weights, 0, 1)
                elif isinstance(base_layer, nn.Conv2d):
                    orig_weights = orig_weights.view(
                        [
                            base_layer.out_channels,
                            base_layer.in_channels * base_layer.kernel_size[0] * base_layer.kernel_size[1],
                        ]
                    )
                    orig_weights = torch.transpose(orig_weights, 0, 1)
                delta_weight = self.get_delta_weight(active_adapter)
                rot_mode = self.rotation_mode.get(active_adapter, "right")
                if rot_mode == "left":
                    # Left mode: R @ W^T → pad R to match in_features
                    if orig_weights.shape[0] != delta_weight.shape[0]:
                        d = orig_weights.shape[0]
                        r = delta_weight.shape[0]
                        pad_size = d - r
                        padded_delta_weight = torch.zeros(d, d, device=delta_weight.device)
                        padded_delta_weight[:r, :r] = delta_weight
                        padded_delta_weight[r:, r:] = torch.eye(pad_size, device=delta_weight.device)
                        delta_weight = padded_delta_weight
                    new_weights = torch.mm(delta_weight, orig_weights)  # R @ W^T
                else:
                    # Right mode: W^T @ R
                    if orig_weights.shape[-1] != delta_weight.shape[0]:
                        c = orig_weights.shape[-1]
                        r = delta_weight.shape[0]
                        pad_size = c - r
                        padded_delta_weight = torch.zeros(c, c, device=delta_weight.device)
                        padded_delta_weight[:r, :r] = delta_weight
                        padded_delta_weight[r:, r:] = torch.eye(pad_size, device=delta_weight.device)
                        delta_weight = padded_delta_weight
                    new_weights = torch.mm(orig_weights, delta_weight)  # W^T @ R
                if active_adapter in self.compound_s:
                    s = self.compound_s[active_adapter].view(-1)
                    new_weights = new_weights * s.unsqueeze(0)
                if isinstance(base_layer, nn.Linear):
                    new_weights = torch.transpose(new_weights, 0, 1)
                elif isinstance(base_layer, nn.Conv2d):
                    new_weights = torch.transpose(new_weights, 0, 1)
                    new_weights = new_weights.view(
                        [
                            base_layer.out_channels,
                            base_layer.in_channels,
                            base_layer.kernel_size[0],
                            base_layer.kernel_size[1],
                        ]
                    )

                if safe_merge and not torch.isfinite(new_weights).all():
                    raise ValueError(
                        f"NaNs detected in the merged weights. The adapter {active_adapter} seems to be broken"
                    )

                base_layer.weight.data = new_weights.contiguous()
                self.merged_adapters.append(active_adapter)

    def unmerge(self) -> None:
        """
        This method unmerges all merged adapter layers from the base weights.
        """
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return
        while len(self.merged_adapters) > 0:
            active_adapter = self.merged_adapters.pop()
            if active_adapter in self._available_adapters:
                base_layer = self.get_base_layer()
                new_weights = base_layer.weight.data
                if isinstance(base_layer, nn.Linear):
                    new_weights = torch.transpose(new_weights, 0, 1)
                elif isinstance(base_layer, nn.Conv2d):
                    new_weights = new_weights.view(
                        [
                            base_layer.out_channels,
                            base_layer.in_channels * base_layer.kernel_size[0] * base_layer.kernel_size[1],
                        ]
                    )
                    new_weights = torch.transpose(new_weights, 0, 1)
                delta_weight = self.get_delta_weight(active_adapter)
                if new_weights.shape[-1] != delta_weight.shape[0]:  # Compare c with r
                    c = new_weights.shape[-1]
                    r = delta_weight.shape[0]
                    pad_size = c - r
                    padded_delta_weight = torch.zeros(c, c, device=delta_weight.device)
                    padded_delta_weight[:r, :r] = delta_weight
                    padded_delta_weight[r:, r:] = torch.eye(pad_size, device=delta_weight.device)
                    delta_weight = padded_delta_weight
                if active_adapter in self.compound_s:
                    s = self.compound_s[active_adapter].view(-1)
                    new_weights = new_weights / s.unsqueeze(0)
                delta_inv = delta_weight.T
                orig_weights = torch.mm(new_weights, delta_inv)

                if isinstance(base_layer, nn.Linear):
                    orig_weights = torch.transpose(orig_weights, 0, 1)
                elif isinstance(base_layer, nn.Conv2d):
                    orig_weights = torch.transpose(orig_weights, 0, 1)
                    orig_weights = orig_weights.reshape(
                        [
                            base_layer.out_channels,
                            base_layer.in_channels,
                            base_layer.kernel_size[0],
                            base_layer.kernel_size[1],
                        ]
                    )
                base_layer.weight.data = orig_weights.contiguous()

    def get_delta_weight(self, adapter_name: str) -> torch.Tensor:
        block_share = self.block_share[adapter_name]
        use_orthogonal = self.use_orthogonal[adapter_name]
        compound_pattern = self.compound_pattern[adapter_name]
        compound_type = self.compound_type[adapter_name]
        num_adapters = self.num_adapters[adapter_name]
        adapter_multiplicative = self.adapter_multiplicative[adapter_name]
        vqc_adapter = self.vqc_adapter[adapter_name]
        vqc_adapter_type = self.vqc_adapter_type[adapter_name]

        if not vqc_adapter:
            compound = self.compound[adapter_name]
            use_offset = self.use_offset_blocks.get(adapter_name, False)
            m_dropout = self.mult_dropout.get(adapter_name, 0.0)
            weight = None

            for i in range(num_adapters):
                if block_share:
                    comp = compound[i]  # [1, compound_n, compound_n]
                else:
                    comp = compound[i]  # [r, compound_n, compound_n]

                if use_orthogonal:
                    orth_rotate = self._cayley_batch(comp)
                else:
                    orth_rotate = comp

                rot_mode = self.rotation_mode.get(adapter_name, "right")
                weight_i = self._block_diagonal(orth_rotate, compound_pattern, compound_type, block_share, m_dropout, rot_mode)

                # Permute block boundaries so successive adapters cover different
                # subspaces, making their product a full orthogonal matrix.
                if use_offset:
                    ot = self.offset_type.get(adapter_name, "circular")
                    if ot == "butterfly":
                        # BOFT-exact: butterfly interleaving permutation
                        perm = self._butterfly_perms[adapter_name][i].to(weight_i.device)
                        weight_i = weight_i[perm][:, perm]
                    elif ot == "circular" and i > 0:
                        # Original circular shift
                        d = weight_i.shape[0]
                        offset = (i * d) // num_adapters
                        perm = (torch.arange(d, device=weight_i.device) + offset) % d
                        weight_i = weight_i[perm][:, perm]

                if weight is None:
                    weight = weight_i
                else:
                    if adapter_multiplicative:
                        weight = torch.matmul(weight, weight_i)
                    else:
                        weight = weight + weight_i
        else:
            compound_vqc_angles = self.compound_vqc_angles[adapter_name]
            weight = None

            for i in range(num_adapters):
                if block_share:
                    compound_vqc_angles_i = compound_vqc_angles[i]  # [1, len(List_gates)]
                else:
                    compound_vqc_angles_i = compound_vqc_angles[i]  # [r, len(List_gates)]

                subspaces = sorted([int(p.split("_")[1]) for p in compound_pattern if p.startswith("comp_")])
                List_gates = modified_PQNN(self.vqc_n, 8)
                external_angles_subspace = compound_vqc_angles_i
                blocks = []

                for j in range(self.r):
                    if compound_vqc_angles_i.shape[0] == 1:
                        external_angles_subspace = compound_vqc_angles_i[0, ...]
                    else:
                        external_angles_subspace = compound_vqc_angles_i[j, ...]

                    if vqc_adapter_type == "RBS":
                        VQC = RBS_VQC_Multiple_Subspace_State_Vector(
                            self.vqc_n, subspaces, List_gates, compound_vqc_angles.device, angles=external_angles_subspace
                        )
                    elif vqc_adapter_type == "BS":
                        from .Linear_Optics import BS_VQC_Multiple_Subspace_State_Vector

                        VQC = BS_VQC_Multiple_Subspace_State_Vector(
                            subspaces, self.vqc_n, List_gates, compound_vqc_angles.device, angles=external_angles_subspace
                        )

                    block = VQC.equivalent_unitary()

                    block_size = int(self.shape[0] / self.r)
                    if block_size != block.shape[0]:
                        c = block_size
                        r = block.shape[0]
                        pad_size = c - r
                        padded_block = torch.zeros(c, c, device=compound_vqc_angles.device)
                        padded_block[:r, :r] = block
                        padded_block[r:, r:] = torch.eye(pad_size, device=compound_vqc_angles.device)
                        block = padded_block
                    blocks.append(block)

                weight_i = torch.block_diag(*blocks).to(compound_vqc_angles.device)

                if weight is None:
                    weight = weight_i
                else:
                    if adapter_multiplicative:
                        weight = torch.matmul(weight, weight_i)
                    else:
                        weight = weight + weight_i

        return weight

    # Copied from https://github.com/Zeju1997/oft/blob/84cebb965df69781e3d9c3c875f5980b421eaf24/oft-control/oft.py#L144
    def _cayley_batch(self, data: torch.Tensor) -> torch.Tensor:
        b, r, c = data.shape
        # Ensure the input matrix is skew-symmetric
        skew = 0.5 * (data - data.transpose(1, 2))
        I = torch.eye(r, device=data.device).unsqueeze(0).expand(b, r, c)  # noqa: E741

        # Solve (I+S)^T X^T = (I-S)^T  =>  X = (I-S)(I+S)^{-1}
        Q = torch.linalg.solve((I + skew).transpose(1, 2), (I - skew).transpose(1, 2)).transpose(1, 2)

        return Q

    def _get_combinations(self, n: int, k: int) -> list:
        """Cached itertools.combinations — avoids recomputing every forward pass."""
        key = (n, k)
        if key not in self._combinations_cache:
            self._combinations_cache[key] = list(itertools.combinations(range(n), k))
        return self._combinations_cache[key]

    def _compute_circuit_compound_(self, unary, order: int = 1, compound_type: str = "comp"):
        def permanent(matrix):
            n = matrix.size(0)
            total = 0
            for perm in itertools.permutations(range(n)):
                product = torch.tensor(1.0, device=matrix.device)
                for i, j in enumerate(perm):
                    product *= matrix[i, j]
                total += product
            return total

        num_qubits = unary.shape[-1]
        if (order < 0) or (order > num_qubits):
            raise ValueError("Invalid order.")
        elif (order == 0) or (order == num_qubits):
            compound = torch.ones((1, 1))
        elif order == 1:
            compound = unary
        else:
            subsets = self._get_combinations(num_qubits, order)
            subsets_tensor = torch.tensor(subsets, dtype=torch.long, device=unary.device)
            submatrices = unary[subsets_tensor][:, :, subsets_tensor].transpose(1, 2).transpose(2, 3)
            if compound_type == "comp":
                if order == 2:
                    # Fast 2×2 determinant: ad - bc (avoids torch.linalg.det kernel launch overhead)
                    compound = (submatrices[..., 0, 0] * submatrices[..., 1, 1]
                                - submatrices[..., 0, 1] * submatrices[..., 1, 0])
                else:
                    submatrices_float = submatrices.float()
                    compound = torch.linalg.det(submatrices_float)
                    compound = compound.to(unary.dtype)
            elif compound_type == "max":
                compound = torch.amax(submatrices, dim=(-2, -1))
            elif compound_type == "avg":
                compound = torch.mean(submatrices, dim=(-2, -1))
            elif compound_type == "perm":
                n = num_qubits
                compound = torch.empty(n, n, device=submatrices.device)
                for i in range(n):
                    for j in range(n):
                        compound[i, j] = permanent(submatrices[i, j])
            else:
                raise ValueError(
                    f"Unsupported compound_type: {compound_type} | Please choose one of comp/max/avg/perm"
                )

        return compound

    def _reconstruct_matrix(self, unary):
        n = 2 ** (unary.shape[0])
        size = unary.shape[0]
        reconstructed = torch.zeros((n, n), device=unary.device)
        start_index = 0
        for order in range(0, size + 1):
            compound = self._compute_circuit_compound_(unary, order)
            end_index = start_index + compound.shape[0]
            reconstructed[start_index:end_index, start_index:end_index] = compound
            start_index = end_index
        return reconstructed

    # Copied from https://github.com/Zeju1997/oft/blob/84cebb965df69781e3d9c3c875f5980b421eaf24/oft-control/oft.py#L155
    def _block_diagonal(
        self,
        orth_rotate: torch.Tensor,
        compound_pattern: Optional[List[str]],
        compound_type: Optional[str],
        block_share: bool,
        mult_dropout: float = 0.0,
        rotation_mode: str = "right",
    ) -> torch.Tensor:
        def get_comp(tensor, k):
            return self._compute_circuit_compound_(tensor, k, compound_type)

        comp_map = {
            "comp_1": lambda tensor: tensor,
            "comp_2": lambda tensor: get_comp(tensor, 2),
            "comp_3": lambda tensor: get_comp(tensor, 3),
        }
        # Use torch.block_diag to create the block diagonal matrix
        blocks = []
        rot_dim = self.shape[1] if rotation_mode == "left" else self.shape[0]
        block_size = int(rot_dim / self.r)
        for i in range(self.r):
            # Multiplicative dropout: replace block with identity during training
            if self.training and mult_dropout > 0 and torch.rand(1).item() < mult_dropout:
                block = torch.eye(block_size, device=orth_rotate.device, dtype=orth_rotate.dtype)
            else:
                sub_blocks = []
                for pattern in compound_pattern:
                    if pattern in comp_map:
                        if orth_rotate.shape[0] == 1:
                            sub_blocks.append(comp_map[pattern](orth_rotate[0, ...]))
                        else:
                            sub_blocks.append(comp_map[pattern](orth_rotate[i, ...]))
                block = torch.block_diag(*sub_blocks)
                if block_size != block.shape[0]:
                    c = block_size
                    r = block.shape[0]
                    pad_size = c - r
                    padded_block = torch.zeros(c, c, device=orth_rotate.device)
                    padded_block[:r, :r] = block
                    padded_block[r:, r:] = torch.eye(pad_size, device=orth_rotate.device)
                    block = padded_block
            blocks.append(block)
        A = torch.block_diag(*blocks).to(orth_rotate.device)
        return A

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        previous_dtype = x.dtype

        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            result = self.base_layer(x, *args, **kwargs)
        elif self.merged:
            result = self.base_layer(x, *args, **kwargs)
        else:
            # Check if any active adapter uses left rotation mode
            use_left = any(
                self.rotation_mode.get(a, "right") == "left"
                for a in self.active_adapters
                if a in self._available_adapters
            )

            if use_left:
                # Left rotation: compute R @ W^T, then F.linear(x, (R @ W^T)^T)
                # This matches BOFT's approach: rotate input space before linear transform
                import torch.nn.functional as F
                base_layer = self.get_base_layer()
                orig_weight = base_layer.weight.data
                orig_weight_t = torch.transpose(orig_weight, 0, 1)  # W^T: (in, out)

                rotated_weight_t = orig_weight_t.to(x.dtype)
                for active_adapter in self.active_adapters:
                    if active_adapter not in self._available_adapters:
                        continue
                    module_dropout = self.module_dropout[active_adapter]
                    if (not self.training) or (self.training and torch.rand(1) > module_dropout):
                        delta_weight = self.get_delta_weight(active_adapter).to(x.dtype)
                        # Pad if needed
                        if rotated_weight_t.shape[0] != delta_weight.shape[0]:
                            d = rotated_weight_t.shape[0]
                            r = delta_weight.shape[0]
                            pad_size = d - r
                            padded = torch.zeros(d, d, device=delta_weight.device, dtype=delta_weight.dtype)
                            padded[:r, :r] = delta_weight
                            padded[r:, r:] = torch.eye(pad_size, device=delta_weight.device, dtype=delta_weight.dtype)
                            delta_weight = padded
                        rotated_weight_t = torch.mm(delta_weight, rotated_weight_t)  # R @ W^T
                        if active_adapter in self.compound_s:
                            s = self.compound_s[active_adapter].view(-1)
                            rotated_weight_t = rotated_weight_t * s.unsqueeze(1)

                rotated_weight = torch.transpose(rotated_weight_t, 0, 1)  # (out, in)
                result = F.linear(x, rotated_weight.to(previous_dtype), base_layer.bias)
            else:
                # Right rotation (original behavior): output = (x @ W^T) @ R
                result = self.base_layer(x, *args, **kwargs)
                if len(result.shape) == 4:
                    result = result.permute(0, 2, 3, 1)

                base_layer = self.get_base_layer()
                base_bias = base_layer.bias
                if base_bias is not None:
                    result = result - base_bias.data

                for active_adapter in self.active_adapters:
                    if active_adapter not in self._available_adapters:
                        continue
                    module_dropout = self.module_dropout[active_adapter]
                    if (not self.training) or (self.training and torch.rand(1) > module_dropout):
                        result = self._get_delta_activations(active_adapter, result, *args, **kwargs)

                if base_bias is not None:
                    result = result + base_bias.data
                if len(result.shape) == 4:
                    result = result.permute(0, 3, 1, 2)

        result = result.to(previous_dtype)
        return result


class Linear(CompoundLayer):
    """Compound Adapter implemented in Linear layer"""

    def __init__(
        self,
        base_layer: nn.Module,
        r: int,
        adapter_name: str = "default",
        module_dropout: float = 0.0,
        init_weights: bool = True,
        **kwargs,
    ):
        super().__init__(base_layer)

        # Create adapter and set it active
        self._active_adapter = adapter_name
        self.update_layer(r, adapter_name, module_dropout, init_weights, **kwargs)

    def _get_delta_activations(
        self, adapter_name: str, input: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        delta_weight = self.get_delta_weight(adapter_name)
        # Convert delta_weight to same dtype as input
        delta_weight = delta_weight.to(input.dtype)
        
        if input.shape[-1] != delta_weight.shape[0]:  # Compare c with r
            c = input.shape[-1]
            r = delta_weight.shape[0]
            pad_size = c - r
            padded_delta_weight = torch.zeros(c, c, device=delta_weight.device, dtype=delta_weight.dtype)
            padded_delta_weight[:r, :r] = delta_weight
            padded_delta_weight[r:, r:] = torch.eye(pad_size, device=delta_weight.device, dtype=delta_weight.dtype)
            delta_weight = padded_delta_weight

        result = torch.matmul(input, delta_weight)
        if adapter_name in self.compound_s:
            result = result * self.compound_s[adapter_name].view(1, -1)
        return result

    def __repr__(self) -> str:
        rep = super().__repr__()
        return "compound." + rep


class Conv2d(CompoundLayer):
    """Compound Adapter implemented in Conv2d layer"""

    def __init__(
        self,
        base_layer: nn.Module,
        r: int,
        adapter_name: str = "default",
        module_dropout: float = 0.0,
        init_weights: bool = True,
        **kwargs,
    ):
        super().__init__(base_layer)

        # Create adapter and set it active
        self._active_adapter = adapter_name
        self.update_layer(r, adapter_name, module_dropout, init_weights, **kwargs)

    def _get_delta_activations(
        self, adapter_name: str, input: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        delta_weight = self.get_delta_weight(adapter_name)
        # Convert delta_weight to same dtype as input
        delta_weight = delta_weight.to(input.dtype)
        
        if input.shape[-1] != delta_weight.shape[0]:  # Compare c with r
            c = input.shape[-1]
            r = delta_weight.shape[0]
            pad_size = c - r
            padded_delta_weight = torch.zeros(c, c, device=delta_weight.device, dtype=delta_weight.dtype)
            padded_delta_weight[:r, :r] = delta_weight
            padded_delta_weight[r:, r:] = torch.eye(pad_size, device=delta_weight.device, dtype=delta_weight.dtype)
            delta_weight = padded_delta_weight

        result = torch.matmul(input, delta_weight)
        if adapter_name in self.compound_s:
            result = result * self.compound_s[adapter_name].view(1, -1)
        return result

    def __repr__(self) -> str:
        rep = super().__repr__()
        return "compound." + rep
