import torch
from torch import nn
import torch.nn.functional as F
from scipy.special import binom
from typing import List, Optional, Dict, Tuple, Set, Union
import itertools

# Global cache for RBS mappings to avoid redundant computation
_RBS_MAPPING_CACHE = {}

def get_or_compute_RBS_mapping(n: int, k: int) -> Dict:
    """Get or compute the RBS mapping with caching."""
    global _RBS_MAPPING_CACHE
    cache_key = (n, k)
    
    if cache_key in _RBS_MAPPING_CACHE:
        return _RBS_MAPPING_CACHE[cache_key]
    
    from .RBS_toolbox import map_RBS
    mapping = map_RBS(n, k)
    _RBS_MAPPING_CACHE[cache_key] = mapping
    return mapping

def get_or_compute_RBS_impact(i: int, j: int, n: int, k: int, mapping_RBS: Dict) -> List[Tuple[int, int]]:
    """Get the gate impact for a specific qubit pair."""
    from .RBS_toolbox import RBS_generalized
    return RBS_generalized(i, j, n, k, mapping_RBS)

class SimpleRBSMultipleSubspaceCircuit(nn.Module):
    """
    A straightforward implementation of RBS circuit for multiple subspaces.
    """
    
    def __init__(self, n: int, List_Subspaces: List[int], list_gates: List[Tuple[int, int]], 
                 device, angles=None, dtype=torch.float32):
        super().__init__()
        self.n = n
        self.List_Subspaces = List_Subspaces
        self.device = device
        self.dtype = dtype
        
        # Calculate block sizes
        self.block_sizes = [int(binom(n, k)) for k in List_Subspaces]
        self.block_starts = [0]
        for i in range(len(self.block_sizes) - 1):
            self.block_starts.append(self.block_starts[-1] + self.block_sizes[i])
        
        # Total dimension
        self.total_dim = sum(self.block_sizes)
        
        # Store gates
        self.list_gates = list_gates
        
        # Initialize angles parameter
        num_gates = len(list_gates)
        if angles is None:
            self.angles = nn.Parameter(torch.rand(num_gates, device=device, dtype=dtype), requires_grad=True)
        else:
            if not isinstance(angles, nn.Parameter):
                if isinstance(angles, list):
                    angles = torch.tensor(angles, device=device, dtype=dtype)
                angles = nn.Parameter(angles.to(dtype), requires_grad=True)
            self.angles = angles
        
        # Pre-compute RBS mappings for efficiency
        self.rbs_mappings = {}
        self.impact_pairs = {}
        
        # For each gate, pre-compute impact pairs for each subspace
        for gate_idx, (qi, qj) in enumerate(list_gates):
            subspace_impacts = []
            for subspace_idx, k in enumerate(List_Subspaces):
                mapping = self._get_rbs_mapping(n, k)
                impact_pairs = self._get_impact_pairs(qi, qj, n, k, mapping)
                
                # Adjust indices based on subspace start position
                start_idx = self.block_starts[subspace_idx]
                adjusted_pairs = [(start_idx + i, start_idx + j) for i, j in impact_pairs]
                
                subspace_impacts.append((k, adjusted_pairs))
            
            self.impact_pairs[gate_idx] = subspace_impacts
    
    def _get_rbs_mapping(self, n, k):
        """Get the RBS mapping."""
        cache_key = (n, k)
        if cache_key not in self.rbs_mappings:
            from .RBS_toolbox import map_RBS
            self.rbs_mappings[cache_key] = map_RBS(n, k)
        return self.rbs_mappings[cache_key]
    
    def _get_impact_pairs(self, i, j, n, k, mapping):
        """Get the state pairs impacted by rotating qubits i and j."""
        from .RBS_toolbox import RBS_generalized
        return RBS_generalized(i, j, n, k, mapping)
    
    def equivalent_unitary(self):
        """Construct the unitary matrix by applying sequential rotations."""
        # Start with identity matrix
        unitary = torch.eye(self.total_dim, dtype=self.dtype, device=self.device)
        temp_unitary = torch.zeros_like(unitary)  # Pre-allocate once
        
        # Apply each gate sequentially in reverse order (like in determinant method)
        for gate_idx in range(len(self.list_gates)-1, -1, -1):
            qi, qj = self.list_gates[gate_idx]
            angle = self.angles[gate_idx]
            cos_val = torch.cos(angle)
            sin_val = torch.sin(angle)
            
            # Use temp_unitary as target, start by copying unitary
            temp_unitary.copy_(unitary)
            
            # Apply rotation to each subspace's impacted pairs
            for k, pairs in self.impact_pairs[gate_idx]:
                if len(pairs) > 0:
                    # Convert pairs to tensor indices for batch processing
                    a_indices = torch.tensor([a for a, b in pairs], device=self.device)
                    b_indices = torch.tensor([b for a, b in pairs], device=self.device)
                    
                    temp_unitary[a_indices] = cos_val * unitary[a_indices] + sin_val * unitary[b_indices]
                    temp_unitary[b_indices] = -sin_val * unitary[a_indices] + cos_val * unitary[b_indices]
            
            # Swap references instead of copying
            unitary, temp_unitary = temp_unitary, unitary
        
        return unitary
    
    def forward(self, input_state):
        """Apply the unitary to the input state."""
        # Get the current unitary matrix
        unitary = self.equivalent_unitary()
        

        if input_state.dim() == 1:
            return F.linear(input_state, unitary)
        else:
            return F.linear(input_state.transpose(0, 1), unitary).transpose(0, 1)


class RBS_VQC_Multiple_Subspace_State_Vector(SimpleRBSMultipleSubspaceCircuit):
    """Memory-efficient implementation of RBS_VQC_Multiple_Subspace_State_Vector."""
    pass

class SimpleRBSCircuit(nn.Module):
    """
    A straightforward implementation of RBS circuit for a single subspace.
    """
    
    def __init__(self, n: int, k: int, list_gates: List[Tuple[int, int]], device, angles=None, dtype=torch.float32):
        super().__init__()
        self.n = n
        self.k = k
        self.device = device
        self.dtype = dtype
        self.dim = int(binom(n, k))
        
        # Store gates
        self.list_gates = list_gates
        
        # Initialize angles parameter
        num_gates = len(list_gates)
        if angles is None:
            self.angles = nn.Parameter(torch.rand(num_gates, device=device, dtype=dtype), requires_grad=True)
        else:
            if not isinstance(angles, nn.Parameter):
                if isinstance(angles, list):
                    angles = torch.tensor(angles, device=device, dtype=dtype)
                angles = nn.Parameter(angles.to(dtype), requires_grad=True)
            self.angles = angles
        
        # Pre-compute RBS mappings for efficiency
        self.rbs_mappings = {}
        self.impact_pairs = {}
        for i, (qi, qj) in enumerate(list_gates):
            # Cache the impact pairs for each gate
            mapping = self._get_rbs_mapping(n, k)
            self.impact_pairs[i] = self._get_impact_pairs(qi, qj, n, k, mapping)
    
    def _get_rbs_mapping(self, n, k):
        """Get the RBS mapping."""
        cache_key = (n, k)
        if cache_key not in self.rbs_mappings:
            from .RBS_toolbox import map_RBS
            self.rbs_mappings[cache_key] = map_RBS(n, k)
        return self.rbs_mappings[cache_key]
    
    def _get_impact_pairs(self, i, j, n, k, mapping):
        """Get the state pairs impacted by rotating qubits i and j."""
        from .RBS_toolbox import RBS_generalized
        return RBS_generalized(i, j, n, k, mapping)
    
    def equivalent_unitary(self):
        """Construct the unitary matrix by applying sequential rotations."""
        # Start with identity matrix
        unitary = torch.eye(self.dim, dtype=self.dtype, device=self.device)
        temp_unitary = torch.zeros_like(unitary)  # Pre-allocate once
        
        # Apply each gate sequentially
        for gate_idx, (qi, qj) in enumerate(self.list_gates):
            angle = self.angles[gate_idx]
            cos_val = torch.cos(angle)
            sin_val = torch.sin(angle)
            
            # Use temp_unitary as target, start by copying unitary
            temp_unitary.copy_(unitary)
            
            # Get pairs affected by this gate
            pairs = self.impact_pairs[gate_idx]
            
            if len(pairs) > 0:
                # Convert pairs to tensor indices for batch processing
                a_indices = torch.tensor([a for a, b in pairs], device=self.device)
                b_indices = torch.tensor([b for a, b in pairs], device=self.device)
                
                # Get original values in batches
                a_a_values = unitary[a_indices, a_indices]
                a_b_values = unitary[a_indices, b_indices]
                b_a_values = unitary[b_indices, a_indices]
                b_b_values = unitary[b_indices, b_indices]
                
                # Update with rotation in batches
                temp_unitary[a_indices, a_indices] = cos_val * a_a_values + sin_val * b_a_values
                temp_unitary[a_indices, b_indices] = cos_val * a_b_values + sin_val * b_b_values
                temp_unitary[b_indices, a_indices] = -sin_val * a_a_values + cos_val * b_a_values
                temp_unitary[b_indices, b_indices] = -sin_val * a_b_values + cos_val * b_b_values
            
            # Swap references instead of copying
            unitary, temp_unitary = temp_unitary, unitary
        
        return unitary
    
    def forward(self, input_state):
        """Apply the unitary to the input state."""
        # Get the current unitary matrix
        unitary = self.equivalent_unitary()
        
        # Apply to input state using F.linear for better performance
        if input_state.dim() == 1:
            return F.linear(input_state, unitary)
        else:
            return F.linear(input_state.transpose(0, 1), unitary).transpose(0, 1)

# For backward compatibility
class RBS_VQC_Subspace_State_Vector(SimpleRBSCircuit):
    """Memory-efficient implementation of RBS_VQC_Subspace_State_Vector."""
    pass

def clear_RBS_mapping_cache():
    """Clear the global RBS mapping cache to free memory when needed."""
    global _RBS_MAPPING_CACHE
    _RBS_MAPPING_CACHE = {}