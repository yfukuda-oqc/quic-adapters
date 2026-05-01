import numpy as np
import torch
from torch import nn
from torch.autograd.functional import jacobian
import random

from qoptcraft.basis import *
from qoptcraft.optical_elements import *
from qoptcraft.operators import *
from qoptcraft.evolution import *

from .Linear_Optics_toolbox import *

def PQNN(m):
    """ This function defines the different gates that form
    a PQNN circuit.
    Args:
        - m: number of modes/qubits
    Outputs:
        - gates: list of gates (list of tuples (m1, m2))
    """
    gates = []
    for i in range(1, m):
        gates.append((i-1, i))
        k = i-2
        while k > 0:
            gates.append((k-1, k))
            k = k-2
    for i in range(m-2, 0, -1):
        gates.append((i-1, i))
        k = i-2
        while k > 0:
            gates.append((k-1, k))
            k = k-2
    return gates

#####################################################################################################################
### BeamSplitter in the Fock Basis:
#####################################################################################################################
import numpy as np
import torch
from torch import nn
from torch.autograd.functional import jacobian
from qoptcraft.basis import *
from qoptcraft.optical_elements import *
from qoptcraft.operators import *
from qoptcraft.evolution import *
from .Linear_Optics_toolbox import *

# Global cache for BS Hamiltonians to avoid redundant computation
_BS_CACHE = {}

def SinglePhotonHamiltonianBS(modes=4, mode_1=0, mode_2=1):
    """Return the Hamiltonian of a beamsplitter considering only one photon."""
    H = torch.zeros((modes, modes), dtype=torch.float16)  # Use float16 instead of double
    H[mode_1, mode_2] = -1
    H[mode_2, mode_1] = +1
    return H

def HamiltonianBS(photons=2, modes=4, mode_1=0, mode_2=1, device='cpu', dtype=torch.float16):
    """Return the Hamiltonian of a beamsplitter with memory optimization."""
    # Check cache first
    global _BS_CACHE
    cache_key = (photons, modes, mode_1, mode_2, str(device), dtype)
    
    if cache_key in _BS_CACHE:
        return _BS_CACHE[cache_key]
    
    # Compute if not in cache
    HS = SinglePhotonHamiltonianBS(modes, mode_1, mode_2)
    HU = photon_hamiltonian(HS, photons)
    HU = torch.tensor(HU, dtype=dtype, device=device)
    
    # Cache the result
    _BS_CACHE[cache_key] = HU
    
    return HU

def Photonic_BS_equivalent_unitary(photons, modes, mode_1, mode_2, angle, device, dtype=torch.float16):
    """Return the equivalent unitary of the BS gate with memory optimization."""
    H = HamiltonianBS(photons, modes, mode_1, mode_2, device, dtype)
    # Avoid creating an intermediate tensor by directly passing the negated angle
    U = torch.matrix_exp(H * (-angle))  # Avoid -1 * H * angle intermediate tensor
    return U

def Photonic_BS_circuit_equivalent_unitary(photons, modes, list_gates, angles, device):
    """Return the equivalent unitary of the BS circuit.
    Inputs:
        - photons: number of photons in the system
        - modes: number of modes in the system
        - list_gates: list of tuples representing the modes affected by each BS gate
        - angles: list of angles of the BS gates
        - device: torch device (cpu, cuda, etc...)
    Output:
        - U: equivalent unitary of the BS circuit
    """
    dim = hilbert_dim(modes, photons)
    U = torch.eye(dim, dtype=torch.float32, device=device)
    for (m1, m2), angle in zip(list_gates, angles):
        U = Photonic_BS_equivalent_unitary(photons, modes, m1, m2, angle, device).matmul(U)
    return U

def BS_Hamiltonians(n, m, list_gates, device):
    """Precompute the BS Hamiltonians corresponding to each edge in the mode connectivity.
    Args:
        - n: number of photons in the system
        - m: number of modes in the system
        - list_gates: list of tuples (m1, m2) representing the modes affected by each BS gate
        - device: torch device (cpu, cuda, etc...)
    Output:
        - BS_Hamiltonians: dictionary of BS Hamiltonians
    """
    BS_Hams = {}
    list_unique_gates = list(set(list_gates))
    for (m1, m2) in list_unique_gates:
        BS_Hams[(m1, m2)] = HamiltonianBS(n, m, m1, m2, device)
    return BS_Hams

def BS_Hamiltonians_Subspaces(List_Subspaces, m, list_gates, device):
    """Precompute the BS Hamiltonians for each edge across several subspaces.
    Args:
        - List_Subspaces: list of subspaces on which the BS gates are applied (number of photons)
        - m: number of modes in the system
        - list_gates: list of tuples (m1, m2) representing the modes affected by each BS gate
        - device: torch device (cpu, cuda, etc...)
    Output:
        - BS_Hamiltonians: dictionary of BS Hamiltonians (block diagonal)
    """
    BS_Hams = {}
    list_unique_gates = list(set(list_gates))
    Block_Diagonal_Matrix_Size = sum([hilbert_dim(m, n) for n in List_Subspaces])
    for (m1, m2) in list_unique_gates:
        Global_BS_H = torch.zeros((Block_Diagonal_Matrix_Size, Block_Diagonal_Matrix_Size), dtype=torch.float32, device=device)
        count = 0
        for n in List_Subspaces:
            d = hilbert_dim(m, n)
            Global_BS_H[count:count+d, count:count+d] = HamiltonianBS(n, m, m1, m2, device)
            count += d
        BS_Hams[(m1, m2)] = Global_BS_H
    return BS_Hams

#################################################################################
### BeamSplitter Gate Classes (updated to accept external angles):
#################################################################################
class BS_Gate_Subspace_State_Vector(nn.Module):
    """This class describes the action of a single BeamSplitter on a Fock basis state."""
    def __init__(self, n, m, m1, m2, device, angle=None):
        """
        Args:
            - n: number of photons in the system
            - m: number of modes in the system
            - m1: first mode of the beamsplitter
            - m2: second mode of the beamsplitter
            - device: torch device (cpu, cuda, etc...)
            - angle (optional): externally provided angle (a torch.Tensor or nn.Parameter).
              If None, the angle is randomly initialized.
        """
        super().__init__()
        self.mode_tuple = (m1, m2)
        if angle is None:
            self.angle = nn.Parameter(torch.rand((), device=device), requires_grad=True)
        else:
            if not isinstance(angle, nn.Parameter):
                angle = nn.Parameter(angle, requires_grad=True)
            self.angle = angle

    def equivalent_unitary(self, BS_Hamiltonians):
        """Return the equivalent unitary with minimized memory footprint."""
        H = BS_Hamiltonians[self.mode_tuple]
        # Avoid creating intermediate tensor by directly using negated angle
        return torch.matrix_exp(H * (-self.angle))
    
    def forward(self, input_state, BS_Hamiltonians):
        """Feedforward on the input density matrix.
        Args:
            - input_state: an initial density matrix
            - BS_Hamiltonians: dictionary of BS Hamiltonians
        Returns:
            - output density matrix after applying the BS gate
        """
        U = self.equivalent_unitary(BS_Hamiltonians)
        return U.matmul(input_state)

class BS_Gate_Multiple_Subspace_State_Vector(nn.Module):
    """This class describes the action of a single BeamSplitter on a Fock basis state
    over multiple subspaces."""
    def __init__(self, List_Subspaces, m, m1, m2, device, angle=None):
        """
        Args:
            - List_Subspaces: list of subspaces (number of photons) on which the BS gate is applied
            - m: number of modes in the system
            - m1: first mode of the beamsplitter
            - m2: second mode of the beamsplitter
            - device: torch device (cpu, cuda, etc...)
            - angle (optional): externally provided angle (a torch.Tensor or nn.Parameter).
              If None, the angle is randomly initialized.
        """
        super().__init__()
        self.mode_tuple = (m1, m2)
        self.subspaces = List_Subspaces
        if angle is None:
            self.angle = nn.Parameter(torch.rand((), device=device), requires_grad=True)
        else:
            if not isinstance(angle, nn.Parameter):
                angle = nn.Parameter(angle, requires_grad=True)
            self.angle = angle

    def equivalent_unitary(self, BS_Hamiltonians):
        """Return the equivalent unitary with minimized memory footprint."""
        H = BS_Hamiltonians[self.mode_tuple]
        # Avoid creating intermediate tensor by directly using negated angle
        return torch.matrix_exp(H * (-self.angle))

    
    def forward(self, input_state, BS_Hamiltonians):
        """Feedforward on the input density matrix.
        Args:
            - input_state: an initial density matrix
            - BS_Hamiltonians: dictionary of BS Hamiltonians
        Returns:
            - output density matrix after applying the BS gate
        """
        U = self.equivalent_unitary(BS_Hamiltonians)
        return U.matmul(input_state)

#################################################################################
### VQC Models (updated to accept external angles at construction):
#################################################################################
class BS_VQC_Subspace_State_Vector(nn.Module):
    """This module describes the action of a quantum layer with BS gates (single subspace)."""
    def __init__(self, n, m, list_gates, device, angles=None):
        """
        Args:
            - n: number of photons in the system
            - m: number of modes in the system
            - list_gates: list of tuples (m1, m2) representing the modes affected by each BS gate
            - device: torch device (cpu, cuda, etc...)
            - angles (optional): tensor or list of external angles (length must equal len(list_gates)).
              If provided, each gate is constructed using the corresponding angle.
        """
        super().__init__()
        self.n = n
        self.m = m
        self.device = device
        self.BS_Hamiltonians = BS_Hamiltonians(n, m, list_gates, device)
        if angles is None:
            self.VQC = nn.ModuleList(
                BS_Gate_Subspace_State_Vector(n, m, m1, m2, device)
                for (m1, m2) in list_gates
            )
        else:
            if isinstance(angles, torch.Tensor):
                angles = list(angles)
            assert len(angles) == len(list_gates), "Length of angles must match number of gates."
            self.VQC = nn.ModuleList(
                BS_Gate_Subspace_State_Vector(n, m, m1, m2, device, angle=angles[i])
                for i, (m1, m2) in enumerate(list_gates)
            )

    def equivalent_unitary(self):
        """Return the equivalent unitary of the full BS VQC."""
        output = torch.eye(hilbert_dim(self.m, self.n), device=self.device)
        for BS in self.VQC:
            output = BS(output, self.BS_Hamiltonians)
        return output

    def forward(self, input_state):
        """Optimized forward pass."""
        # Ensure consistent data type
        if input_state.dtype != self.dtype:
            input_state = input_state.to(self.dtype)
        
        input_state = input_state.unsqueeze(-1)
        
        # Process gates in small batches for better performance
        batch_size = min(5, len(self.VQC))
        for i in range(0, len(self.VQC), batch_size):
            end_idx = min(i + batch_size, len(self.VQC))
            # Process this batch
            for j in range(i, end_idx):
                input_state = self.VQC[j](input_state, self.BS_Hamiltonians)
        
        input_state = input_state.squeeze(-1)
        return input_state

class BS_VQC_Multiple_Subspace_State_Vector(nn.Module):
    """This module describes the action of a quantum layer with BS gates over multiple subspaces."""
    def __init__(self, List_Subspaces, m, list_gates, device, angles=None):
        """
        Args:
            - List_Subspaces: list of subspaces (number of photons) on which the BS gates are applied
            - m: number of modes in the system
            - list_gates: list of tuples (m1, m2) representing the modes affected by each BS gate
            - device: torch device (cpu, cuda, etc...)
            - angles (optional): tensor or list of external angles (length must equal len(list_gates)).
              If provided, each gate is constructed using the corresponding angle.
        """
        super().__init__()
        self.List_Subspaces = List_Subspaces
        self.m = m
        self.device = device
        self.BS_Hamiltonians = BS_Hamiltonians_Subspaces(List_Subspaces, m, list_gates, device)
        if angles is None:
            self.VQC = nn.ModuleList(
                BS_Gate_Multiple_Subspace_State_Vector(List_Subspaces, m, m1, m2, device)
                for (m1, m2) in list_gates
            )
        else:
            if isinstance(angles, torch.Tensor):
                angles = list(angles)
            assert len(angles) == len(list_gates), "Length of angles must match number of gates."
            self.VQC = nn.ModuleList(
                BS_Gate_Multiple_Subspace_State_Vector(List_Subspaces, m, m1, m2, device, angle=angles[i])
                for i, (m1, m2) in enumerate(list_gates)
            )

    def equivalent_unitary(self):
        """Return the equivalent unitary of the full BS VQC (multiple subspaces)."""
        total_dim = sum([hilbert_dim(self.m, n) for n in self.List_Subspaces])
        output = torch.eye(total_dim, device=self.device)
        for BS in self.VQC:
            output = BS(output, self.BS_Hamiltonians)
        return output

    def forward(self, input_state):
        """Feedforward on the input density matrix.
        Args:
            - input_state: an initial density matrix
        Returns:
            - output density matrix after applying the full BS VQC (multiple subspaces)
        """
        input_state = input_state.unsqueeze(-1)
        for BS in self.VQC:
            input_state = BS(input_state, self.BS_Hamiltonians)
        input_state = input_state.squeeze(-1)
        return input_state
