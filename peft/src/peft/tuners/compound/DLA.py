import torch
from scipy.special import binom

from Linear_Optics import HamiltonianBS
from RBS_toolbox import RBS_generalized, FBS_HW_function


################################################################################
import numpy as np
#from qutip import *
from numpy.linalg import matrix_rank as rank
import matplotlib.pyplot as plt
from tqdm import tqdm

from RBS_toolbox import FBS_HW_function, RBS_qubits_Graph, map_RBS, Edge

################################################################################
### Toolbox for Dynamical Lie Algebra Calculus:
################################################################################
def Hamiltonian_RBS_subspace_k(i, j, n, k, mapping_RBS, device='cpu'):
    """ Given two qubits on which the RBS will be applied, output
    the equivalent Hamiltonian in the subspace of n qubits and Hamming 
    weight k.
    Args:
        - i (int): first qubit on which the RBS is applied
        - j (int): second qubit on which the RBS is applied
        - n (int): number of qubits
        - k (int): Hamming weight
        - mapping_RBS (dict): mapping of the RBS (see RBS_toolbox.py)
    Outpus:
        - H_RBS (torch matrix): Hamiltonian in the subspace of n qubits and Hamming
            weight k.
    """
    H_RBS = torch.zeros(int(binom(n,k)), int(binom(n,k)), dtype=torch.complex64, device=device)
    RBS_equivalent_rotations = RBS_generalized(i, j, n, k, mapping_RBS)
    for tuple in RBS_equivalent_rotations:
        a,b = tuple
        H_RBS[a][b], H_RBS[b][a] = 1j, -1j
    return H_RBS

def Hamiltonian_FBS_subspace_k(i, j, n, k, mapping_RBS, device='cpu'):
    """ Given two qubits on which the FBS will be applied, output
    the equivalent Hamiltonian in the subspace of n qubits and Hamming 
    weight k.
    Args:
        - i (int): first qubit on which the FBS is applied
        - j (int): second qubit on which the FBS is applied
        - n (int): number of qubits
        - k (int): Hamming weight
        - mapping_RBS (dict): mapping of the RBS (see RBS_toolbox.py)
    Outpus:
        - H_FBS (torch matrix): Hamiltonian in the subspace of n qubits and Hamming
            weight k.
    """
    H_FBS = torch.zeros(int(binom(n,k)), int(binom(n,k)), dtype=torch.complex64, device=device)
    for a in range(int(binom(n,k))):
        for b in range(int(binom(n,k))):
            H_FBS[a][b] = (-1)**(FBS_HW_function(i,j,b,mapping_RBS))*1j
    return H_FBS

def DLA_generators_subspace_k(list_gates, n, k, type_gate='RBS'):
    """ Given a list of gates and the type of this gate (RBS or Linear Optical 
    BeamSplitter gates), output the list of Hamiltonian matrices of each gate in the
    subspace of n qubits and Hamming weight/number of particles k.
    Args:
        - list_gates (list): list of gates (each gate is a tuple of two qubits (int))
        - n (int): number of qubits
        - k (int): Hamming weight
        - type_gate (str): type of the gate ('RBS' or 'BS')
    Output:
        - list_generators (list): list of Hamiltonian matrices in the subspace of n qubits
            and Hamming weight/number of particles k.
    """
    if type_gate.lower() == 'rbs':
        mapping_RBS = map_RBS(n,k)
        list_unique_gates = list(set(list_gates))
        list_generators = [Hamiltonian_RBS_subspace_k(i,j,n,k,mapping_RBS) for i,j in list_unique_gates]
    elif type_gate.lower() == 'bs':
        list_unique_gates = list(set(list_gates))
        list_generators = [HamiltonianBS(k,n, i, j) for i,j in list_gates]
    else:
        raise ValueError('The type of gate is not recognized. Please choose between RBS, FBS or BS.')
    return list_generators

################################################################################
# Builds the Lie algebra matrix from the list of control hamiltonians lHam
################################################################################
def buildLieAlgMat(generators):
    """ Given a list of generators, this function outputs a matrix W with each column
    an element of the DLA basis.
    Args:
        - generators (list): list of generators of the DLA (torch matrices)
    """
    H_0 = generators[0]
    lHam = generators[1:]
    s,n = lHam[0].shape
    W = torch.zeros((n**2, n**2), dtype=torch.complex64)
    zeros_col = torch.zeros(n**2)

    W[:,0] = H_0.flatten()
    # r tracks the number of columns
    r = 1
    # Contains the list of independant hamiltonian
    # It is equivalent to take the columns of W but more convenient to store them like that
    indepHam = [H_0]
    # We add the control hamiltonians as long as they are linearly independant
    for H in lHam:
        a = H
        W[:,r] = a.flatten()
        # If the rank is not increased by adding the column, we discard it
        if rank(W) == r:
            W[:,r] = zeros_col
        else:
            r += 1
            indepHam.append(H)
    r0 = 0
    rn = r
    # We perform any possible commutators and add them in W if it increases the rank
    while rn != r0 and rn < n**2:
        for i in range(r0, rn):
            for j in range(i):
                H = torch.matmul(indepHam[i], indepHam[j]) - torch.matmul(indepHam[j], indepHam[i])
                a = H
                W[:,r] = a.flatten()
                # If the rank is not increased by adding the column, we discard it
                if rank(W) == r:
                    W[:,r] = zeros_col
                else:
                    r += 1
                    indepHam.append(H)
                    # If the matrix is full, we return
                    if r == n**2:
                        return W
        r0 = rn
        rn = r
    return W ## Big matrix with vectorized version of basis of lie algebra
