import qutip as qt
import random
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import expm_multiply


from autograd.core import VJPNode
from pandas.io.formats.format import VALID_JUSTIFY_PARAMETERS


# exp（列向量）方法解方程  benchmarking
def column_exp_solve(n,Dims,rho0,Xs,Ys,t):
    V_rho0 = qt.Qobj(qt.operator_to_vector(rho0),dims = [[2**(2*n)],[1]])
    L = sum([qt.tensor(Y.trans(),X)+qt.tensor(X.conj(),Y.dag()) for X,Y in zip(Xs,Ys)])
    L = qt.Qobj(L,dims = [[2**(2*n)],[2**(2*n)]])
    V_rhot = (L*t).expm() * V_rho0
    rhot = qt.vector_to_operator(qt.Qobj(V_rhot,dims = [Dims,[1]*n]))
    # rhot = rhot / rhot.tr()    ###############  归一化  #################
    return rhot

def column_exp_solve_large(n,Dims,rho0,Xs,Ys,tlist):
    V_rho0 = qt.Qobj(qt.operator_to_vector(rho0),dims = [[2**(2*n)],[1]])
    L = sum([qt.tensor(Y.trans(),X)+qt.tensor(X.conj(),Y.dag()) for X,Y in zip(Xs,Ys)])
    L = qt.Qobj(L,dims = [[2**(2*n)],[2**(2*n)]])

    L_sp = csc_matrix(L.full().astype(np.complex128))
    V_rho0_np = qt.operator_to_vector(V_rho0).full().flatten()
    expLt_Vrho0_s = [expm_multiply(L_sp * t, V_rho0_np) for t in tlist]

    rhots = [qt.vector_to_operator(qt.Qobj(V_rhot,dims = [Dims,[1]*n])) for V_rhot in expLt_Vrho0_s]
    ###############  归一化  #################
    # rhots_normlized = [rhot / rhot.tr() for rhot in rhots]
    return rhots


def effi_calcu(pis,tis,gamma):
    return 2 * gamma * sum([pi*ti for pi,ti in zip(pis,tis)])

def safe_sample(tobeadded, number_added):
    # 如果要选取的数量大于列表长度，则返回整个列表
    if number_added > len(tobeadded):
        return tobeadded
    return random.sample(tobeadded, number_added)

def intersection_list(list1,list2):  #give the intersection between list1 and list2
    return [item for item in list1 if item in list2]

def expand_S(S, Pauli_index_added):      ###扩展矩阵S，根据Pauli_index_added添加新的行和列###
    Dim_old = S.shape[0]
    Dim_new = Dim_old + len(Pauli_index_added)
    S_new = np.zeros((Dim_new,Dim_new),dtype=float)
    for j in range(0,Dim_new):
        for k in range(max([j,Dim_old]),Dim_new):
            if j != k:
                S_new[j,k] = 1
                S_new[k,j] = S_new[j,k]
            else:
                S_new[j,k] = 2
    S_new[:Dim_old, :Dim_old] = S
    return S_new

def expand_b(b, Pauli_index_added):
    Dim_old = b.shape[0]
    Dim_new = Dim_old + len(Pauli_index_added)
    b_new = np.zeros(Dim_new,dtype=float)
    for j in range(Dim_old,Dim_new):
        b_new[j] = 1
    print(b_new)
    b_new[:Dim_old] = b
    return b_new


def merge_Pauli_groups(a,b):
    if a==[]:
        merged = b
    elif b==[]:
        merged = a
    else:
        merged = [s+t for s,t in zip(a,b)]
    return merged


def orthogonal_matching_pursuit(V, Phi, domain_error, max_iter=None):
    """
    Orthogonal Matching Pursuit (OMP) Algorithm.
    Parameters:
        V (ndarray): The dictionary matrix of shape (m, n).
        Phi (ndarray): The target vector of shape (m,).
        domain_error (float): Tolerance for the residual. Algorithm stops when residual norm < domain_error.
        max_iter (int): Maximum number of iterations. Default is min(m, n).
    """
    m, n = V.shape
    if max_iter is None:
        max_iter = min(m, n)
    # Initialize variables
    residual = Phi.copy()  # Initial residual
    support_ids = []
    error_rates = []
    V_support_s = []
    support_ids_s = []
    a_support_s =[]

    error_rate = np.linalg.norm(residual)
    if error_rate < domain_error:
        # Keep the empty-support branch shape-compatible with the normal return path.
        support_s_0 = [[]]
        V_s_0 = [np.empty((m, 0), dtype=V.dtype)]
        a_support_s_0 = [np.empty((0,), dtype=float)]
        error_rates_0 = [error_rate]
        return support_s_0, V_s_0, a_support_s_0, error_rates_0
    else:
        for _ in range(max_iter):
            # Step 1: Find the index of the column most correlated with the residual
            correlations = V.T.conjugate() @ residual
            best_idx = np.argmax(np.abs(correlations))
            # Step 2: Update the support_ids set
            if best_idx not in support_ids:
                support_ids.append(best_idx)
            # Step 3: Solve the least squares problem on the support_ids set
            Vjs = V[:, support_ids]  # Sub-matrix of A with columns in the support_ids set
            a_support = np.linalg.lstsq(Vjs, Phi, rcond=None)[0]  # Solve least squares
            # Step 4: Update the residual
            residual = Phi - Vjs @ a_support
            # Check stopping condition
            error_rate = np.linalg.norm(residual)
            error_rates.append(error_rate)
            V_support_s.append(Vjs.copy())
            support_ids_s.append((support_ids).copy())    ####  深拷贝  #####
            a_support_s.append( a_support.real.copy() )
            if error_rate < domain_error:
                break
        return support_ids_s, V_support_s, a_support_s, error_rates


def transverse_field_ising(N, J, h):  ## 横场 Ising 模型
    H = 0
    for k in range(N - 1):
        # σ_z^{(k)} * σ_z^{(k+1)}
        op_list = [qt.qeye(2)] * N
        op_list[k] = qt.sigmaz()
        op_list[k + 1] = qt.sigmaz()
        H += -J * qt.tensor(op_list)

    for k in range(N):
        # - h * σ_x^{(k)}
        op_list = [qt.qeye(2)] * N
        op_list[k] = qt.sigmax()
        H += -h * qt.tensor(op_list)

    return H
