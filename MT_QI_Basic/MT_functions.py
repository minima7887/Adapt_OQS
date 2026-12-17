import scipy
import numpy as np
from scipy.special import xlogy

def my_linear_solve(S,b):
    P, L, U = scipy.linalg.lu(S)
    return np.linalg.pinv(U) @ np.linalg.pinv(L) @ np.linalg.inv(P) @ b


'''计算 rho 和 sig 之间的 trce 保真度'''
def trace_fide(rho,sig):
    A = rho - sig
    return np.real(1/2 * (A.dag()*A).sqrtm().tr())

'''计算 rho 和 sig  之间的 保真度'''
def fide(rho,sig,error = 10**(-10) ):
    if rho.tr() < 1-error or rho.tr() > 1+error\
            or sig.tr() < 1-error or sig.tr() > 1+error :
        print('The input Qobj is not trace 1!')
    sq_sig = sig.sqrtm()
    return np.real((sq_sig * rho * sq_sig).sqrtm().tr())

'''计算 rho 和 sig 之间的 L_2 距离'''
def L2_fide(rho,sig):
    A = rho - sig
    return np.sqrt(np.real((A.dag()*A).tr()))

'''计算两组概率之间的 trace distance'''
def trace_distance(pxs,qxs):
    return 1/2  * sum([abs(px-qx) for px,qx in zip(pxs,qxs)])

'''计算两组概率之间的 保真度 distance'''
def fide_distance(pxs,qxs):
    return sum([np.sqrt(px*qx) for px,qx in zip(pxs,qxs)])

'''计算一组正数px的 熵'''
def entropy_pxs(pxs,base):
    entropy = 0
    for px in pxs:
        if px > 10**(-10):
            entropy += -1 *px * np.log(px)/np.log(base)
    else: pass
    return entropy

'''计算两组正数的 熵差（相对熵相干性）'''
def Re_coherence_pxs(pxs,qxs,base):
    return entropy_pxs(pxs,base) - entropy_pxs(qxs,base)


def l1_coherence(states):
    """Sum the absolute off-diagonal entries of each site-basis matrix at its input scale."""
    states = np.asarray(states)
    off_diagonal = ~np.eye(states.shape[-1], dtype=bool)
    return np.abs(states[..., off_diagonal]).sum(axis=-1)


def relative_entropy_coherence(states):
    """Site-basis entropy difference in nats, retaining the input trace.

    Accept a density matrix or a batch of matrices. Return NaN for a matrix
    outside the relative roundoff tolerance for Hermiticity or positivity.
    """
    states = np.asarray(states)
    adjoints = states.conj().swapaxes(-1, -2)
    tolerance = 1e-10 * np.linalg.norm(states, axis=(-2, -1))
    eigenvalues = np.linalg.eigvalsh((states + adjoints) / 2)
    valid = ((np.linalg.norm(states - adjoints, axis=(-2, -1)) <= tolerance)
             & (eigenvalues[..., 0] >= -tolerance))
    populations = np.diagonal(states, axis1=-2, axis2=-1).real.clip(min=0)
    eigenvalues = eigenvalues.clip(min=0)
    difference = (xlogy(eigenvalues, eigenvalues) - xlogy(populations, populations)).sum(axis=-1)
    return np.where(valid, difference, np.nan)
