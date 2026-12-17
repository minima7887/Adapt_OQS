"""Single-system spectral encoding, following GITS_v14/main_v1.3.tex.

rho = T diag(p) T†, q_x = <T_x|L(rho)|T_x>, and v_j = vec(-i[P_j,rho]).
Each step freezes q and A, then applies p_next=p+tau*q and T_next=exp(-i*tau*A)T.
The exponential is of the complete fitted A, not an ordered Pauli product.
Weights are not trace-normalized or clipped; Euler weight updates can become
negative for an excessively large step. This module does not implement circuit
compression. The doubled-space simulator and shared OMP/tuner are independent.
"""

from copy import deepcopy

import numpy as np
import qutip as qt
import scipy as sp
import time
import os
import sys
import random
import copy

from numpy.core.arrayprint import array_str
from sympy.codegen.ast import float64

# from Cython.Utility.MemoryView import order
# from decorator import append

import MT_QI_Basic.MT_Qubits as MTQ
from GITS_Package import error_calcu as EC
import GITS_Package.select_Pauli as SP
import GITS_Package.assist_fun as AF
import GITS_Package.tuner as TU
from MT_QI_Basic.MT_Qubits import Pauli_index

class GITS:
    def __init__(self, n, Xs, Ys, domains, taus, N, px0, T0, Pauli_index_0):
        self.n = n  # number of qubits
        self.Xs = Xs  # dynamical parameter
        self.Ys = Ys  # dynamical parameter
        self.N = N    # number of steps
        self.px0 = px0   # eigen values for the initial state
        self.T0 = T0    # T0|x> eigen state for the initial state
        self.x_states = MTQ.string_states(n)  # qubit string basis
        self.Dims = [[2]*(n),[2]*(n)]   # dimension for the qubit system operators
        self.VDims = [[2]*(2*n),[1]*(2*n)]  # dimension for the vectorlized state
        self.Q_Id = qt.Qobj(qt.qeye(2 ** self.n), self.Dims)


        self.if_dyna_tau = taus[0]   # dynmaic step length or not
        self.taus = taus   # tau parameters
        self.tau_fix =  taus[4]
        self.gamma_0 = 0 # 初始 gamma_0

        self.if_greed_dA_cut = domains[0]
        self.domain_error = domains[1]  # domain approximation error
        self.Dmin = domains[2]; self.Dmax = domains[3]; self.add_index = domains[4]
        if not 1 <= self.Dmin <= self.Dmax <= n:
            raise ValueError("require 1 <= Dmin <= Dmax <= n")
        if not self.add_index or any(p not in (1, 2, 3) for p in self.add_index):
            raise ValueError("add_index must contain Pauli labels 1, 2, 3")
        if (not np.all(np.isfinite(taus[1:])) or self.tau_fix <= 0 or
                taus[1] <= 0 or taus[2] <= 0 or taus[3] < 0 or
                taus[3] > taus[2]*self.tau_fix or
                not np.isfinite(self.domain_error) or self.domain_error < 0):
            raise ValueError("invalid error tolerances or time-step settings")


        # create Pauli index --> Pauli tensor dic
        self.Pauli_index_full = MTQ.Pauli_index_inD(n, n, [1,2,3])[1:]
        self.Pauli_str_full = MTQ.Pauli_indexs_to_tensors(self.Pauli_index_full)
        # 建立字典
        self.Pauli_dic = {str(Pauli_index): Pauli_tensor for Pauli_index, Pauli_tensor
                     in zip(self.Pauli_index_full, self.Pauli_str_full)}
        self.Pauli_candidates = [word for word in self.Pauli_index_full
                                if self.Dmin <= np.count_nonzero(word) <= self.Dmax
                                and all(p == 0 or p in self.add_index for p in word)]

        self.Pauli_index_0 = Pauli_index_0
        self.Pauli_str_0 = [self.Pauli_dic[str(Pauli_id)] for Pauli_id in Pauli_index_0]

        L0 = sum([qt.tensor(Y.trans(), X) + qt.tensor(X.conj(), Y.dag())\
                 for X, Y in zip(self.Xs, self.Ys)])
        self.L = qt.Qobj(L0, dims=[[2]*(2*n),[2]*(2*n)])


    '''下面在扩展空间(isomorphic spaces)中计算方法'''

    def double_Tx(self,Tx):
        return qt.tensor(Tx.conj(), Tx)
    
    def double_MN(self,M,N):
        return qt.tensor(M,N) + qt.tensor(N.conj(),M.conj())

    def Tx(self,T):
        Tx_s = [T*x for x in self.x_states]
        return Tx_s

    def Vrho_or_dVrho_p(self, px, Tx):  ##  calculate dVrho_p or Vrho
        Vrho = qt.Qobj(sum([dp_x * self.double_Tx(T_x) for dp_x,T_x in zip(px, Tx)]))
        return Vrho

    def calculate_dpx(self, Vrho, Tx):
        # Eq. appendix_dotpx: q=Qp, evaluated as diagonal matrix elements of L(rho).
        TTs = [self.double_Tx(T_x) for T_x in Tx]
        return [float(np.real((TT_x.dag() * self.L * Vrho))) for TT_x in TTs]

    def vj(self, Pauli_j, px, Tx):
        # Eq. appendix_single_step_vj: vec(-i[P_j,rho]); Hermitian matrix tangent.
        sigma_j = self.Pauli_dic[str(Pauli_j)]
        return sum([p_x * self.double_MN((- 1j * sigma_j * T_x).conj(), T_x) for p_x, T_x in zip(px, Tx)])

    def vjs_expand(self, vjs, px, Tx, Pauli_index_add):
        """
        :param vjs: 现有的 Pauli_index 对应的 vjs
        :param Pauli_index_add: 添加的 Pauli_index
        :return: 添加 Pauli_index 后对应的 vjs
        """
        vjs_added = [self.vj(Pauli_j, px, Tx) for Pauli_j in Pauli_index_add]
        return vjs  + vjs_added

    def vjs_shrik(self, vjs, Pauli_index, Pauli_index_reduce): ## vjs 由Pauli_index 生成
        take_id = [i for i, v in enumerate(Pauli_index) if v not in Pauli_index_reduce]
        return [vjs[i] for i in take_id]

    def S_shrink(self, S, Pauli_index, Pauli_index_reduce):  #  S 由 Pauli index 产生
        take_id = [i for i, v in enumerate(Pauli_index) if v not in Pauli_index_reduce]
        S_new = S[np.ix_(take_id, take_id)]
        return S_new

    def b_shrink(self, b, Pauli_index, Pauli_index_reduce):  ###缩减 b，根据Pauli_index_reduce添加新的行和列###
        take_id = [i for i, v in enumerate(Pauli_index) if v not in Pauli_index_reduce]
        b_new = b[np.ix_(take_id)]
        return b_new

    def calculate_b_j(self, j, vjs, Phi):
        return np.real( ((vjs[j]).dag()*Phi))

    def calculate_S_jk(self, j, k, vjs):
        return  np.real( ((vjs[j]).dag() * vjs[k]))

    def S_expand(self, S, Pauli_index_add, vjs):
        """
        ###扩展矩阵S，根据Pauli_index_added添加新的行和列###
        :param S: 初始的S
        :param Pauli_index_add: 添加的 Pauli index
        :param vjs:  添加后的 Pauli index 对应的 vjs
        :return: 扩展后 vjs 对应的新 S
        """
        Dim_old = S.shape[0]; Dim_new = Dim_old + len(Pauli_index_add)
        S_new = np.zeros((Dim_new, Dim_new), dtype=np.float64)
        for j in range(0, Dim_new):
            for k in range(max([j, Dim_old]), Dim_new):
                S_new[j, k] = self.calculate_S_jk(j, k, vjs)
                if j != k: S_new[k, j] = S_new[j, k]
        S_new[:Dim_old, :Dim_old] = S
        return S_new

    def b_expand(self, b, Pauli_index_add, vjs, Phi):
        """
        ###扩展向量b，根据Pauli_index_added添加新的行和列###
        :param b:
        :param Pauli_index_add: 添加的 Pauli index
        :param vjs: 添加后的 Pauli index 对应的 vjs
        :param Phi:
        :return 一维arraay : 扩展后对应的新 b
        """
        Dim_old = b.shape[0]; Dim_new = Dim_old + len(Pauli_index_add)
        b_new = np.zeros(Dim_new, dtype=np.float64)
        for j in range(Dim_old, Dim_new):
            b_new[j] = self.calculate_b_j(j,vjs,Phi)
        b_new[:Dim_old] = b
        return b_new

    def calculate_a(self, S, b):
        a = sp.linalg.lstsq(S, b)[0]  # 用最小二乘法解线性方程组(更精确) #
        # a = sp.linalg.pinv(S) @ b #用伪逆解线性方程组
        return a

    def dA(self, a, Pauli_index):
        dA = qt.qzero(self.Dims[0])
        for j in range(len(a)):
            dA = dA + a[j] * self.Pauli_dic[str(Pauli_index[j])]
        return dA

    def dT(self, a, Pauli_index, tau):
        """Optional ordered product helper; main() uses the complete exponential."""
        dT = self.Q_Id.copy()
        for j in range(len(a)):
            dT = (-1j * a[j] * tau * self.Pauli_dic[str(Pauli_index[j])]).expm() * dT
        return dT

    def dVrho_e(self, a, vjs):
        zero = qt.Qobj(np.zeros((4**self.n, 1)), dims=self.VDims)
        return sum((a_j*v_j for a_j, v_j in zip(a, vjs)), zero)

    def dVrho_e_Phi_cross(self, dVrho_e, Phi):
        return (dVrho_e.norm())**2 - 2 * np.real((Phi.dag() * dVrho_e))

    #####################################################################################

    @staticmethod
    def _real_fit(V, target):
        # Coefficients of a Hermitian Pauli generator are real.
        return np.linalg.lstsq(np.vstack((V.real, V.imag)),
                               np.r_[target.real, target.imag], rcond=None)[0]

    def _omp_history(self, V, target, tol):
        """Select/refit with real overlaps, including the empty-support solution."""
        support, a = [], np.empty(0, dtype=float)
        residual = target.copy()
        supports, matrices, coefficients = [[]], [V[:, :0].copy()], [a.copy()]
        errors = [float(np.linalg.norm(residual))]
        # D²-D is a universal upper bound; degeneracy can reduce the actual rank.
        limit = min(V.shape[1], 4**self.n-2**self.n)
        floor = (64*np.finfo(float).eps*np.linalg.norm(target)
                 * (np.linalg.norm(V, axis=0).max() if V.shape[1] else 0))
        for _ in range(limit):
            if errors[-1] <= tol:
                break
            scores = np.abs((V.conj().T @ residual).real)
            scores[support] = -np.inf
            index = int(np.argmax(scores))
            if scores[index] <= floor:
                break  # No available tangent direction can reduce the residual.
            support.append(index)
            selected = V[:, support]
            a = self._real_fit(selected, target)
            residual = target-selected@a
            supports.append(support.copy())
            matrices.append(selected.copy())
            coefficients.append(a.copy())
            errors.append(float(np.linalg.norm(residual)))
        return supports, matrices, coefficients, errors

    def dA_greed(self, vjs_all, Phi, tol):
        V = (np.column_stack([v.full().ravel() for v in vjs_all])
             if vjs_all else np.empty((4**self.n, 0), complex))
        supports, _, coefficients, _ = self._omp_history(V, Phi.full().ravel(), tol)
        return coefficients[-1], [self.Pauli_index_full[j] for j in supports[-1]]

    def dA_greed_0(self, Pauli_tobeadded, px, Tx, Phi, tol):
        vjs = self.vjs_expand([], px, Tx, Pauli_tobeadded)
        V = (np.column_stack([v.full().ravel() for v in vjs])
             if vjs else np.empty((4**self.n, 0), complex))
        supports, matrices, coefficients, errors = self._omp_history(V, Phi.full().ravel(), tol)
        words = [[Pauli_tobeadded[j] for j in support] for support in supports]
        return coefficients, words, matrices, errors

    def fit(self, px, T):
        """Freeze one step's weight rates and fit its unitary tangent direction.

        At degeneracies, a fixed eigenbasis may leave unrepresentable components
        inside a degenerate block. The returned eta records this residual rather
        than assuming a full Pauli pool always yields zero error.
        """
        Tx = self.Tx(T)
        Vrho = self.Vrho_or_dVrho_p(px, Tx)
        dpx = self.calculate_dpx(Vrho, Tx)
        dVrho_p = self.Vrho_or_dVrho_p(dpx, Tx)
        Phi = self.L*Vrho-dVrho_p
        if self.if_greed_dA_cut:
            a_s, words_s, matrices, errors = self.dA_greed_0(
                self.Pauli_candidates, px, Tx, Phi, self.domain_error)
            a, words, V = a_s[-1], words_s[-1], matrices[-1]
            history = [[len(coeff), err] for coeff, err in zip(a_s, errors)]
        else:
            words = [word for word in self.Pauli_index_0 if word in self.Pauli_candidates]
            vjs = self.vjs_expand([], px, Tx, words)
            V = (np.column_stack([v.full().ravel() for v in vjs])
                 if vjs else np.empty((4**self.n, 0), complex))
            a = self._real_fit(V, Phi.full().ravel())
            history = [[len(a), float(np.linalg.norm(Phi.full().ravel()-V@a))]]
        dA = self.dA(a, words)
        dVrho_e = qt.Qobj(V@a, dims=self.VDims)
        eta = float((Phi-dVrho_e).norm())
        kappa = self.error_curvature(Vrho, dVrho_p, dA)
        ratio = self.tau_error_cal(Vrho, dVrho_p, dVrho_e, dA)[0]
        return dict(dpx=dpx, Vrho=Vrho, dVrho_p=dVrho_p, dVrho_e=dVrho_e,
                    coefficients=a, pauli_indices=words, dA=dA,
                    S=(V.conj().T@V).real, b=(V.conj().T@Phi.full().ravel()).real,
                    eta=eta, kappa=kappa, order_ratio_sim=float(ratio),
                    omp_history=history, domain_converged=bool(eta <= self.domain_error))

    def section_expand(self, px, Tx, Phi, vjs, S, b, moved, Pauli_index):
        """
        :param vjs: 当前的V支撑集合
        :param S: 当前的S
        :param b: 当前的b
        :param moved (list): 已经选定移动的 Pauli_index
        :param Pauli_index: 已经加入 moved 的 Pauli_index
        :return: 更新V支撑后的参数更新
        """
        vjs = self.vjs_expand(vjs, px, Tx, moved)
        S = self.S_expand(S, moved, vjs)
        b = self.b_expand(b, moved, vjs, Phi)
        a = self.calculate_a(S, b)
        dVrho_e = self.dVrho_e(a, vjs)
        dA = self.dA(a, Pauli_index)
        return vjs, S, b, a, dVrho_e, dA

    def section_shrink(self, S, b, vjs, Pauli_index, moved, Pauli_index_0):
        vjs = self.vjs_shrik(vjs, Pauli_index_0, moved)
        S = self.S_shrink(S, Pauli_index_0, moved)
        b = self.b_shrink(b, Pauli_index_0, moved)
        a = self.calculate_a(S, b)
        dVrho_e = self.dVrho_e(a, vjs)
        dA = self.dA(a, Pauli_index)
        return vjs, S, b, a, dVrho_e, dA

    def domain_error_cal(self, Phi, dVrho_e):
        residual_vector = Phi - dVrho_e
        # Avoid subtracting large squared norms when the residual is near zero.
        domain_error_i = residual_vector.norm()
        return(domain_error_i, residual_vector)

    def tau_error_cal(self, Vrho, dVrho_p, dVrho_e, dA):
        """Legacy trajectory-curvature ratio, NOT the local state error kappa."""
        sim1thorder = np.sqrt(dVrho_e.norm() ** 2 + dVrho_p.norm() ** 2)
        Id = qt.Qobj(qt.qeye(dA.shape[0]), dims=dA.dims)
        AA = self.double_MN(Id,- 1j * dA)
        sim2thorder = (AA ** 2 * Vrho + 2 * AA * dVrho_p).norm()
        order_ratio_sim = sim2thorder/(2*sim1thorder) if sim1thorder else 0.0
        return order_ratio_sim, sim1thorder, sim2thorder

    def error_curvature(self, Vrho, dVrho_p, dA):
        """kappa=||L²rho-rho_sim''||/2 for Euler weights and exp(-i*tau*A).

        Eq. appendix_compression_ddot_vrho: rho_sim''=K_A²rho+2K_A Qrho,
        where K_A vec(rho)=vec(-i[A,rho]). There is no p'' term in Euler weights.
        """
        K_A = self.double_MN(self.Q_Id, -1j*dA)
        second = K_A*K_A*Vrho + 2*K_A*dVrho_p
        return float((self.L*self.L*Vrho-second).norm()/2)

    def choose_tau(self, eta, kappa):
        """Eq. eq:tau, rationalized to avoid cancellation; an asymptotic estimate."""
        if not self.if_dyna_tau:
            return float(self.tau_fix)
        tolerance, max_ratio, tau_min = self.taus[1:4]
        denominator = eta + np.sqrt(eta*eta + 4*kappa*tolerance)
        tau_max = max_ratio*self.tau_fix
        tau = tau_max if denominator == 0 else min(tau_max, 2*tolerance/denominator)
        if tau < tau_min:
            raise ValueError("error estimate requires tau below tau_min; lower tau_min")
        return float(tau)

    def config_Pauli(self,Pauli_index_0):
        Pauli_index = copy.deepcopy(Pauli_index_0)
        Pauli_index_com = SP.config_Pauli_tobeadded(self.n, self.Dmin, self.Dmax,
                                                            self.add_index, self.Pauli_index_0)
        return Pauli_index, Pauli_index_com

    def add_action(self, moved_D, tobemoved, Pauli_index, moved_num):
        moved = AF.safe_sample(tobemoved, moved_num)
        for one_Pauli_index in moved:
            tobemoved.remove(one_Pauli_index)
        moved_D += moved
        Pauli_index += moved
        return moved, moved_D, Pauli_index

    def overlap_select(self, residual_vector, Pauli_tobeadded, px, Tx):
        """
        参数:
            residual_vector (Qobj ket): 当前残差
            Pauli_tobeadded : 待加入支撑子空间的 Pauli_index
        返回:
            [moved] (list): 选定移动的 Pauli_index s
            Pauli_tobeadded : 剩余的待加入的Pauli_index
        """
        # 计算所有待加入向量与残差的内积，并取绝对值
        overlaps = [abs(self.vj(Pauli_j, px, Tx).dag() * residual_vector) for Pauli_j in Pauli_tobeadded]
        # 选择最大重叠度的向量
        best_idx = np.argmax(overlaps)
        moved = [Pauli_tobeadded[best_idx]]
        Pauli_tobeadded.remove(moved[0])  # 移除取该向量
        # Pauli_tobeadded = [x for x in Pauli_tobeadded if x not in moved]
        return moved, Pauli_tobeadded


    def reduce_action(self, moved_D, tobemoved, Pauli_index, moved_num):
        moved = AF.safe_sample(tobemoved, moved_num)
        for one_Pauli_index in moved:
            tobemoved.remove(one_Pauli_index)
            Pauli_index.remove(one_Pauli_index)
        moved_D += moved
        return moved, moved_D, Pauli_index


    def main(self, path_filename, path_filename_errors, *, verbose=True):
        """Iterate frozen-generator, Euler-weight steps; preserve legacy file columns.

        Error columns 5/6 remain the old curvature ratio and tau*ratio diagnostics.
        Column 7 is eta. Appended column 14 stores kappa and eta*tau+kappa*tau².
        No eigenvalue clipping, trace normalization, or circuit compression is done.
        """
        t, px, T = 0.0, np.asarray(self.px0, dtype=float).copy(), self.T0.copy()
        start = time.time()
        with open(path_filename, "w", encoding="utf-8") as states, \
                open(path_filename_errors, "w", encoding="utf-8") as errors:
            states.write(str([t, px.tolist(), T.full().tolist()])+"\n")
            for i in range(self.N):
                fit = self.fit(px, T)
                tau = self.choose_tau(fit["eta"], fit["kappa"])
                if not np.isfinite(tau) or tau <= 0 or t+tau == t:
                    raise FloatingPointError("time step must be finite, positive, and advance time")
                a, words = fit["coefficients"], fit["pauli_indices"]
                self.Pauli_index = copy.deepcopy(words)
                classified = MTQ.classify_Pauli(words) if words else [[] for _ in range(self.n+1)]
                diagnostic = dict(eta=fit["eta"], kappa=fit["kappa"], tau=tau,
                                  error_estimate=fit["eta"]*tau+fit["kappa"]*tau*tau,
                                  domain_converged=fit["domain_converged"], evolution="expm",
                                  step_control="residual_curvature" if self.if_dyna_tau else "fixed")
                row = [t, fit["dpx"], fit["S"].tolist(), fit["b"].tolist(), a.tolist(),
                       fit["order_ratio_sim"], tau*fit["order_ratio_sim"], fit["eta"],
                       words, [], [], [], fit["omp_history"], classified, diagnostic]
                errors.write(str(row)+"\n")
                # First-order weight map P(tau)=I+tau*Q; full unitary exponential.
                px = px+tau*np.asarray(fit["dpx"])
                T = (-1j*tau*fit["dA"]).expm()*T
                t += tau
                states.write(str([t, px.tolist(), T.full().tolist()])+"\n")
                if verbose:
                    print(f"Progress: {i+1}/{self.N} | t={t:.9g} ps | tau={tau:.6g} | "
                          f"eta={fit['eta']:.6g} | kappa={fit['kappa']:.6g} | "
                          f"estimate={diagnostic['error_estimate']:.6g} | "
                          f"elapsed={time.time()-start:.2f}s")
