import numpy as np
import qutip as qt

import MT_QI_Basic.MT_Qubits as MTQ


##### 将L^\dagger 转化为 (M,N) #######
def S_Ldag(Xs,Ys):
    Ms = [Y.conj() for Y in Ys]
    Ns = [X.dag() for X in Xs]
    return [[M, N] for M, N in zip(Ms, Ns)]

##### 将L^\dagger L 转化为 (M,N) #######
def S_LdagL(Xs,Ys):
    Ms = [Y1.conj() * Y2.trans() for Y1 in Ys for Y2 in Ys]\
         + [Y1.conj() * X2.conj() for Y1 in Ys for X2 in Xs]
    Ns = [X1.dag() * X2 for X1 in Xs for X2 in Xs]\
         + [X1.dag() * Y2.dag() for X1 in Xs for Y2 in Ys]
    return [[M, N] for M, N in zip(Ms, Ns)]

########## A^2, A^3, A^4 转化为 (M,N)  ##########
def S_A2(dA,Q_Id):
    return [[-(dA ** 2).conj(), Q_Id], [dA.conj(), dA]]

def S_A3(dA,Q_Id):
    return [[-1j * (dA ** 3).conj(), Q_Id], [3 * 1j * (dA ** 2).conj(), dA]]

def S_A4(dA,Q_Id):
    return [[3*(dA**2).conj(), dA**2], [-4*(dA**3).conj(), dA],\
            [(dA**4).conj(), Q_Id]]

########## AL, A^2L 转化为 (M,N) 的集合
def S_AL(dA,Xs,Ys):
    return [[1j * dA.conj() * Y.trans(), X] for X, Y in zip(Xs, Ys)] \
            + [[Y.trans(), -1j * dA * X] for X, Y in zip(Xs, Ys)]

def S_A2L(dA,Xs,Ys):
    return [[2*dA.conj() * Y.trans(), dA * X] for X, Y in zip(Xs, Ys)] \
             + [[-X.conj(), dA**2 * Y.dag()] for X, Y in zip(Xs, Ys)] \
             + [[-Y.trans(), dA**2 * X] for X, Y in zip(Xs, Ys)]

#计算导数的模的函数
def inner_ee(px,T,dA,M,N,x_states):
    term=0
    for p_x,x in zip(px,x_states):
        for p_y,y in zip(px,x_states):
            term += 2*p_x*p_y* np.real( ((T*x).dag()*dA*M.trans()*dA*T*y)[0,0] * ((T*y).dag()*N*T*x)[0,0] \
                    + ((T*x).dag()*dA*N.dag()*dA*T*y)[0,0] * ((T*y).dag()*M.conj()*T*x)[0,0] \
                    - ((T*x).dag()*M.trans()*dA*T*y)[0,0]*((T*y).dag()*N*dA*T*x)[0,0] \
                    - ((T*x).dag()*N.dag()*dA*T*y)[0,0]*((T*y).dag()*M.conj()*dA*T*x)[0,0] )
    return term

def inner_pe(dpy_py,px,T,dA,M,N,x_states):
    term=0
    for p_x,x in zip(px,x_states):
        for dp_p_y,y in zip(dpy_py,x_states):
            term += 2*p_x*dp_p_y* np.imag( ((T*x).dag()*N.dag()*T*y)[0,0] * ((T*y).dag()*M.conj()*dA*T*x)[0,0]\
                               +((T*x).dag()*M.trans()*T*y)[0,0] * ((T*y).dag()*N*dA*T*x)[0,0] )
    return term

def inner_pp(dpy_py,dpx_px,T,M,N,x_states):
    term=0
    for dp_p_x,x in zip(dpx_px,x_states):
        for dp_p_y,y in zip(dpy_py,x_states):
            term += 2*dp_p_x*dp_p_y *np.real( ((T*x).dag()*M.trans()*T*y)[0,0] * ((T*y).dag()*N*T*x)[0,0] )
    return term

# 计算向量态的一阶导数的模
'''计算正确'''
def sim_1th_order(px, T, dpx, dA, x_states):
    term1 = sum([2 * p**2 * ((T*x).dag() *dA**2* T*x)[0,0] for p,x in zip(px, x_states)])
    term2 = sum([2 * p_x*p_y * np.abs(((T*y).dag() *dA* T*x)[0,0])**2 \
                 for p_x, x in zip(px, x_states) for p_y, y in zip(px, x_states)])
    term3 = sum([dp**2 for dp in dpx])
    return np.sqrt( np.abs(np.real(term1 - term2 + term3)) )

# 计算方长演化的向量态的二阶导数的模
def eq_2th_order(px, T, dpx, dA, SLdagL, x_states):
    term1 = sum([inner_ee(px, T, dA, M, N, x_states) for M, N in SLdagL])
    term2 = sum([inner_pp(dpx, dpx, T, M, N, x_states) for M, N in SLdagL])
    term3 = sum([inner_pe(dpx, px, T, dA, M, N, x_states) for M, N in SLdagL])
    return np.sqrt(term1 + term2 + 2 * term3)

# 计算simulator的向量态的二阶导数的模
'''计算正确'''
def sim_2th_order(px, T, dpx, SA2, SA3, SA4, x_states):
    term1 = sum([inner_pp(px, px, T, M, N, x_states) for M, N in SA4])
    term2 = sum([inner_pp(px, dpx, T, M, N, x_states) for M, N in SA3])
    term3 = sum([inner_pp(dpx, dpx, T, M, N, x_states) for M, N in SA2])
    return np.sqrt( np.abs(term1 + 4 * term2 - 4 * term3) )

def diff_eq_sim_2th_order(px, T, dpx, dA, SAL, SA2L, x_states):  # 计算方程和演化的二阶导数态的差的模
    term1 = sum([inner_pe(px, px, T, dA, M, N, x_states) for M, N in SA2L])
    term2 = sum([inner_pp(px, dpx, T, M, N, x_states) for M, N in SA2L])
    term3 = sum([inner_pp(dpx, dpx, T, M, N, x_states) for M, N in SAL])
    term4 = sum([inner_pe(dpx, px, T, dA, M, N, x_states) for M, N in SAL])
    return term1 + term2 - 2 * term3 - 2 * term4

# 计算一阶导数的误差（无时间t）
'''计算正确'''
def first_order_error(px, T, dpx, dA, SLdag, SLdagL, x_states, sim_1th_order):
    term1 = sim_1th_order
    term2 = sum([inner_pp(px, px, T, M, N, x_states) for M, N in SLdagL])
    term3 = sum([inner_pp(px, dpx, T, M, N, x_states) for M, N in SLdag])
    term4 = sum([inner_pe(px, px, T, dA, M, N, x_states) for M, N in SLdag])
    summation =  np.abs(term1**2 + term2 - 2 * np.real(term3) - 2 * np.real(term4))
    return np.sqrt(summation)

'''在扩展空间(isomorphic spaces)中计算'''

def Vrho(px, T, x_states):
    V_rho = sum([p * qt.tensor(T.conj() * x, T * x) for p, x in zip(px, x_states)])
    return V_rho

def dVrho_p(dpx, T, x_states):
    dVrho_p = sum([dp * qt.tensor(T.conj() * x, T * x) for dp, x in zip(dpx, x_states)])
    return dVrho_p

def dVrho_e(px, T, x_states, a, Pauli_index):
    dVrho_e_0 = qt.tensor(x_states[0], x_states[0])
    dVrho_e =  qt.Qobj(np.zeros(dVrho_e_0.shape),dVrho_e_0.dims)
    for ai,Pauli_id in zip(a, Pauli_index):
        sigmai = MTQ.Pauli_id_to_tensor(Pauli_id)
        for p,x in zip(px,x_states):
            term0 = 1j * ai * p * (qt.tensor(sigmai.conj() * T.conj()*x, T*x)\
                                   -1 * qt.tensor(T.conj()*x, sigmai * T*x))
            dVrho_e = dVrho_e + term0
    return dVrho_e

def Phi(px, dpx, T, x_states, L):
    dVrho_p_ins = dVrho_p(dpx, T, x_states)
    Vrho_ins = Vrho(px, T, x_states)
    L_Vrho = L * Vrho_ins
    return L_Vrho - dVrho_p_ins

def dVrho_e_Phi_cross(Phi, px, T, x_states, a, Pauli_index):
    dVrho_e_ins = dVrho_e(px, T, x_states, a, Pauli_index)
    return dVrho_e_ins.norm() - 2 * np.real((Phi.dag() * dVrho_e_ins)[0,0])

def sim_1th_order_0(px, T, dpx, a, x_states, Pauli_index):
    dVrho_p_ins = dVrho_p(dpx, T, x_states)
    dVrho_e_ins = dVrho_e(px, T, x_states, a, Pauli_index)
    dVrho = dVrho_p_ins + dVrho_e_ins
    return dVrho.norm(),dVrho

def first_order_error_0_1(px,T, x_states, a, Pauli_index, Phi):
    dVrho_e_Phi = dVrho_e_Phi_cross(Phi, px, T, x_states, a, Pauli_index)
    return  (Phi.norm())**2 + dVrho_e_Phi




'''计算正确'''
def sim_2th_order_0(px, T, dpx, dA, x_states):  # 计算simulator的向量态的二阶导数的模
    Vrho = sum([p * qt.tensor(T.conj()*x, T*x) for p,x in zip(px, x_states)])
    dPx = sum([dp * qt.tensor(T.conj()*x, T*x) for dp,x in zip(dpx, x_states)])
    Id = qt.Qobj(qt.qeye(dA.shape[0]),dims=dA.dims)
    AA= 1j *( qt.tensor(dA.conj(),Id) - qt.tensor(Id,dA) )
    ccddrho = AA**2 * Vrho + 2*AA* dPx
    return ccddrho.norm(),ccddrho

'''计算正确'''
def first_order_error_0(px, T, dpx, a, L, x_states, Pauli_index):
    dVrho_norm,dVrho = sim_1th_order_0(px, T, dpx, a, x_states, Pauli_index)
    # Qxshape = dVrho.shape
    # Qxdims = dVrho.dims
    # L_Vrho = qt.Qobj(np.zeros(Qxshape),Qxdims)
    # for p,x in zip(px,x_states):
    #     for X,Y in zip(Xs,Ys):
    #         term =  p *(qt.tensor(Y.trans() * T.conj()*x, X * T*x) + \
    #                             qt.tensor(X.conj() * T.conj()*x, Y.dag() * T*x))
    #         L_Vrho = L_Vrho + term
    Vrho = sum([p * qt.tensor(T.conj() * x, T * x) for p, x in zip(px, x_states)])
    L_Vrho_0 = L * Vrho
    delta_Vrho = dVrho - L_Vrho_0
    # term1 = dVrho_norm
    # term2 =  (L_Vrho_0.dag()*L_Vrho_0)[0,0]
    # term3 = np.real((Vrho.dag()*L.dag()*dVrho_p)[0,0])
    # term4 = np.real((Vrho.dag()*L.dag()*dVrho_e)[0,0])
    # summation = np.abs(term1 ** 2 + term2 - 2 * np.real(term3) - 2 * np.real(term4))
    # return np.sqrt(summation),dVrho_norm
    return delta_Vrho.norm(),dVrho_norm


'''计算正确'''
def diff_eq_sim_2th_order_0(px, T, dpx, a, dA, L, x_states, Pauli_index):  # 计算方程和演化的二阶导数态的差的模
    dVrho = sim_1th_order_0(px, T, dpx, a, x_states, Pauli_index)[1]
    ccddrho = sim_2th_order_0(px, T, dpx, dA, x_states)[1]
    ddrho = L* dVrho
    return (ccddrho - ddrho).norm()

