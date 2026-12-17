import qutip as qt

import MT_QI_Basic.MT_Qubits as MTQ

def L_to_Pauli(n, Xs, Ys, cut_off = 10**(-10)):
    Lks = [qt.tensor(Y.trans(), X) + qt.tensor(X.conj(), Y.dag())\
           for X, Y in zip(Xs, Ys)]
    L = sum(Lks)
    Pauli_indices = MTQ.matrix_Pauli_coefficient(L, 2*n, cut_off)  # cutoff 阈值
    Pauli_indices = sorted(Pauli_indices, key=lambda x: abs(x[0]), reverse=True)
    IL = [I[1] for I in Pauli_indices]
    ILL = [I[:n] for I in IL]
    ILR = [I[n:] for I in IL]
    ILLRsum = ILL + ILR
    ILLRs = []  ###### 去掉重复 index
    for i in ILLRsum:
        if i not in ILLRs and i != [0] * n:
            ILLRs.append(i)
    return(Pauli_indices, ILLRs,L)

####  n 量子比特数; 增加的Domain在 Dmin-Dmax -body 相互作用 ;
####  增加的Pauli种类; init_index 输入 Pauli index (non-classified), 从 Dmin 体相互作用起
def config_Pauli_tobeadded(n, Dmin, Dmax, add_index, init_index):
    domain_index_comp = []
    classified_init_index = MTQ.classify_Pauli(init_index)
    for D in range(Dmin, Dmax + 1):
        D_domain_index_comp = []
        D_domain_index = MTQ.Pauli_index_D(n, D, add_index)
        for i in D_domain_index:
            if i not in classified_init_index[D]:
                D_domain_index_comp.append(i)
        domain_index_comp.append(D_domain_index_comp)
    return domain_index_comp
