import numpy as np
import qutip as qt
import itertools

# 泡利完备基
qubit_basis = [qt.qeye(2), qt.sigmax(), qt.sigmay(), qt.sigmaz()]

'''产生 bit string'''
def bitstrings(n):
    return [bin(i)[2:].zfill(n) for i in range(2 ** n)]

'''bit strings to states'''
def string_states(n):
    strings = bitstrings(n)
    states = []
    for string in strings:
        states.append(qt.tensor([qt.basis(2, int(string[i])) for i in range(n)]))
    return (states)

# pauli矩阵生成张量
def Pauli_strings(n):
    return [qt.tensor(*ops) for ops in itertools.product(qubit_basis, repeat=n)]

#生成一串长度为 D 的index， 以 Dindex 中的数排列。
def Pauli_index(D, Dindex):
    return [s for s in itertools.product(Dindex, repeat=D)]
#Pauli_index(2,[0,1,2,3])

#生成一串长度为 n 的index， 其中在 Dlist 中的位上面以 Dindex 中的数排列,其余位为0。
def Pauli_index_Dlist(n, Dlist, Dindex):
    P_index = []
    for pi in Pauli_index(len(Dlist), Dindex):
        a = [0] * n
        for i in range(len(Dlist)):
            a[Dlist[i]] = pi[i]
        P_index.append(a)
    return (P_index)

# 生成一串长度为 n 的index, 其中所有的长度为 D 的位上面以 Dindex 中的数排列，其余位为0。
def Pauli_index_D(n, D, Dindex):
    position = list(itertools.combinations(range(n), D))
    P_index = []
    for p in position:
        P_index = P_index + Pauli_index_Dlist(n, p, Dindex)
    return (P_index)

#生成一串长度为 n 的index, 其中所有的长度在 D 以内的位上面以 Dindex 中的数排列，其余位为0。
def Pauli_index_inD(n, D, Dindex):
    P_index = []
    for d in range(D + 1):
        P_index = P_index + Pauli_index_D(n, d, Dindex)
    return (P_index)

'''from a Pauli_index to a Pauli tensor'''
def Pauli_id_to_tensor(Pauli_id):
    return qt.tensor([qubit_basis[i] for i in Pauli_id])

''' from Pauli indexs list to Pauli tensors list '''
def Pauli_indexs_to_tensors(Pauli_index):
    return( [Pauli_id_to_tensor(Pauli_id) for Pauli_id in Pauli_index] )


# 生成一串长度为 n 的 Pauli tensor, 其中的 D 位上 以 Dindex 中 label 的 Pauli 矩阵排列，其余位为单位矩阵。
def Pauli_tensors_D(n, D, Dindex):
    return( Pauli_indexs_to_tensors(Pauli_index_D(n, D, Dindex)) )


# 生成一串长度为 n 的 Pauli tensor, 其中所有 小于 D 位上 以 Dindex 中 label 的 Pauli 矩阵排列，其余位为单位矩阵。
def Pauli_tensors_inD(n, D, Dindex):
    return( Pauli_indexs_to_tensors(Pauli_index_inD(n, D, Dindex)) )


'''计算 n-qubit 矩阵的 泡利展开系数'''
def matrix_Pauli_coefficient(M, n, cutoff):   #返回大于cutoff的系数
    Dims = [[2] * n, [2] * n]
    Mq = qt.Qobj(M, dims=Dims)
    M_basis = Pauli_tensors_inD(n, n, [1, 2, 3])
    P_index = Pauli_index_inD(n, n, [1, 2, 3])
    P_coeff = [1 / 2 ** n * (b * Mq).tr() for b in M_basis]
    return [[coeff, index] for coeff, index in zip(P_coeff, P_index) if np.abs(coeff) > cutoff]

'''返回小于cutoff的 Pauli index'''
def matrix_Pauli_coefficient_0(M, n, cutoff):
    Dims = [[2] * n, [2] * n]
    Mq = qt.Qobj(M, dims=Dims)
    M_basis = Pauli_tensors_inD(n, n, [1, 2, 3])
    P_index = Pauli_index_inD(n, n, [1, 2, 3])
    P_coeff = [1 / 2 ** n * (b * Mq).tr() for b in M_basis]
    return [index for coeff, index in zip(P_coeff, P_index) if np.abs(coeff) < cutoff]

#将 M 矩阵 嵌入到位置 posiiton 补零扩大维度到 out_shape
def matrix_expand(M, position, out_shape):
    M = np.array(M)
    Mp = np.zeros((out_shape[0], out_shape[1]))
    Mp[position[0]:position[0] + M.shape[0], position[1]:position[1] + M.shape[1]] = M
    return Mp

'''给出两个 Pauli 矩阵（包括单位矩阵，a,b \in [0,1,2,3]） 相乘的 index 规律'''
def Pauli_multiply_index(a, b):
    list0 = [1, 2, 3]
    listz = [[1, 2, 3], [2, 3, 1], [3, 1, 2]]
    listx = [a, b]
    if a == 0:
        return [1, b]
    elif b == 0:
        return [1, a]
    elif a == b:
        return [1, 0]
    else:
        listx = listx + list(set(list0) - set(listx))
        if listx in listz:
            return [1j, listx[2]]
        else:
            return [-1j, listx[2]]

'''remove classification of the Pauli words'''
def remove_classify(list):
    return [item for sublist in list for item in sublist]

''' classify Pauli words by n-body (n=0,1,2,...) interaction'''
def classify_Pauli(llist):
    n = len(llist[0])
    classed = [[] for i in range(n+1)]
    for list in llist:
        count = list.count(0)
        classed[n-count].append(list)
    return(classed)
