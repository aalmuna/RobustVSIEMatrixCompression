import numpy as _np
from numba import njit, prange, get_thread_id, get_num_threads


@njit(parallel=True)
def numba_dot(adm_leaves, nadm_leaves, b, length, dtype):
    """Parallel implementation of the dot product between a compressed matrix in a Tree3D and a vector"""
    n_threads = get_num_threads()
    result_vector = _np.zeros((n_threads, length), dtype=dtype)
    for leaf_id in prange(-len(nadm_leaves), len(adm_leaves)):
        thread_id = get_thread_id()
        if leaf_id < 0:
            leaf = nadm_leaves[leaf_id]
        else:
            leaf = adm_leaves[leaf_id]
        if leaf.v_vectors is None:
            # Matrix_block x vector:
            # result_vector[thread_id, leaf.rows] += leaf.matrix_block @ b[leaf.cols]
            m, n = leaf.matrix_block.shape
            for i in range(m):
                for j in range(n):
                    result_vector[thread_id, leaf.rows[i]] += (
                        leaf.matrix_block[i, j] * b[leaf.cols[j]]
                    )
        else:
            # Low-rank_approximation x vector:
            # result_vector[thread_id, leaf.rows] += leaf.u_vectors.T @ (leaf.v_vectors @ b[leaf.cols])
            k, m = leaf.u_vectors.shape
            n = leaf.v_vectors.shape[1]
            for l in range(k):
                aux = 0
                for j in range(n):
                    aux += leaf.v_vectors[l, j] * b[leaf.cols[j]]
                for i in range(m):
                    result_vector[thread_id, leaf.rows[i]] += leaf.u_vectors[l, i] * aux

    # Reduce the results from all threads to a single thread:
    # return result_vector.sum(axis=0)
    for i in prange(length):
        for t in range(1, n_threads):
            result_vector[0, i] += result_vector[t, i]
    return result_vector[0]

    # =============================================================================================================


@njit(parallel=True)
def full_numba_dot(A, b):
    """
    Parallel implementation of the dot product between a full matrix and a vector.
    Is equivalent to A @ b, but uses numba to accelerate the process.
    In general, it is faster than numpy for large matrices and arrays.
    """
    n_threads = get_num_threads()
    m, n = A.shape
    result_vector = _np.zeros((n_threads, m), dtype=A.dtype)
    for i in prange(m):
        thread_id = get_thread_id()
        for j in range(n):
            result_vector[thread_id, i] += A[i, j] * b[j]

    # Reduce the results from all threads to a single thread:
    for i in prange(m):
        for t in range(1, n_threads):
            result_vector[0, i] += result_vector[t, i]
    return result_vector[0]


# Some NumPy replacement functions:


@njit()
def dot(vector1, vector2):
    aux = 0
    for i in range(len(vector1)):
        aux += vector1[i] * vector2[i]
    return aux


@njit()
def vdot(vector1, vector2):
    aux = 0
    for i in range(len(vector1)):
        aux += _np.conj(vector1[i]) * vector2[i]
    return aux


@njit()
def norm2(vector):
    # aux = 0
    # for i in range(len(vector)):
    #     aux += vector[i] * vector[i]
    # return aux**0.5
    return dot(vector, vector) ** 0.5


@njit()
def vnorm2(vector):
    # aux = 0
    # for i in range(len(vector)):
    #     aux += _np.conj(vector[i]) * vector[i]
    # return aux**0.5
    return _np.real(vdot(vector, vector) ** 0.5)


@njit()
def mean_square(vector):
    aux = 0
    for i in range(len(vector)):
        aux += _np.abs(vector[i] ** 2)
    return aux / len(vector)


@njit()
def argamax(vector):
    valmax = -1
    argmax = 0
    for i in range(len(vector)):
        aux = _np.abs(vector[i])
        if aux > valmax:
            valmax = aux
            argmax = i
    return argmax


@njit()
def argamin(vector):
    valmin = 0
    argmin = -1
    for i in range(len(vector)):
        aux = _np.abs(vector[i])
        if argmin == -1:
            valmin = aux
            argmin = i
        else:
            if aux < valmin:
                valmin = aux
                argmin = i
    return argmin


@njit()
def max_pivot(vector, mask):
    valmax = -1
    argmax = 0
    for i in range(len(vector)):
        if mask[i] != True:
            aux = _np.abs(vector[i])
            if aux > valmax:
                valmax = aux
                argmax = i
    assert valmax != -1, "-1 found in pivot search"
    return argmax, vector[argmax]


@njit()
def max_pivot_e(vector, indices, mask):
    valmax = -1
    argmax = 0
    for i in range(len(vector)):
        if mask[indices[i]] != True:
            aux = _np.abs(vector[i])
            if aux > valmax:
                valmax = aux
                argmax = indices[i]
    assert valmax != -1, "-1 found in pivot search"
    return argmax


@njit
def min_pivot(vector, mask):
    valmin = 0
    argmin = -1
    for i in range(len(vector)):
        if mask[i] != True:
            aux = _np.abs(vector[i])
            if argmin == -1:
                valmin = aux
                argmin = i
            else:
                if aux < valmin:
                    valmin = aux
                    argmin = i
    assert argmin != -1, "-1 found in pivot search"
    return argmin, vector[argmin]
