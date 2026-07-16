import numpy as np
from numba import njit, int64, float64, prange, typeof

from collections import OrderedDict
from numba.experimental import jitclass
from numba import optional, from_dtype


def wrapper_numba_node3d(np_int_rows_dtype, np_int_cols_dtype, np_values_dtype):
    spec = OrderedDict()
    spec["rows"] = from_dtype(np_int_rows_dtype)[:]
    spec["cols"] = from_dtype(np_int_cols_dtype)[:]
    spec["matrix_block"] = optional(from_dtype(np_values_dtype)[:, ::1])
    spec["u_vectors"] = optional(from_dtype(np_values_dtype)[:, ::1])
    spec["v_vectors"] = optional(from_dtype(np_values_dtype)[:, ::1])

    @jitclass(spec)
    class NumbaNode3D:
        def __init__(self, rows, cols):
            self.rows = rows
            self.cols = cols
            self.matrix_block = None
            self.u_vectors = None
            self.v_vectors = None

    return NumbaNode3D


@njit(parallel=True, error_model="numpy", fastmath=True, boundscheck=False, nogil=True)
def parallel_compression_numba(
    adm_leaves,
    nadm_leaves,
    info,
    numba_assembler,
    numba_compressor,
    epsilon,
    dtype,
    pbar=None,
):
    n_adm, n_nadm = len(adm_leaves), len(nadm_leaves)

    for index in prange(-n_nadm, n_adm):  # Negative range to avoid a Numba warning.
        if index < 0:
            nadm_leaves[index].matrix_block = numba_assembler(
                nadm_leaves[index].rows, nadm_leaves[index].cols, info, dtype
            )
        else:
            adm_leaves[index].u_vectors, adm_leaves[index].v_vectors = numba_compressor(
                adm_leaves[index].rows,
                adm_leaves[index].cols,
                info,
                numba_assembler,
                epsilon,
                dtype,
            )
            if adm_leaves[index].v_vectors.shape[1] == 0:
                adm_leaves[index].matrix_block = adm_leaves[index].u_vectors
                adm_leaves[index].u_vectors = None
                adm_leaves[index].v_vectors = None

        # Progress bar:
        if pbar != None:
            pbar.update(1)


@njit(parallel=True, error_model="numpy", fastmath=True, boundscheck=False, nogil=True)
def parallel_compression_numba_debug(
    nodes_rows,
    nodes_cols,
    info,
    numba_assembler,
    numba_compressor,
    epsilon,
    dtype,
    pbar=None,
):
    """
    DEBUG VERSION: Calculates the compression and then forgets it, it only saves the space used by the admissible leaves.
    """
    n_adm = len(nodes_rows)
    results_nadm = np.zeros(1, dtype=np.int64)
    results_adm = np.zeros(n_adm, dtype=np.int64)

    for index in prange(-n_adm, 0):  # Negative range to avoid a Numba warning.
        rows = nodes_rows[index]
        cols = nodes_cols[index]

        # Only admissible leaves:
        u, v = numba_compressor(rows, cols, info, numba_assembler, epsilon, dtype)
        if v.shape[1] == 0:
            results_adm[index] = u.shape[0] * u.shape[1]
        else:
            results_adm[index] = (u.shape[0] * u.shape[1]) + (v.shape[0] * v.shape[1])

        # Progress bar:
        if pbar != None:
            pbar.update(1)
    return results_nadm, results_adm
