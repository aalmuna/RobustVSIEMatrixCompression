"""
Module has the function to calculate the VSIE operators for self interactions.
"""

import numpy as _np
from scipy import spatial
from numba import jit, prange

_np.seterr(all="ignore")


@jit(nopython=True, parallel=True)
def single_layer(wavenumber, dom, alpha, beta, weights):
    """
    Calculates Single Layer Volume Integral Operator for the same domain.
    Accelerated with Numba.

    Parameters
    -----------
    wavenumber: float, complex
        Exterior wave number.
    dom: np.ndarray
        Centers of the voxels of the space in order.
        The shape is N x 3, with N the number of voxels.
    vox_size: float
        The size of the length of a voxel.
    alpha: np.ndarray
        Values of alpha in the voxels.
    beta: np.ndarray
        Values of beta in the voxels.
    weights: np.ndarray
        Volume of each voxel.

    Returns
    --------
    b_matrix: np.ndarray
        Values of the operator B in each voxel.
        The shape is N x N.
    """
    n_vox = dom.shape[0]
    b_matrix = _np.zeros((n_vox, n_vox), dtype=_np.complex128)
    for i in prange(n_vox):
        for j in range(n_vox):
            if i == j:
                r_self = (3 / (4 * _np.pi) * weights[j]) ** (1 / 3)
                self = (1 / wavenumber**2 - 1j * r_self / wavenumber) * _np.exp(
                    1j * wavenumber * r_self
                ) - 1 / wavenumber**2
                b_matrix[i, j] = (beta[j] - wavenumber**2 * alpha[j]) * self
            else:
                ri_a_rj = dom[i] - dom[j]
                norm = _np.linalg.norm(ri_a_rj)
                b_matrix[i, j] = (
                    weights[j] * _np.exp(1j * wavenumber * norm) / (4 * _np.pi * norm)
                )
                b_matrix[i, j] = (beta[j] - wavenumber**2 * alpha[j]) * b_matrix[i, j]
    return b_matrix


@jit(nopython=True, parallel=True, cache=True)
def single_layer_partial(
    wavenumber, dom, alpha, beta, weights, rows, cols, dtype=_np.complex128
):
    """
    Partial Single Layer Volume Integral Operator for the same domain.
    Partial version of the single_layer function. Calculates the [rows x cols] submatrix.
    Accelerated with Numba.

    Parameters
    -----------
    wavenumber: float, complex
        Exterior wave number.
    dom: np.ndarray
        Centers of the voxels of the space in order.
        The shape is N x 3, with N the number of voxels.
    vox_size: float
        The size of the length of a voxel.
    alpha: np.ndarray
        Values of alpha in the voxels.
    beta: np.ndarray
        Values of beta in the voxels.
    weights: np.ndarray
        Volume of each voxel.
    rows: list, np.ndarray
        Rows to calculate.
    cols: list, np.ndarray
        Cols to calculate.
    dtype: np.dtype
        Data type of the results matrix.

    Returns
    --------
    b_matrix: np.ndarray
        Values of the operator B in each voxel.
        The shape is N x N.
    """
    n_vox_dom = len(rows)
    n_vox_codom = len(cols)
    b_matrix = _np.zeros((n_vox_dom, n_vox_codom), dtype=dtype)
    for row_index in prange(n_vox_dom):
        for col_index in range(n_vox_codom):
            i, j = rows[row_index], cols[col_index]
            if i == j:
                r_self = (3 / (4 * _np.pi) * weights[j]) ** (1 / 3)
                self = (1 / wavenumber**2 - 1j * r_self / wavenumber) * _np.exp(
                    1j * wavenumber * r_self
                ) - 1 / wavenumber**2
                b_matrix[row_index, col_index] = (
                    beta[j] - wavenumber**2 * alpha[j]
                ) * self
            else:
                ri_a_rj = dom[i] - dom[j]
                norm = _np.linalg.norm(ri_a_rj)
                b_matrix[row_index, col_index] = (
                    weights[j] * _np.exp(1j * wavenumber * norm) / (4 * _np.pi * norm)
                )
                b_matrix[row_index, col_index] = (
                    beta[j] - wavenumber**2 * alpha[j]
                ) * b_matrix[row_index, col_index]
    return b_matrix


@jit(nopython=True, parallel=True)
def double_layer(wavenumber, dom, normals, diff_alpha, weights):
    """
    Double Layer Volume Integral Operator for self interactions.
    Accelerated with numba.

    Parameters
    -----------
    wavenumber: float, complex
        Exterior wave number.
    dom: np.ndarray
        Centers of the voxels of the domain in order.
        The shape is N x 3, with N the number of voxels.
    normals: np.ndarray
        Directions of the normal vectors in each cell of the surface.
    vox_size: float
        The size of the length of a voxel.
    alpha_ext: np.ndarray
        Values of alpha in the voxels of exterior space.
    alpha_int: np.ndarray
        Values of alpha in the voxels of interior space.
    weights: np.ndarray
        Volume of each voxel.

    Returns
    --------
    d_matrix: np.ndarray
        Values of the operator D in each voxel.
        The shape is N x N.
    """
    n_vox = len(dom)
    d_matrix = _np.zeros((n_vox, n_vox), dtype=_np.complex128)

    for i in prange(n_vox):
        for j in range(n_vox):
            if i == j:
                d_matrix[i, j] = 0
            else:
                ri_a_rj = dom[i] - dom[j]
                norm = _np.linalg.norm(ri_a_rj)
                if norm == 0:
                    print(dom[i], dom[j], i, j)
                normal_dot = _np.dot(ri_a_rj, normals[j])
                d_matrix[i, j] = (
                    weights[j]
                    * _np.exp(1j * wavenumber * norm)
                    / (4 * _np.pi * (norm**2))
                    * (1 / norm - 1j * wavenumber)
                    * normal_dot
                )
                d_matrix[i, j] = diff_alpha[j] * d_matrix[i, j]

    return d_matrix


@jit(nopython=True, parallel=True, cache=True)
def double_layer_partial(
    wavenumber, dom, normals, diff_alpha, weights, rows, cols, dtype=_np.complex128
):
    """
    Partial Double Layer Volume Integral Operator for self interactions.
    Partial version of the double_layer function. Calculates the [rows x cols] submatrix.
    Accelerated with numba.

    Parameters
    -----------
    wavenumber: float, complex
        Exterior wave number.
    dom: np.ndarray
        Centers of the voxels of the domain in order.
        The shape is N x 3, with N the number of voxels.
    normals: np.ndarray
        Directions of the normal vectors in each cell of the surface.
    vox_size: float
        The size of the length of a voxel.
    alpha_ext: np.ndarray
        Values of alpha in the voxels of exterior space.
    alpha_int: np.ndarray
        Values of alpha in the voxels of interior space.
    weights: np.ndarray
        Volume of each voxel.
    rows: list, np.ndarray
        Rows to calculate.
    cols: list, np.ndarray
        Cols to calculate.
    dtype: np.dtype
        Data type of the results matrix.

    Returns
    --------
    d_matrix: np.ndarray
        Values of the operator D in each voxel.
        The shape is N x N.
    """
    n_vox_dom = len(rows)
    n_vox_codom = len(cols)
    d_matrix = _np.zeros((n_vox_dom, n_vox_codom), dtype=dtype)
    for row_index in prange(n_vox_dom):
        for col_index in range(n_vox_codom):
            i, j = rows[row_index], cols[col_index]
            if i == j:
                d_matrix[row_index, col_index] = 0
            else:
                ri_a_rj = dom[i] - dom[j]
                norm = _np.linalg.norm(ri_a_rj)
                if norm == 0:
                    print(dom[i], dom[j], i, j)
                normal_dot = _np.dot(ri_a_rj, normals[j])
                d_matrix[row_index, col_index] = (
                    weights[j]
                    * _np.exp(1j * wavenumber * norm)
                    / (4 * _np.pi * (norm**2))
                    * (1 / norm - 1j * wavenumber)
                    * normal_dot
                )
                d_matrix[row_index, col_index] = (
                    diff_alpha[j] * d_matrix[row_index, col_index]
                )

    return d_matrix


@jit(nopython=True, parallel=True)
def ad_double_layer(wavenumber, dom, grad_alpha, weights):
    """
    Adjoint Double Layer Volume Integral Operator for self interaction.
    Accelerated with numba.

    Parameters
    -----------
    wavenumber: float, complex
        Exterior wave number.
    dom: np.ndarray
        Centers of the voxels of the space in order.
        The shape is N1 x 3, with N1 the number of voxels.
    codom: np.ndarray
        Centers of the voxels of the range in order.
        The shape is N2 x 3, with N2 the number of voxels.
    vox_size: float
        The size of the length of a voxel.
    grad_alpha: np.ndarray
        Values of the gradient of alpha in the voxels.
    weights: np.ndarray
        Volume of each voxel.

    Returns
    --------
    c_matrix: np.ndarray
        Values of the operator C in each voxel.
        The shape is N1 x N2.
    """
    n_vox = dom.shape[0]
    c_matrix = _np.zeros((n_vox, n_vox), dtype=_np.complex128)

    for i in prange(n_vox):
        for j in range(n_vox):
            if i == j:
                c_matrix[i, j] = 0
            else:
                ri_a_rj = dom[i] - dom[j]
                norm = _np.linalg.norm(ri_a_rj)
                aux = (
                    weights[j]
                    * (_np.exp(1j * wavenumber * norm) / (4 * _np.pi * norm**2))
                    * (1j * wavenumber - 1 / norm)
                )
                c_matrix[i, j] = aux * (
                    ri_a_rj[0] * grad_alpha[j][0]
                    + ri_a_rj[1] * grad_alpha[j][1]
                    + ri_a_rj[2] * grad_alpha[j][2]
                )

    return c_matrix


@jit(nopython=True, parallel=True, cache=True)
def ad_double_layer_partial(
    wavenumber, dom, grad_alpha, weights, rows, cols, dtype=_np.complex128
):
    """
    Partial Adjoint Double Layer Volume Integral Operator for self interaction.
    Partial version of the ad_double_layer function. Calculates the [rows x cols] submatrix.
    Accelerated with numba.

    Parameters
    -----------
    wavenumber: float, complex
        Exterior wave number.
    dom: np.ndarray
        Centers of the voxels of the space in order.
        The shape is N1 x 3, with N1 the number of voxels.
    codom: np.ndarray
        Centers of the voxels of the range in order.
        The shape is N2 x 3, with N2 the number of voxels.
    vox_size: float
        The size of the length of a voxel.
    grad_alpha: np.ndarray
        Values of the gradient of alpha in the voxels.
    weights: np.ndarray
        Volume of each voxel.
    rows: list, np.ndarray
        Rows to calculate.
    cols: list, np.ndarray
        Cols to calculate.
    dtype: np.dtype
        Data type of the results matrix.

    Returns
    --------
    c_matrix: np.ndarray
        Values of the operator C in each voxel.
        The shape is N1 x N2.
    """
    n_vox_dom = len(rows)
    n_vox_codom = len(cols)
    c_matrix = _np.zeros((n_vox_dom, n_vox_codom), dtype=dtype)
    for row_index in prange(n_vox_dom):
        for col_index in range(n_vox_codom):
            i, j = rows[row_index], cols[col_index]
            if i == j:
                c_matrix[row_index, col_index] = 0
            else:
                ri_a_rj = dom[i] - dom[j]
                norm = _np.linalg.norm(ri_a_rj)
                aux = (
                    weights[j]
                    * (_np.exp(1j * wavenumber * norm) / (4 * _np.pi * norm**2))
                    * (1j * wavenumber - 1 / norm)
                )
                c_matrix[row_index, col_index] = aux * (
                    ri_a_rj[0] * grad_alpha[j][0]
                    + ri_a_rj[1] * grad_alpha[j][1]
                    + ri_a_rj[2] * grad_alpha[j][2]
                )

    return c_matrix


def mass_matrix(dom, alpha):
    """
    Mass Matrix in the volume integral formulation.
    Accelerated with numba.

    Parameters
    -----------
    dom: np.ndarray
        Centers of the voxels of the space in order.
        The shape is N x 3, with N the number of voxels.
    alpha: np.ndarray
        Values of alpha in the voxels.
    rho: float
        Value of the exterior density.

    Returns
    --------
    a_matrix: np.ndarray
        Values of the mass matrix in each voxel.
        The shape is N x N.
    """
    n_vox = dom.shape[0]
    a_matrix = _np.zeros((n_vox, n_vox), dtype=_np.complex128)
    _np.fill_diagonal(a_matrix, alpha + 1)

    return a_matrix
