import numpy as _np
from numba import njit
from scipy.sparse import csr_matrix
from bempp_cl.core.singular_assembler import assemble_singular_part
from bempp_cl.core.numba_kernels import (
    helmholtz_single_layer_regular,
    helmholtz_double_layer_regular,
    helmholtz_adjoint_double_layer_regular,
    modified_helmholtz_single_layer_regular,
    modified_helmholtz_double_layer_regular,
    modified_helmholtz_adjoint_double_layer_regular,
)
from MyHM.numba.BEM.kernels import (
    default_regular_kernel,
    helmholtz_hypersingular_regular_kernel,
    modified_helmholtz_hypersingular_regular_kernel,
)


@njit()
def get_arrays(indices, global2local, global2local_pos):
    count = 0
    for index in indices:
        count += global2local_pos[index + 1] - global2local_pos[index]
    elements = _np.empty(count, dtype=_np.int64)
    vertices = _np.empty(count, dtype=_np.int64)
    positions = _np.empty(count, dtype=_np.int64)

    counter = 0
    for i, index in enumerate(indices):
        for element, vertex in global2local[
            global2local_pos[index] : global2local_pos[index + 1]
        ]:
            elements[counter] = element
            vertices[counter] = vertex
            positions[counter] = i
            counter += 1
    return elements, vertices, positions


# =========================================================
# Singular Assembler:


def singular_assembler_sparse(device_interface, boundary_operator):
    # device_interface must be "numba" or "opencl"

    operator_descriptor = boundary_operator.descriptor
    domain = boundary_operator.domain
    dual_to_range = boundary_operator.dual_to_range
    parameters = boundary_operator.parameters

    grids_identical = domain.grid == dual_to_range.grid

    if grids_identical:
        trial_local2global = domain.local2global.ravel()
        test_local2global = dual_to_range.local2global.ravel()
        trial_multipliers = domain.local_multipliers.ravel()
        test_multipliers = dual_to_range.local_multipliers.ravel()

        singular_rows, singular_cols, singular_values = assemble_singular_part(
            domain.localised_space,
            dual_to_range.localised_space,
            parameters,
            operator_descriptor,
            device_interface,
        )

        singular_rows_global = test_local2global[singular_rows]
        singular_cols_global = trial_local2global[singular_cols]
        values = (
            singular_values
            * trial_multipliers[singular_cols]
            * test_multipliers[singular_rows]
        )

        nrow = dual_to_range.global_dof_count
        ncol = domain.global_dof_count
        sparse_matrix = csr_matrix(
            (values, (singular_rows_global, singular_cols_global)),
            shape=(nrow, ncol),
            dtype=values.dtype,
        )
        return sparse_matrix


# =========================================================
# Regular Assemblers: (Classic Helmholtz)


@njit()
def helmholtz_single_layer_nb(rows, cols, info, dtype=_np.complex128):
    # Get elements associated with rows and columns:
    test_elements, test_vertices, test_positions = get_arrays(
        rows, info.dual_to_range_global2local, info.dual_to_range_global2local_pos
    )
    trial_elements, trial_vertices, trial_positions = get_arrays(
        cols, info.domain_global2local, info.domain_global2local_pos
    )
    # Create result matrix:
    result = _np.zeros((len(rows), len(cols)), dtype=_np.complex128)
    # Call main kernel:
    default_regular_kernel(
        helmholtz_single_layer_regular,
        result,
        info,
        test_elements,
        test_vertices,
        test_positions,
        trial_elements,
        trial_vertices,
        trial_positions,
    )
    return result


@njit()
def helmholtz_double_layer_nb(rows, cols, info, dtype=_np.complex128):
    # Get elements associated with rows and columns:
    test_elements, test_vertices, test_positions = get_arrays(
        rows, info.dual_to_range_global2local, info.dual_to_range_global2local_pos
    )
    trial_elements, trial_vertices, trial_positions = get_arrays(
        cols, info.domain_global2local, info.domain_global2local_pos
    )
    # Create result matrix:
    result = _np.zeros((len(rows), len(cols)), dtype=_np.complex128)
    # Call main kernel:
    default_regular_kernel(
        helmholtz_double_layer_regular,
        result,
        info,
        test_elements,
        test_vertices,
        test_positions,
        trial_elements,
        trial_vertices,
        trial_positions,
    )
    return result


@njit()
def helmholtz_ad_double_layer_nb(rows, cols, info, dtype=_np.complex128):
    # Get elements associated with rows and columns:
    test_elements, test_vertices, test_positions = get_arrays(
        rows, info.dual_to_range_global2local, info.dual_to_range_global2local_pos
    )
    trial_elements, trial_vertices, trial_positions = get_arrays(
        cols, info.domain_global2local, info.domain_global2local_pos
    )
    # Create result matrix:
    result = _np.zeros((len(rows), len(cols)), dtype=_np.complex128)
    # Call main kernel:
    default_regular_kernel(
        helmholtz_adjoint_double_layer_regular,
        result,
        info,
        test_elements,
        test_vertices,
        test_positions,
        trial_elements,
        trial_vertices,
        trial_positions,
    )
    return result


@njit()
def helmholtz_hypersingular_nb(rows, cols, info, dtype=_np.complex128):
    # Get elements associated with rows and columns:
    test_elements, test_vertices, test_positions = get_arrays(
        rows, info.dual_to_range_global2local, info.dual_to_range_global2local_pos
    )
    trial_elements, trial_vertices, trial_positions = get_arrays(
        cols, info.domain_global2local, info.domain_global2local_pos
    )
    # Create result matrix:
    result = _np.zeros((len(rows), len(cols)), dtype=_np.complex128)
    # Call main kernel:
    helmholtz_hypersingular_regular_kernel(
        helmholtz_single_layer_regular,
        result,
        info,
        test_elements,
        test_vertices,
        test_positions,
        trial_elements,
        trial_vertices,
        trial_positions,
    )
    return result


# =========================================================
# Regular Assemblers: (Modified Helmholtz)


@njit()
def mod_helmholtz_single_layer_nb(rows, cols, info, dtype=_np.complex128):
    # Get elements associated with rows and columns:
    test_elements, test_vertices, test_positions = get_arrays(
        rows, info.dual_to_range_global2local, info.dual_to_range_global2local_pos
    )
    trial_elements, trial_vertices, trial_positions = get_arrays(
        cols, info.domain_global2local, info.domain_global2local_pos
    )
    # Create result matrix:
    result = _np.zeros((len(rows), len(cols)), dtype=_np.complex128)
    # Call main kernel:
    default_regular_kernel(
        modified_helmholtz_single_layer_regular,
        result,
        info,
        test_elements,
        test_vertices,
        test_positions,
        trial_elements,
        trial_vertices,
        trial_positions,
    )
    return result


@njit()
def mod_helmholtz_double_layer_nb(rows, cols, info, dtype=_np.complex128):
    # Get elements associated with rows and columns:
    test_elements, test_vertices, test_positions = get_arrays(
        rows, info.dual_to_range_global2local, info.dual_to_range_global2local_pos
    )
    trial_elements, trial_vertices, trial_positions = get_arrays(
        cols, info.domain_global2local, info.domain_global2local_pos
    )
    # Create result matrix:
    result = _np.zeros((len(rows), len(cols)), dtype=_np.complex128)
    # Call main kernel:
    default_regular_kernel(
        modified_helmholtz_double_layer_regular,
        result,
        info,
        test_elements,
        test_vertices,
        test_positions,
        trial_elements,
        trial_vertices,
        trial_positions,
    )
    return result


@njit()
def mod_helmholtz_ad_double_layer_nb(rows, cols, info, dtype=_np.complex128):
    # Get elements associated with rows and columns:
    test_elements, test_vertices, test_positions = get_arrays(
        rows, info.dual_to_range_global2local, info.dual_to_range_global2local_pos
    )
    trial_elements, trial_vertices, trial_positions = get_arrays(
        cols, info.domain_global2local, info.domain_global2local_pos
    )
    # Create result matrix:
    result = _np.zeros((len(rows), len(cols)), dtype=_np.complex128)
    # Call main kernel:
    default_regular_kernel(
        modified_helmholtz_adjoint_double_layer_regular,
        result,
        info,
        test_elements,
        test_vertices,
        test_positions,
        trial_elements,
        trial_vertices,
        trial_positions,
    )
    return result


@njit()
def mod_helmholtz_hypersingular_nb(rows, cols, info, dtype=_np.complex128):
    # Get elements associated with rows and columns:
    test_elements, test_vertices, test_positions = get_arrays(
        rows, info.dual_to_range_global2local, info.dual_to_range_global2local_pos
    )
    trial_elements, trial_vertices, trial_positions = get_arrays(
        cols, info.domain_global2local, info.domain_global2local_pos
    )
    # Create result matrix:
    result = _np.zeros((len(rows), len(cols)), dtype=_np.complex128)
    # Call main kernel:
    modified_helmholtz_hypersingular_regular_kernel(
        modified_helmholtz_single_layer_regular,
        result,
        info,
        test_elements,
        test_vertices,
        test_positions,
        trial_elements,
        trial_vertices,
        trial_positions,
    )
    return result
