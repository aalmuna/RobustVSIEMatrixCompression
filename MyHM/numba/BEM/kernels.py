import numpy as _np
from numba import njit
from bempp_cl.core.numba_kernels import (
    get_normals,
    get_global_points,
    elements_adjacent,
)


@njit()
def default_regular_kernel(
    kernel_evaluator,
    result,
    info,
    test_elements,
    test_vertices,
    test_positions,
    trial_elements,
    trial_vertices,
    trial_positions,
):
    # Gather information:
    test_grid_data = info.dual_to_range_grid_data
    trial_grid_data = info.domain_grid_data
    test_multipliers = info.dual_to_range_local_multipliers
    trial_multipliers = info.domain_local_multipliers
    test_normal_multipliers = info.dual_to_range_normal_multipliers
    trial_normal_multipliers = info.domain_normal_multipliers
    quad_points = info.quad_points
    quad_weights = info.quad_weights
    kernel_parameters = info.kernel_parameters
    grids_identical = info.grids_identical

    # Evaluate default scalar kernel:
    result_type = result.dtype
    n_quad_points = len(quad_weights)
    n_test_elements = len(test_elements)
    n_trial_elements = len(trial_elements)

    local_test_fun_values = info.local_test_fun_values
    local_trial_fun_values = info.local_trial_fun_values
    trial_normals = get_normals(
        trial_grid_data, n_quad_points, trial_elements, trial_normal_multipliers
    )
    trial_global_points = get_global_points(
        trial_grid_data, trial_elements, quad_points
    )

    factors = _np.empty(
        n_quad_points * n_trial_elements, dtype=trial_global_points.dtype
    )
    for trial_element_index in range(n_trial_elements):
        for trial_point_index in range(n_quad_points):
            factors[n_quad_points * trial_element_index + trial_point_index] = (
                quad_weights[trial_point_index]
                * trial_grid_data.integration_elements[
                    trial_elements[trial_element_index]
                ]
            )

    for test_element_index in range(n_test_elements):
        test_element = test_elements[test_element_index]
        test_fun_index = test_vertices[test_element_index]
        test_partial_position = test_positions[test_element_index]

        local_result = _np.zeros((n_trial_elements), dtype=result_type)
        test_global_points = test_grid_data.local2global(test_element, quad_points)
        test_normal = (
            test_grid_data.normals[test_element] * test_normal_multipliers[test_element]
        )
        local_factors = _np.empty(
            n_trial_elements * n_quad_points, dtype=test_global_points.dtype
        )
        tmp = _np.empty(n_trial_elements * n_quad_points, dtype=result_type)
        is_adjacent = _np.zeros(n_trial_elements, dtype=_np.bool_)

        for trial_element_index in range(n_trial_elements):
            trial_element = trial_elements[trial_element_index]
            if grids_identical and elements_adjacent(
                test_grid_data.elements, test_element, trial_element
            ):
                is_adjacent[trial_element_index] = True

        for index in range(n_trial_elements * n_quad_points):
            local_factors[index] = (
                factors[index] * test_grid_data.integration_elements[test_element]
            )
        for test_point_index in range(n_quad_points):
            test_global_point = test_global_points[:, test_point_index]
            kernel_values = kernel_evaluator(
                test_global_point,
                trial_global_points,
                test_normal,
                trial_normals,
                kernel_parameters,
            )
            for index in range(n_trial_elements * n_quad_points):
                tmp[index] = kernel_values[index] * (
                    local_factors[index] * quad_weights[test_point_index]
                )

            for trial_element_index in range(n_trial_elements):
                if is_adjacent[trial_element_index]:
                    continue
                trial_element = trial_elements[trial_element_index]
                trial_fun_index = trial_vertices[trial_element_index]

                for quad_point_index in range(n_quad_points):
                    local_result[trial_element_index] += (
                        tmp[trial_element_index * n_quad_points + quad_point_index]
                        * local_trial_fun_values[0, trial_fun_index, quad_point_index]
                        * local_test_fun_values[0, test_fun_index, test_point_index]
                    )

        for trial_element_index in range(n_trial_elements):
            trial_element = trial_elements[trial_element_index]
            trial_fun_index = trial_vertices[trial_element_index]
            trial_partial_position = trial_positions[trial_element_index]

            result[
                test_partial_position,
                trial_partial_position,
            ] += (
                local_result[trial_element_index]
                * test_multipliers[test_element, test_fun_index]
                * trial_multipliers[trial_element, trial_fun_index]
            )


@njit()
def helmholtz_hypersingular_regular_kernel(
    kernel_evaluator,
    result,
    info,
    test_elements,
    test_vertices,
    test_positions,
    trial_elements,
    trial_vertices,
    trial_positions,
):
    # Gather information:
    test_grid_data = info.dual_to_range_grid_data
    trial_grid_data = info.domain_grid_data
    test_multipliers = info.dual_to_range_local_multipliers
    trial_multipliers = info.domain_local_multipliers
    test_normal_multipliers = info.dual_to_range_normal_multipliers
    trial_normal_multipliers = info.domain_normal_multipliers
    quad_points = info.quad_points
    quad_weights = info.quad_weights
    kernel_parameters = info.kernel_parameters
    grids_identical = info.grids_identical

    # Evaluate Helmholtz hypersingular kernel:
    wavenumber = kernel_parameters[0] + 1j * kernel_parameters[1]
    dtype = test_grid_data.vertices.dtype
    result_type = result.dtype
    n_quad_points = len(quad_weights)
    n_test_elements = len(test_elements)
    n_trial_elements = len(trial_elements)

    local_test_fun_values = info.local_test_fun_values
    local_trial_fun_values = info.local_trial_fun_values
    trial_normals = get_normals(
        trial_grid_data, n_quad_points, trial_elements, trial_normal_multipliers
    )
    trial_global_points = get_global_points(
        trial_grid_data, trial_elements, quad_points
    )

    factors = _np.empty(
        n_quad_points * n_trial_elements, dtype=trial_global_points.dtype
    )
    for trial_element_index in range(n_trial_elements):
        for trial_point_index in range(n_quad_points):
            factors[n_quad_points * trial_element_index + trial_point_index] = (
                quad_weights[trial_point_index]
                * trial_grid_data.integration_elements[
                    trial_elements[trial_element_index]
                ]
            )

    reference_gradient = _np.array([[-1, 1, 0], [-1, 0, 1]], dtype=dtype)
    test_surface_curls_trans = _np.empty((n_test_elements, 3), dtype=dtype)
    trial_surface_curls = _np.empty((n_trial_elements, 3), dtype=dtype)

    for test_index in range(n_test_elements):
        test_element = test_elements[test_index]
        i = test_vertices[test_index]

        test_surface_gradients = (
            test_grid_data.jac_inv_trans[test_element] @ reference_gradient
        )
        test_surface_curls_trans[test_index, :] = (
            _np.cross(
                test_grid_data.normals[test_element], test_surface_gradients[:, i]
            )
            * test_normal_multipliers[test_element]
        )

    for trial_index in range(n_trial_elements):
        trial_element = trial_elements[trial_index]
        i = trial_vertices[trial_index]

        trial_surface_gradients = (
            trial_grid_data.jac_inv_trans[trial_element] @ reference_gradient
        )
        trial_surface_curls[trial_index, :] = (
            _np.cross(
                trial_grid_data.normals[trial_element],
                trial_surface_gradients[:, i],
            )
            * trial_normal_multipliers[trial_element]
        )

    for test_element_index in range(n_test_elements):
        test_element = test_elements[test_element_index]
        test_fun_index = test_vertices[test_element_index]
        test_partial_position = test_positions[test_element_index]

        local_result = _np.zeros((n_trial_elements), dtype=result_type)
        test_global_points = test_grid_data.local2global(test_element, quad_points)
        test_normal = (
            test_grid_data.normals[test_element] * test_normal_multipliers[test_element]
        )
        local_factors = _np.empty(
            n_trial_elements * n_quad_points, dtype=test_global_points.dtype
        )
        tmp = _np.empty(n_trial_elements * n_quad_points, dtype=result_type)
        is_adjacent = _np.zeros(n_trial_elements, dtype=_np.bool_)

        for trial_element_index in range(n_trial_elements):
            trial_element = trial_elements[trial_element_index]
            if grids_identical and elements_adjacent(
                test_grid_data.elements, test_element, trial_element
            ):
                is_adjacent[trial_element_index] = True

        for index in range(n_trial_elements * n_quad_points):
            local_factors[index] = (
                factors[index] * test_grid_data.integration_elements[test_element]
            )
        for test_point_index in range(n_quad_points):
            test_global_point = test_global_points[:, test_point_index]
            kernel_values = kernel_evaluator(
                test_global_point,
                trial_global_points,
                test_normal,
                trial_normals,
                kernel_parameters,
            )
            for index in range(n_trial_elements * n_quad_points):
                tmp[index] = kernel_values[index] * (
                    local_factors[index] * quad_weights[test_point_index]
                )

            for trial_element_index in range(n_trial_elements):
                if is_adjacent[trial_element_index]:
                    continue
                trial_element = trial_elements[trial_element_index]
                trial_fun_index = trial_vertices[trial_element_index]

                trial_normal = (
                    trial_grid_data.normals[trial_element]
                    * trial_normal_multipliers[trial_element]
                )
                normal_prod = _np.dot(test_normal, trial_normal)
                curl_product = (
                    test_surface_curls_trans[test_element_index]
                    @ trial_surface_curls[trial_element_index]
                )

                for quad_point_index in range(n_quad_points):
                    local_result[trial_element_index] += tmp[
                        trial_element_index * n_quad_points + quad_point_index
                    ] * (
                        curl_product
                        - wavenumber
                        * wavenumber
                        * local_test_fun_values[0, test_fun_index, test_point_index]
                        * local_trial_fun_values[0, trial_fun_index, quad_point_index]
                        * normal_prod
                    )

        for trial_element_index in range(n_trial_elements):
            trial_element = trial_elements[trial_element_index]
            trial_fun_index = trial_vertices[trial_element_index]
            trial_partial_position = trial_positions[trial_element_index]

            result[
                test_partial_position,
                trial_partial_position,
            ] += (
                local_result[trial_element_index]
                * test_multipliers[test_element, test_fun_index]
                * trial_multipliers[trial_element, trial_fun_index]
            )


@njit()
def modified_helmholtz_hypersingular_regular_kernel(
    kernel_evaluator,
    result,
    info,
    test_elements,
    test_vertices,
    test_positions,
    trial_elements,
    trial_vertices,
    trial_positions,
):
    # Gather information:
    test_grid_data = info.dual_to_range_grid_data
    trial_grid_data = info.domain_grid_data
    test_multipliers = info.dual_to_range_local_multipliers
    trial_multipliers = info.domain_local_multipliers
    test_normal_multipliers = info.dual_to_range_normal_multipliers
    trial_normal_multipliers = info.domain_normal_multipliers
    quad_points = info.quad_points
    quad_weights = info.quad_weights
    kernel_parameters = info.kernel_parameters
    grids_identical = info.grids_identical

    # Evaluate Modified Helmholtz hypersingular kernel:
    wavenumber = kernel_parameters[0]
    dtype = test_grid_data.vertices.dtype
    result_type = result.dtype
    n_quad_points = len(quad_weights)
    n_test_elements = len(test_elements)
    n_trial_elements = len(trial_elements)

    local_test_fun_values = info.local_test_fun_values
    local_trial_fun_values = info.local_trial_fun_values
    trial_normals = get_normals(
        trial_grid_data, n_quad_points, trial_elements, trial_normal_multipliers
    )
    trial_global_points = get_global_points(
        trial_grid_data, trial_elements, quad_points
    )

    factors = _np.empty(
        n_quad_points * n_trial_elements, dtype=trial_global_points.dtype
    )
    for trial_element_index in range(n_trial_elements):
        for trial_point_index in range(n_quad_points):
            factors[n_quad_points * trial_element_index + trial_point_index] = (
                quad_weights[trial_point_index]
                * trial_grid_data.integration_elements[
                    trial_elements[trial_element_index]
                ]
            )

    reference_gradient = _np.array([[-1, 1, 0], [-1, 0, 1]], dtype=dtype)
    test_surface_curls_trans = _np.empty((n_test_elements, 3), dtype=dtype)
    trial_surface_curls = _np.empty((n_trial_elements, 3), dtype=dtype)

    for test_index in range(n_test_elements):
        test_element = test_elements[test_index]
        i = test_vertices[test_index]

        test_surface_gradients = (
            test_grid_data.jac_inv_trans[test_element] @ reference_gradient
        )
        test_surface_curls_trans[test_index, :] = (
            _np.cross(
                test_grid_data.normals[test_element], test_surface_gradients[:, i]
            )
            * test_normal_multipliers[test_element]
        )

    for trial_index in range(n_trial_elements):
        trial_element = trial_elements[trial_index]
        i = trial_vertices[trial_index]

        trial_surface_gradients = (
            trial_grid_data.jac_inv_trans[trial_element] @ reference_gradient
        )
        trial_surface_curls[trial_index, :] = (
            _np.cross(
                trial_grid_data.normals[trial_element],
                trial_surface_gradients[:, i],
            )
            * trial_normal_multipliers[trial_element]
        )

    for test_element_index in range(n_test_elements):
        test_element = test_elements[test_element_index]
        test_fun_index = test_vertices[test_element_index]
        test_partial_position = test_positions[test_element_index]

        local_result = _np.zeros((n_trial_elements), dtype=result_type)
        test_global_points = test_grid_data.local2global(test_element, quad_points)
        test_normal = (
            test_grid_data.normals[test_element] * test_normal_multipliers[test_element]
        )
        local_factors = _np.empty(
            n_trial_elements * n_quad_points, dtype=test_global_points.dtype
        )
        tmp = _np.empty(n_trial_elements * n_quad_points, dtype=result_type)
        is_adjacent = _np.zeros(n_trial_elements, dtype=_np.bool_)

        for trial_element_index in range(n_trial_elements):
            trial_element = trial_elements[trial_element_index]
            if grids_identical and elements_adjacent(
                test_grid_data.elements, test_element, trial_element
            ):
                is_adjacent[trial_element_index] = True

        for index in range(n_trial_elements * n_quad_points):
            local_factors[index] = (
                factors[index] * test_grid_data.integration_elements[test_element]
            )
        for test_point_index in range(n_quad_points):
            test_global_point = test_global_points[:, test_point_index]
            kernel_values = kernel_evaluator(
                test_global_point,
                trial_global_points,
                test_normal,
                trial_normals,
                kernel_parameters,
            )
            for index in range(n_trial_elements * n_quad_points):
                tmp[index] = kernel_values[index] * (
                    local_factors[index] * quad_weights[test_point_index]
                )

            for trial_element_index in range(n_trial_elements):
                if is_adjacent[trial_element_index]:
                    continue
                trial_element = trial_elements[trial_element_index]
                trial_fun_index = trial_vertices[trial_element_index]

                trial_normal = (
                    trial_grid_data.normals[trial_element]
                    * trial_normal_multipliers[trial_element]
                )
                normal_prod = _np.dot(test_normal, trial_normal)
                curl_product = (
                    test_surface_curls_trans[test_element_index]
                    @ trial_surface_curls[trial_element_index]
                )

                for quad_point_index in range(n_quad_points):
                    local_result[trial_element_index] += tmp[
                        trial_element_index * n_quad_points + quad_point_index
                    ] * (
                        curl_product
                        + wavenumber
                        * wavenumber
                        * local_test_fun_values[0, test_fun_index, test_point_index]
                        * local_trial_fun_values[0, trial_fun_index, quad_point_index]
                        * normal_prod
                    )

        for trial_element_index in range(n_trial_elements):
            trial_element = trial_elements[trial_element_index]
            trial_fun_index = trial_vertices[trial_element_index]
            trial_partial_position = trial_positions[trial_element_index]

            result[
                test_partial_position,
                trial_partial_position,
            ] += (
                local_result[trial_element_index]
                * test_multipliers[test_element, test_fun_index]
                * trial_multipliers[trial_element, trial_fun_index]
            )
