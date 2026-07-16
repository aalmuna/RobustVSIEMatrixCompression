import numpy as _np
from bempp_cl.api.integration.triangle_gauss import rule
from bempp_cl.api.utils.helpers import get_type
from MyHM.numba.BEM.info_class import Info_BEM
from MyHM.numba.BEM.assemblers import (
    helmholtz_single_layer_nb,
    helmholtz_double_layer_nb,
    helmholtz_ad_double_layer_nb,
    helmholtz_hypersingular_nb,
    mod_helmholtz_single_layer_nb,
    mod_helmholtz_double_layer_nb,
    mod_helmholtz_ad_double_layer_nb,
    mod_helmholtz_hypersingular_nb,
)


def build_system_BEM(boundary_operator):
    # Double precision:
    precision = "double"  # REMARK: Because of Numba, everything is in double precision.
    data_type = get_type(precision).real

    # Kernel parameters:
    parameters = boundary_operator.parameters
    kernel_parameters = _np.array(boundary_operator.descriptor.options, dtype=data_type)

    # Quadrature rule:
    order = parameters.quadrature.regular
    quad_points, quad_weights = rule(order)

    # Spaces characteristics:
    domain = boundary_operator.domain
    dual_to_range = boundary_operator.dual_to_range
    domain_grid_data = domain.grid.data(precision)
    dual_to_range_grid_data = dual_to_range.grid.data(precision)
    domain_local_multipliers = domain.local_multipliers.astype(data_type)
    dual_to_range_local_multipliers = dual_to_range.local_multipliers.astype(data_type)
    domain_normal_multipliers = domain.normal_multipliers
    dual_to_range_normal_multipliers = dual_to_range.normal_multipliers

    trial_shapeset = domain.shapeset.evaluate
    test_shapeset = dual_to_range.shapeset.evaluate
    local_trial_fun_values = trial_shapeset(quad_points)
    local_test_fun_values = test_shapeset(quad_points)

    nshape_trial = domain.number_of_shape_functions
    nshape_test = dual_to_range.number_of_shape_functions
    grids_identical = domain.grid == dual_to_range.grid

    # Identify assembler:
    kernel_type = boundary_operator.descriptor.kernel_type
    assembly_type = boundary_operator.descriptor.assembly_type

    # Flatten globa2local (domain):
    domain_global2local = []
    domain_global2local_pos = _np.zeros(len(domain.global2local) + 1, dtype=_np.int64)
    for i, item in enumerate(domain.global2local):
        domain_global2local_pos[i + 1] = len(item) + domain_global2local_pos[i]
        for element_and_vertex in item:
            domain_global2local.append(element_and_vertex)
    domain_global2local = _np.array(domain_global2local)

    # Flatten globa2local (domain):
    dual_to_range_global2local = []
    dual_to_range_global2local_pos = _np.zeros(
        len(dual_to_range.global2local) + 1, dtype=_np.int64
    )
    for i, item in enumerate(dual_to_range.global2local):
        dual_to_range_global2local_pos[i + 1] = (
            len(item) + dual_to_range_global2local_pos[i]
        )
        for element_and_vertex in item:
            dual_to_range_global2local.append(element_and_vertex)
    dual_to_range_global2local = _np.array(domain_global2local)

    # Assemblers: (Classic Helmholtz)
    if kernel_type == "helmholtz_single_layer" and assembly_type == "default_scalar":
        assembler = helmholtz_single_layer_nb
    elif kernel_type == "helmholtz_double_layer":
        assembler = helmholtz_double_layer_nb
    elif kernel_type == "helmholtz_adjoint_double_layer":
        assembler = helmholtz_ad_double_layer_nb
    elif (
        kernel_type == "helmholtz_single_layer"
        and assembly_type == "helmholtz_hypersingular"
    ):
        assembler = helmholtz_hypersingular_nb

    # Assemblers: (Modified Helmholtz)
    elif (
        kernel_type == "modified_helmholtz_single_layer"
        and assembly_type == "default_scalar"
    ):
        assembler = mod_helmholtz_single_layer_nb
    elif kernel_type == "modified_helmholtz_double_layer":
        assembler = mod_helmholtz_double_layer_nb
    elif kernel_type == "modified_helmholtz_adjoint_double_layer":
        assembler = mod_helmholtz_ad_double_layer_nb
    elif (
        kernel_type == "modified_helmholtz_single_layer"
        and assembly_type == "modified_helmholtz_hypersingular"
    ):
        assembler = mod_helmholtz_hypersingular_nb
    else:
        raise NotImplementedError(
            f"'{kernel_type}' kernel type or '{assembly_type}' assembly type not implemented."
        )

    # Create BEM info object:
    info = Info_BEM(
        quad_points,
        quad_weights,
        nshape_trial,
        nshape_test,
        grids_identical,
        domain_grid_data,
        dual_to_range_grid_data,
        domain_local_multipliers,
        dual_to_range_local_multipliers,
        domain_normal_multipliers,
        dual_to_range_normal_multipliers,
        local_trial_fun_values,
        local_test_fun_values,
        kernel_parameters,
        # kernel_type,
        # assembly_type,
        domain_global2local,
        domain_global2local_pos,
        dual_to_range_global2local,
        dual_to_range_global2local_pos,
    )

    # Return info and assembler!
    return info, assembler
