from collections import OrderedDict
from numba import float64, int64, int32, bool_

# from numba.types import unicode_type
from bempp_cl.api.grid.grid import GridDataDouble
from numba.experimental import jitclass

spec = OrderedDict()
spec["quad_points"] = float64[::1, :]
spec["quad_weights"] = float64[::1]
spec["nshape_trial"] = int64
spec["nshape_test"] = int64
spec["grids_identical"] = bool_
spec["domain_grid_data"] = GridDataDouble.class_type.instance_type
spec["dual_to_range_grid_data"] = GridDataDouble.class_type.instance_type
spec["domain_local_multipliers"] = float64[:, ::1]
spec["dual_to_range_local_multipliers"] = float64[:, ::1]
spec["domain_normal_multipliers"] = int32[::1]
spec["dual_to_range_normal_multipliers"] = int32[::1]
spec["local_trial_fun_values"] = float64[:, :, ::1]
spec["local_test_fun_values"] = float64[:, :, ::1]
spec["kernel_parameters"] = float64[::1]
# spec['kernel_type'] = unicode_type
# spec['assembly_type'] = unicode_type
spec["domain_global2local"] = int64[:, ::1]
spec["domain_global2local_pos"] = int64[::1]
spec["dual_to_range_global2local"] = int64[:, ::1]
spec["dual_to_range_global2local_pos"] = int64[::1]


@jitclass(spec)
class Info_BEM:
    def __init__(
        self,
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
    ):
        self.quad_points = quad_points
        self.quad_weights = quad_weights
        self.nshape_trial = nshape_trial
        self.nshape_test = nshape_test
        self.grids_identical = grids_identical
        self.domain_grid_data = domain_grid_data
        self.dual_to_range_grid_data = dual_to_range_grid_data
        self.domain_local_multipliers = domain_local_multipliers
        self.dual_to_range_local_multipliers = dual_to_range_local_multipliers
        self.domain_normal_multipliers = domain_normal_multipliers
        self.dual_to_range_normal_multipliers = dual_to_range_normal_multipliers
        self.local_trial_fun_values = local_trial_fun_values
        self.local_test_fun_values = local_test_fun_values
        self.kernel_parameters = kernel_parameters
        # self.kernel_type = kernel_type
        # self.assembly_type = assembly_type
        self.domain_global2local = domain_global2local
        self.domain_global2local_pos = domain_global2local_pos
        self.dual_to_range_global2local = dual_to_range_global2local
        self.dual_to_range_global2local_pos = dual_to_range_global2local_pos
