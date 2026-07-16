import numpy as np
import MyHM.structures as stt
from MyHM.numba.VSIE import build_system_VSIE
from MyHM.numba.VSIE import (
    single_layer_partial_nb,
    cross_single_layer_partial_nb,
    double_layer_partial_nb,
    cross_double_layer_partial_nb,
    ad_double_layer_partial_nb,
    cross_ad_double_layer_partial_nb,
)
from MyHM.numba import (
    ACAPP_numba,
    ACAPP_CCC_numba,
    ACAPlusPP_numba,
    ACAPlusPP_CCC_numba,
)
from vsie.operators.cross_interaction import (
    cross_single_layer,
    cross_double_layer,
    cross_ad_double_layer,
)
from vsie.operators.self_interaction import (
    single_layer,
    double_layer,
    ad_double_layer,
    mass_matrix,
)
from time import time

# # ======================== CONFIGURATION ========================

# Define directory of results:
directory = "Results"
print("Results directory:", directory)

# Check number of threads:
from numba import set_num_threads, get_num_threads

# set_num_threads(16) # Recommended to lower the number of threads if RAM is limited
print("Numba number of threads:", get_num_threads())

# Set static or dynamic scheduling in prange (static scheduling: n_jobs / n_threads)
from numba import set_parallel_chunksize

# Number of consecutive ends for the ACA algorithms (sustained convergence check):
import MyHM.numba.aca

MyHM.numba.aca.N_CONSECUTIVE_ENDS = 3  # NOTE: This value can be changed.
from MyHM.numba.aca import N_CONSECUTIVE_ENDS

print("N_CONSECUTIVE_ENDS:", N_CONSECUTIVE_ENDS)

# # ======================== GRID ========================
print(f"\n{'='*25} GRID {'='*25}\n")

# # SELECT GRID

# - Sphere:
from vsie.geometry.grid import sphere
grid_name = "SPHERE r=1"
print("PROPERTIES:")
density_int = 2  # kg/m3
print("- Density (int):", density_int, "kg/m^3")
wavespeed_int = 3  # m/s
print("- Sound speed (int):", wavespeed_int, "m/s")
density_ext = 1  # kg/m3
print("- Density (ext):", density_ext, "kg/m^3")
wavespeed_ext = 1  # m/s
print("- Sound speed (ext):", wavespeed_ext, "m/s")
frequency = 6.7  # Hz
print("- Frequency:", frequency, "Hz")
r = 1  # m
print("- Sphere radius:", r, "m")
ppw = 6
print("- Points per wavelength:", ppw)
wavelength = wavespeed_ext / frequency
print("- wavelength (ext):", wavelength, "m")
element_size = wavelength / ppw
print("- element_size (ext):", element_size, "m")
k = 2 * np.pi * frequency / wavespeed_ext
print("- wavenumber-k (ext):", k)
outer_cube = (
    2 * (r) + 2 * 0.024691358024691246
)  # This last sum is equivalent to + 2*vox_size[0]
space, idx_int, idx_ext, surf_grid, weights, surf_weights, normals = sphere(
    r, outer_cube, wavelength, vox_per_wave=ppw
)
int_grid = space[idx_int]
surf_grid = surf_grid
print("\nGRID NAME:", grid_name)
print("GRID INT SHAPE:", int_grid.shape)
print("ESTIMATED RAM USAGE (INT):", int_grid.shape[0] ** 2 * 128 / 8 * 1e-9, "GB")
print("GRID SURF SHAPE:", surf_grid.shape)
print("ESTIMATED RAM USAGE (SURF):", surf_grid.shape[0] ** 2 * 128 / 8 * 1e-9, "GB")
densities = density_int * np.ones(int_grid.shape[0])
speeds = wavespeed_int * np.ones(int_grid.shape[0])

# # - Cube:
# from vsie.geometry.grid import concentric_cubes
# grid_name = "CUBE d=1"
# print("PROPERTIES:")
# density_int = 2  # kg/m3
# print("- Density (int):", density_int, "kg/m^3")
# wavespeed_int = 3  # m/s
# print("- Sound speed (int):", wavespeed_int, "m/s")
# density_ext = 1  # kg/m3
# print("- Density (ext):", density_ext, "kg/m^3")
# wavespeed_ext = 1  # m/s
# print("- Sound speed (ext):", wavespeed_ext, "m/s")
# frequency = 20  # Hz
# print("- Frequency:", frequency, "Hz")
# d = 1  # m
# print("- Length of cube:", d, "m")
# ppw = 6
# print("- Points per wavelength:", ppw)
# wavelength = wavespeed_ext / frequency
# print("- wavelength (ext):", wavelength, "m")
# element_size = wavelength / ppw
# print("- element_size (ext):", element_size, "m")
# k = 2 * np.pi * frequency / wavespeed_ext
# print("- wavenumber-k (ext):", k)
# outer_cube = d + 0.1
# space, idx_int, idx_ext, surf_grid, weights, surf_weights, normals = concentric_cubes(
#     d, outer_cube, wavelength, vox_per_wave=ppw
# )
# int_grid = space[idx_int]
# surf_grid = surf_grid
# print("\nGRID NAME:", grid_name)
# print("GRID INT SHAPE:", int_grid.shape)
# print("ESTIMATED RAM USAGE (INT):", int_grid.shape[0] ** 2 * 128 / 8 * 1e-9, "GB")
# print("GRID SURF SHAPE:", surf_grid.shape)
# print("ESTIMATED RAM USAGE (SURF):", surf_grid.shape[0] ** 2 * 128 / 8 * 1e-9, "GB")
# densities = density_int * np.ones(int_grid.shape[0])
# speeds = wavespeed_int * np.ones(int_grid.shape[0])

# # - Ellipsoid:
# from vsie.geometry.extra import ellipsoid
# grid_name = "ELLIPSOID a=1, b=1, c=5"
# print("PROPERTIES:")
# density_int = 2  # kg/m3
# print("- Density (int):", density_int, "kg/m^3")
# wavespeed_int = 3  # m/s
# print("- Sound speed (int):", wavespeed_int, "m/s")
# density_ext = 1  # kg/m3
# print("- Density (ext):", density_ext, "kg/m^3")
# wavespeed_ext = 1  # m/s
# print("- Sound speed (ext):", wavespeed_ext, "m/s")
# frequency = 3  # Hz
# print("- Frequency:", frequency, "Hz")
# a = 1  # m
# b = 1  # m
# c = 5  # m
# print("- Semi-axes:", (a, b, c), "m")
# ppw = 6
# print("- Points per wavelength:", ppw)
# wavelength = wavespeed_ext / frequency
# print("- wavelength (ext):", wavelength, "m")
# element_size = wavelength / ppw
# print("- element_size (ext):", element_size, "m")
# k = 2 * np.pi * frequency / wavespeed_ext
# print("- wavenumber-k (ext):", k)
# space, idx_int, idx_ext = ellipsoid(a, b, c, wavelength=wavelength, vox_per_wave=ppw)
# int_grid = space[idx_int]
# # surf_grid = surf_grid
# print("\nGRID NAME:", grid_name)
# print("GRID INT SHAPE:", int_grid.shape)
# print("ESTIMATED RAM USAGE (INT):", int_grid.shape[0] ** 2 * 128 / 8 * 1e-9, "GB")
# # print("GRID SURF SHAPE:", surf_grid.shape)
# # print("ESTIMATED RAM USAGE (SURF):", surf_grid.shape[0]**2 * 128/8 * 1e-9, "GB")
# # - Homogeneous:
# print("[HOMOGENEOUS ELLIPSOID]")
# densities = density_int * np.ones(int_grid.shape[0])
# speeds = wavespeed_int * np.ones(int_grid.shape[0])

# # ======================== VSIE SYSTEM ========================
print(f"\n{'='*25} BUILD VSIE SYSTEM {'='*25}\n")

t0 = time()
info, vox_size = build_system_VSIE(
    int_grid,
    densities,
    speeds,
    frequency=frequency,
    ext_density=density_ext,
    ext_wavespeed=wavespeed_ext,
    points_tol=1e-15,
)
print(f"Time of VSIE system's construction: {time()-t0} s")
size_surf = np.int64(info.surf_grid.shape[0])
size_int = np.int64(info.int_grid.shape[0])
print("Size interior:", size_int)
print("Size surface:", size_surf)

# # ======================== OPERATOR ========================
print(f"\n{'='*25} OPERATOR {'='*25}\n")

# # NOTE: Select an operator:

# # - single layer:
# boundary_operator = lambda: single_layer(info.kappa, info.int_grid, info.int_alpha, info.int_beta, info.int_w)
# assembler = single_layer_partial_nb
# boundary_operator_name = "single layer"
# - double layer:
boundary_operator = lambda: double_layer(info.kappa, info.surf_grid, info.normals, info.diff_alpha, info.surf_w)
assembler = double_layer_partial_nb
boundary_operator_name = "double layer"
# # - adjoint double layer:
# boundary_operator = lambda: ad_double_layer(info.kappa, info.int_grid, info.int_grad_alpha, info.int_w)
# assembler = ad_double_layer_partial_nb
# boundary_operator_name = "adjoint double layer"
# # - cross single layer:
# boundary_operator = lambda: cross_single_layer(info.kappa, info.surf_grid, info.int_grid, info.int_alpha, info.int_beta, info.int_w)
# assembler = cross_single_layer_partial_nb
# boundary_operator_name = "cross single layer"
# # - cross double layer:
# boundary_operator = lambda: cross_double_layer(info.kappa, info.int_grid, info.surf_grid, info.normals, info.diff_alpha, info.surf_w)
# assembler = cross_double_layer_partial_nb
# boundary_operator_name = "cross double layer"
# # - cross adjoint double layer:
# boundary_operator = lambda: cross_ad_double_layer(info.kappa, info.surf_grid, info.int_grid, info.int_grad_alpha, info.int_w)
# assembler = cross_ad_double_layer_partial_nb
# boundary_operator_name = "cross adjoint double layer"

# # Complete matrix:
# # M = np.block([
# #     [mass_op_surf+dl_op_surf,  -sl_op_surf_int + ad_dl_op_surf_int     ],
# #     [dl_op_int_surf        ,  mass_op_int - sl_op_int + ad_dl_op_int]
# # ])

print("Selected operator:", boundary_operator_name)

# # ======================== TREES ========================
print(f"\n{'='*25} TREES {'='*25}\n")

octrees = []
spaces = [info.int_grid, info.surf_grid]
space_names = ["int_grid", "surf_grid"]

for i in range(len(spaces)):
    print(f"[Octree: {space_names[i]}]")

    # Vertices:
    vertices = spaces[i]
    print("Shape vertices:", vertices.shape)

    # Bbox:
    mins = np.min(vertices, axis=0)
    maxs = np.max(vertices, axis=0)
    bbox_space = np.array([mins - (vox_size / 2), maxs + (vox_size / 2)]).T
    print("Bbox space:\n", bbox_space)

    # DOF indices:
    dof_indices = list(range(vertices.shape[0]))
    print("DOF indices:", len(dof_indices))

    # Octree:
    if i == 0:
        maximum_element_diameter = np.sqrt(np.sum(vox_size**2))
        octree = stt.Octree(
            vertices,
            dof_indices,
            bbox_space,
            maximum_element_diameter,
            stop_size=30,
            max_depth=5,
        )  # NOTE: These values can be changed.
    else:
        posibilities = [
            np.sqrt(vox_size[0] ** 2 + vox_size[1] ** 2),
            np.sqrt(vox_size[1] ** 2 + vox_size[2] ** 2),
            np.sqrt(vox_size[0] ** 2 + vox_size[2] ** 2),
        ]
        maximum_element_diameter = max(posibilities)
        octree = stt.Octree(
            vertices,
            dof_indices,
            bbox_space,
            maximum_element_diameter,
            stop_size=20,
            max_depth=5,
        )  # NOTE: These values can be changed.
    ti = time()
    octree.generate_tree()
    tf = time()
    octrees.append(octree)
    print(f"Generate Octree time: {tf-ti}")
    print(f"Octree max_depth: {octree.max_depth}")
    print(f"Octree stop_size: {octree.stop_size}")
    print("Deepest level Octree:", octree.deepest_level)
    print("Check valid Octree:", octree.check_valid_tree())
    print()

octree_int, octree_surf = octrees

if boundary_operator_name in ["double layer"]:
    octree1, octree2 = octree_surf, octree_surf
    expected_shape = (size_surf, size_surf)
    print("[Surface x Surface Tree3D]")
elif boundary_operator_name in ["single layer", "adjoint double layer"]:
    octree1, octree2 = octree_int, octree_int
    expected_shape = (size_int, size_int)
    print("[Interior x Interior Tree3D]")
elif boundary_operator_name in ["cross double layer"]:
    octree1, octree2 = octree_int, octree_surf
    expected_shape = (size_int, size_surf)
    print("[Interior x Surface Tree3D]")
elif boundary_operator_name in ["cross single layer", "cross adjoint double layer"]:
    octree1, octree2 = octree_surf, octree_int
    expected_shape = (size_surf, size_int)
    print("[Surface x Interior Tree3D]")
else:
    raise NotImplementedError

t0 = time()
tree_3d = stt.Tree3D(octree1, octree2, dtype=np.complex128)
tree_3d.generate_adm_tree(show_progress=True)
print(f"Generate Tree3D time: {time()-t0}")
print("Tree3D stats:")
print(tree_3d.stats)
assert (
    tree_3d.shape == expected_shape
), "Shape of Tree3D is different from teh one expected"

# # ======================== FULL MATRIX ========================
print(f"\n{'='*25} FULL MATRIX {'='*25}\n")

np.random.seed(0)

# Matrix:
t0 = time()
A = boundary_operator()
tf = time()
print(f"Generate complete matrix A time (compilation): {tf-t0} s")
del A
t0 = time()
A = boundary_operator()
tf = time()
print(f"Generate complete matrix A time (normal): {tf-t0} s")

# Random vector:
b = np.random.rand(A.shape[1])

print("Shapes A and b:", A.shape, b.shape)
t0 = time()
result = A @ b
tf = time()
print(f"Time of matvec (Full matrix): {tf-t0} s")
del A  # NOTE: delete A if it uses a lot of RAM.

# # ======================== COMRPESSION ========================
print(f"\n{'='*25} COMPRESSION {'='*25}\n")

epsilons = [10 ** (-i) for i in range(1, 11)]
formatted_epsilons = [np.format_float_scientific(e, precision=3) for e in epsilons]
errors1 = []
errors2 = []
errors3 = []
errors4 = []
used_storages = []
types = []
total_storage_without_compression = (
    tree_3d.calculate_matrix_storage_without_compression()
)

for i in range(len(epsilons)):
    print(f"\n{i:02}) Epsilon: {formatted_epsilons[i]}\n")

    # # ======================== NUMBA ========================

    set_parallel_chunksize(
        1
    )  # Dynamic scheduling for compression # NOTE: 0 is faster for smaller examples
    t0 = time()
    tree_3d.add_compressed_matrix_numba(
        info,
        assembler,
        ACAPP_numba,
        epsilons[i],
        show_progress=True,
        update_interval=10 * 60,
    )
    tf = time()
    print(f"Time of compression (numba assembly ACAPP): {tf-t0} s")
    set_parallel_chunksize(0)
    # t0 = time()
    # aux_result3 = tree_3d.dot_python(b)
    # tf = time()
    # print(f"Time of matvec (dot_python): {tf-t0} s")
    t0 = time()
    aux_result3 = tree_3d.dot_numba(b)
    tf = time()
    print(f"Time of matvec (dot_numba): {tf-t0} s")
    t0 = time()
    aux_result3 = tree_3d.dot_numba(b)
    tf = time()
    print(f"Time of matvec (dot_numba again): {tf-t0} s")
    used_storages.append(tree_3d.calculate_compressed_matrix_storage())
    types.append("ACAPP")
    errors1.append(np.linalg.norm(result - aux_result3) / np.linalg.norm(result))
    print("Relative error:", errors1[-1])
    print(
        "Compression rate:",
        used_storages[-1] / total_storage_without_compression * 100,
        "%",
    )
    print()
    tree_3d.clear_compression()
    tree_3d.clear_compression_nb()

    set_parallel_chunksize(
        1
    )  # Dynamic scheduling for compression # NOTE: 0 is faster for smaller examples
    t0 = time()
    tree_3d.add_compressed_matrix_numba(
        info,
        assembler,
        ACAPP_CCC_numba,
        epsilons[i],
        show_progress=True,
        update_interval=10 * 60,
    )
    tf = time()
    print(f"Time of compression (numba assembly ACAPP_CCC): {tf-t0} s")
    set_parallel_chunksize(0)
    # t0 = time()
    # aux_result4 = tree_3d.dot_python(b)
    # tf = time()
    # print(f"Time of matvec (dot_python): {tf-t0} s")
    t0 = time()
    aux_result4 = tree_3d.dot_numba(b)
    tf = time()
    print(f"Time of matvec (dot_numba): {tf-t0} s")
    t0 = time()
    aux_result4 = tree_3d.dot_numba(b)
    tf = time()
    print(f"Time of matvec (dot_numba again): {tf-t0} s")
    used_storages.append(tree_3d.calculate_compressed_matrix_storage())
    types.append("ACAPP_CCC")
    errors2.append(np.linalg.norm(result - aux_result4) / np.linalg.norm(result))
    print("Relative error:", errors2[-1])
    print(
        "Compression rate:",
        used_storages[-1] / total_storage_without_compression * 100,
        "%",
    )
    print()
    tree_3d.clear_compression()
    tree_3d.clear_compression_nb()

    set_parallel_chunksize(
        1
    )  # Dynamic scheduling for compression # NOTE: 0 is faster for smaller examples
    t0 = time()
    tree_3d.add_compressed_matrix_numba(
        info,
        assembler,
        ACAPlusPP_numba,
        epsilons[i],
        show_progress=True,
        update_interval=10 * 60,
    )
    tf = time()
    print(f"Time of compression (numba assembly ACAPlusPP): {tf-t0} s")
    set_parallel_chunksize(0)
    # t0 = time()
    # aux_result5 = tree_3d.dot_python(b)
    # tf = time()
    # print(f"Time of matvec (dot_python): {tf-t0} s")
    t0 = time()
    aux_result5 = tree_3d.dot_numba(b)
    tf = time()
    print(f"Time of matvec (dot_numba): {tf-t0} s")
    t0 = time()
    aux_result5 = tree_3d.dot_numba(b)
    tf = time()
    print(f"Time of matvec (dot_numba again): {tf-t0} s")
    used_storages.append(tree_3d.calculate_compressed_matrix_storage())
    types.append("ACAPlusPP")
    errors3.append(np.linalg.norm(result - aux_result5) / np.linalg.norm(result))
    print("Relative error:", errors3[-1])
    print(
        "Compression rate:",
        used_storages[-1] / total_storage_without_compression * 100,
        "%",
    )
    print()
    tree_3d.clear_compression()
    tree_3d.clear_compression_nb()

    set_parallel_chunksize(
        1
    )  # Dynamic scheduling for compression # NOTE: 0 is faster for smaller examples
    t0 = time()
    tree_3d.add_compressed_matrix_numba(
        info,
        assembler,
        ACAPlusPP_CCC_numba,
        epsilons[i],
        show_progress=True,
        update_interval=10 * 60,
    )
    tf = time()
    print(f"Time of compression (numba assembly ACAPlusPP_CCC): {tf-t0} s")
    set_parallel_chunksize(0)
    # t0 = time()
    # aux_result6 = tree_3d.dot_python(b)
    # tf = time()
    # print(f"Time of matvec (dot_python): {tf-t0} s")
    t0 = time()
    aux_result6 = tree_3d.dot_numba(b)
    tf = time()
    print(f"Time of matvec (dot_numba): {tf-t0} s")
    t0 = time()
    aux_result6 = tree_3d.dot_numba(b)
    tf = time()
    print(f"Time of matvec (dot_numba again): {tf-t0} s")
    used_storages.append(tree_3d.calculate_compressed_matrix_storage())
    types.append("ACAPlusPP_CCC")
    errors4.append(np.linalg.norm(result - aux_result6) / np.linalg.norm(result))
    print("Relative error:", errors4[-1])
    print(
        "Compression rate:",
        used_storages[-1] / total_storage_without_compression * 100,
        "%",
    )
    print()
    tree_3d.clear_compression_nb()

    # # ==================================================================

    # Save results:
    np.save(f"{directory}/errors_ACAPP.npy", errors1)
    np.save(f"{directory}/errors_ACAPP_CCC.npy", errors2)
    np.save(f"{directory}/errors_ACAPlusPP.npy", errors3)
    np.save(f"{directory}/errors_ACAPlusPP_CCC.npy", errors4)
    np.save(f"{directory}/used_storages.npy", used_storages)
    np.save(f"{directory}/types.npy", types)

    # Results summary:
    print(f"Relative errors for epsilon: {formatted_epsilons[i]}")
    print("Relative error (numba assembly ACAPP):        ", errors1[-1])
    print("Relative error (numba assembly ACAPP_CCC):    ", errors2[-1])
    print("Relative error (numba assembly ACAPlusPP):    ", errors3[-1])
    print("Relative error (numba assembly ACAPlusPP_CCC):", errors4[-1])

    # Clear compression and continue:
    tree_3d.clear_compression()
