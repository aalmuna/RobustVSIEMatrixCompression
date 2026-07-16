import bempp_cl.api
import numpy as np
import MyHM.structures as stt
from MyHM.numba.BEM import build_system_BEM, singular_assembler_sparse
from MyHM.numba import (
    ACAPP_numba,
    ACAPP_CCC_numba,
    ACAPlusPP_numba,
    ACAPlusPP_CCC_numba,
)
from time import time

# # ======================== CONFIGURATION ========================

# Define directory of results:
directory = "Results"
print("Results directory:", directory)

# Select default device of Bempp-cl:
# bempp_cl.api.DEFAULT_DEVICE_INTERFACE = 'opencl'
bempp_cl.api.DEFAULT_DEVICE_INTERFACE = "numba"

# Check number of threads:
from numba import set_num_threads, get_num_threads

# set_num_threads(16) # Recommended to lower the number of threads if RAM is limited
print("Numba number of threads:", get_num_threads())

# Set static or dynamic scheduling in prange (static scheduling: n_jobs / n_threads)
from numba import set_parallel_chunksize

# Number of consecutive ends for the ACA algorithms (sustained convergence check):
import MyHM.numba.aca

MyHM.numba.aca.N_CONSECUTIVE_ENDS = 2  # NOTE: This value can be changed.
from MyHM.numba.aca import N_CONSECUTIVE_ENDS

print("N_CONSECUTIVE_ENDS:", N_CONSECUTIVE_ENDS)

# # ======================== GRID ========================
print(f"\n{'='*25} GRID {'='*25}\n")

# - Sphere:
from bempp_cl.api.shapes import sphere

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
grid = sphere(r=r, origin=(0, 0, 0), h=element_size)
print("GRID NAME:", grid_name)
print("GRID SHAPE:", grid.vertices.shape)
print("ESTIMATED RAM USAGE:", grid.vertices.shape[1] ** 2 * 128 / 8 * 1e-9, "GB")

# # ======================== TREES ========================
print(f"\n{'='*25} TREES {'='*25}\n")

bbox = grid.bounding_box
print("Bbox:\n", bbox)
space = bempp_cl.api.function_space(grid, "P", 1)
print(f"Global DOF count: {space.global_dof_count}")
print(f"# Vertices: {grid.vertices.shape[1]}")
dof_indices = list(range(space.global_dof_count))
excluded_vertices = np.unique(grid.elements[(space.local_multipliers == 0).T])
mask = np.ones(grid.vertices.shape[1], dtype=bool)
mask[excluded_vertices] = False
vertices = grid.vertices[:, mask]
print(f"# Vertices DOFs: {vertices.shape[1]}")
print()

t0 = time()
octree = stt.Octree(
    vertices.T,
    dof_indices,
    bbox,
    grid.maximum_element_diameter,
    stop_size=15,
    max_depth=5,
)  # NOTE: These values can be changed.
octree.generate_tree()
print(f"Generate Octree time: {time()-t0}")
print(f"Octree max_depth: {octree.max_depth}")
print(f"Octree stop_size: {octree.stop_size}")
print(f"Deepest level Octree: {octree.deepest_level}")
print("Check valid Octree:", octree.check_valid_tree())
print()

t0 = time()
tree_3d = stt.Tree3D(octree, octree, dtype=np.complex128)
tree_3d.generate_adm_tree(show_progress=True)
print(f"Generate Tree3D time: {time()-t0}")
print("Tree3D stats:")
print(tree_3d.stats)

# # ======================== OPERATOR ========================
print(f"\n{'='*25} OPERATOR {'='*25}\n")

# NOTE: Select an operator:
# boundary_operator = bempp_cl.api.operators.boundary.helmholtz.single_layer(space, space, space, k)
# boundary_operator_name = "single layer"
boundary_operator = bempp_cl.api.operators.boundary.helmholtz.double_layer(space, space, space, k)
boundary_operator_name = "double layer"
# boundary_operator = bempp_cl.api.operators.boundary.helmholtz.adjoint_double_layer(space, space, space, k)
# boundary_operator_name = "adjoint double layer"
# boundary_operator = bempp_cl.api.operators.boundary.helmholtz.hypersingular(space, space, space, k)
# boundary_operator_name = "hypersingular"
# boundary_operator = bempp_cl.api.operators.boundary.modified_helmholtz.single_layer(space, space, space, k)
# boundary_operator_name = "modified single layer"
# boundary_operator = bempp_cl.api.operators.boundary.modified_helmholtz.double_layer(space, space, space, k)
# boundary_operator_name = "modified double layer"
# boundary_operator = bempp_cl.api.operators.boundary.modified_helmholtz.adjoint_double_layer(space, space, space, k)
# boundary_operator_name = "modified adjoint double layer"
# boundary_operator = bempp_cl.api.operators.boundary.modified_helmholtz.hypersingular(space, space, space, k)
# boundary_operator_name = "modified hypersingular"

print("Selected operator:", boundary_operator_name)
info, assembler = build_system_BEM(boundary_operator)

# # ======================== FULL MATRIX ========================
print(f"\n{'='*25} FULL MATRIX {'='*25}\n")

np.random.seed(0)

# Matrix:
t0 = time()
A = np.array(boundary_operator.weak_form().A)
tf = time()
print(f"Generate complete matrix A time (compilation): {tf-t0} s")
del A
boundary_operator._cached = None
t0 = time()
A = np.array(boundary_operator.weak_form().A)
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

print("Assembly singular part:")
t0 = time()
singular_sm = singular_assembler_sparse("numba", boundary_operator)
tf = time()
print(f"Time assembly: {tf-t0} s")
t0 = time()
singular_sm = singular_assembler_sparse("numba", boundary_operator)
tf = time()
print(f"Time assembly: {tf-t0} s")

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
    aux_result3 += singular_sm @ b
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
    aux_result4 += singular_sm @ b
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
    aux_result5 += singular_sm @ b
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
    aux_result6 += singular_sm @ b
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
