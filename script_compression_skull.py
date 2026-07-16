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
from numba import njit
from functools import partial
from time import time
import os

# # ======================== CONFIGURATION ========================

# Define directory of results:
directory = "Results"
print("Results directory:", directory)

# Check number of threads:
from numba import get_num_threads

print("Numba number of threads:", get_num_threads())

# Set static or dynamic scheduling in prange (static scheduling: n_jobs / n_threads)
from numba import set_parallel_chunksize

# Number of consecutive ends for the ACA algorithms (sustained convergence check):
import MyHM.numba.aca

MyHM.numba.aca.N_CONSECUTIVE_ENDS = 2
from MyHM.numba.aca import N_CONSECUTIVE_ENDS

print("N_CONSECUTIVE_ENDS:", N_CONSECUTIVE_ENDS)

# # ======================== GRID ========================
print(f"\n{'='*25} GRID {'='*25}\n")

# - SKULL SLAB V2:
name = "SKULL SLAB V2"
points = np.load("grids/Voxels data v2/voxel_points_v2_moved.npy")
densities = np.load("grids/Voxels data v2/density_of_sound_v2.npy")
speeds = np.load("grids/Voxels data v2/speed_of_sound_v2.npy")
print("GRID NAME:", name)

# # ======================== VSIE SYSTEM ========================
print(f"\n{'='*25} BUILD VSIE SYSTEM {'='*25}\n")

frequency = 500e3  # Hz
density_ext = 1000  # kg/m3
wavespeed_ext = 1500  # m/s

t0 = time()
info, vox_size = build_system_VSIE(
    points,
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
print("ESTIMATED RAM USAGE (INT):", size_int**2 * 128 / 8 * 1e-9, "GB")
print("ESTIMATED RAM USAGE (SURF):", size_surf**2 * 128 / 8 * 1e-9, "GB")
print(
    "ESTIMATED RAM USAGE (TOTAL):", (size_int + size_surf) ** 2 * 128 / 8 * 1e-9, "GB"
)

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
            max_depth=4,
        )  # NOTE: These values can be changed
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
            max_depth=4,
        )  # NOTE: These values can be changed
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

print("[Interior x Interior Tree3D]")
tree_3d_int_int = stt.Tree3D(octree_int, octree_int, dtype=np.complex128)
t0 = time()
tree_3d_int_int.generate_adm_tree(show_progress=True)
print(f"Generate Tree3D time: {time()-t0}")
print("Deepest level Tree3D:", tree_3d_int_int.deepest_level)
print("Check valid Tree3D:", tree_3d_int_int.check_valid_tree())
print("Tree3D stats:")
print(tree_3d_int_int.stats)
print()

print("[Surface x Surface Tree3D]")
tree_3d_surf_surf = stt.Tree3D(octree_surf, octree_surf, dtype=np.complex128)
t0 = time()
tree_3d_surf_surf.generate_adm_tree(show_progress=True)
print(f"Generate Tree3D time: {time()-t0}")
print("Deepest level Tree3D:", tree_3d_surf_surf.deepest_level)
print("Check valid Tree3D:", tree_3d_surf_surf.check_valid_tree())
print("Tree3D stats:")
print(tree_3d_surf_surf.stats)
print()

print("[Surface x Interior Tree3D]")
tree_3d_surf_int = stt.Tree3D(octree_surf, octree_int, dtype=np.complex128)
t0 = time()
tree_3d_surf_int.generate_adm_tree(show_progress=True)
print(f"Generate Tree3D time: {time()-t0}")
print("Deepest level Tree3D:", tree_3d_surf_int.deepest_level)
print("Check valid Tree3D:", tree_3d_surf_int.check_valid_tree())
print("Tree3D stats:")
print(tree_3d_surf_int.stats)
print()

print("[Interior x Surface Tree3D]")
tree_3d_int_surf = stt.Tree3D(octree_int, octree_surf, dtype=np.complex128)
t0 = time()
tree_3d_int_surf.generate_adm_tree(show_progress=True)
print(f"Generate Tree3D time: {time()-t0}")
print("Deepest level Tree3D:", tree_3d_int_surf.deepest_level)
print("Check valid Tree3D:", tree_3d_int_surf.check_valid_tree())
print("Tree3D stats:")
print(tree_3d_int_surf.stats)

# # ======================== COMRPESSION ========================
print(f"\n{'='*25} COMPRESSION {'='*25}\n")

# ==== M BLOCKS: ====
names = ["M_NW", "M_NE", "M_SW", "M_SE"]
trees = [tree_3d_surf_surf, tree_3d_surf_int, tree_3d_int_surf, tree_3d_int_int]
# To get full matrix and ACAPP:
full_assemblers = [
    [
        lambda: partial(
            double_layer,
            info.kappa,
            info.surf_grid,
            info.normals,
            info.diff_alpha,
            info.surf_w,
        )()
    ],
    [
        lambda: -partial(
            cross_single_layer,
            info.kappa,
            info.surf_grid,
            info.int_grid,
            info.int_alpha,
            info.int_beta,
            info.int_w,
        )(),
        lambda: partial(
            cross_ad_double_layer,
            info.kappa,
            info.surf_grid,
            info.int_grid,
            info.int_grad_alpha,
            info.int_w,
        )(),
    ],
    [
        lambda: partial(
            cross_double_layer,
            info.kappa,
            info.int_grid,
            info.surf_grid,
            info.normals,
            info.diff_alpha,
            info.surf_w,
        )()
    ],
    [
        lambda: -partial(
            single_layer,
            info.kappa,
            info.int_grid,
            info.int_alpha,
            info.int_beta,
            info.int_w,
        )(),
        lambda: partial(
            ad_double_layer, info.kappa, info.int_grid, info.int_grad_alpha, info.int_w
        )(),
    ],
]
# To get numba version:
numba_assemblers = [
    njit(
        lambda rows, cols, info, dtype: double_layer_partial_nb(rows, cols, info, dtype)
    ),
    njit(
        lambda rows, cols, info, dtype: -cross_single_layer_partial_nb(
            rows, cols, info, dtype
        )
        + cross_ad_double_layer_partial_nb(rows, cols, info, dtype)
    ),
    njit(
        lambda rows, cols, info, dtype: cross_double_layer_partial_nb(
            rows, cols, info, dtype
        )
    ),
    njit(
        lambda rows, cols, info, dtype: -single_layer_partial_nb(
            rows, cols, info, dtype
        )
        + ad_double_layer_partial_nb(rows, cols, info, dtype)
    ),
]

# Full b:
np.random.seed(0)
b_full = np.random.rand(size_surf + size_int)

# Epsilons:
epsilons = [10 ** (-i) for i in range(1, 11)]

# Store result vectors:
dense_result = np.zeros(size_surf + size_int, dtype=np.complex128)
ACAPP_results = np.zeros((len(epsilons), size_surf + size_int), dtype=np.complex128)
ACAPP_DCC_results = np.zeros((len(epsilons), size_surf + size_int), dtype=np.complex128)
ACAPPPlus_results = np.zeros((len(epsilons), size_surf + size_int), dtype=np.complex128)
ACAPPPlus_DCC_results = np.zeros(
    (len(epsilons), size_surf + size_int), dtype=np.complex128
)

for index in range(len(trees)):
    if index % 2 == 0:
        b_slice = slice(None, size_surf)
    else:
        b_slice = slice(size_surf, None)
    if index // 2 == 0:
        result_slice = slice(None, size_surf)
    else:
        result_slice = slice(size_surf, None)

    np.random.seed(0)
    print(f"{index}) {names[index]}\n")
    os.makedirs(f"{directory}/{names[index]}", exist_ok=True)

    # Full block:
    print("Calculating matrix block...")
    set_parallel_chunksize(0)
    t0 = time()
    A = full_assemblers[index][0]()
    for i in range(1, len(full_assemblers[index])):
        A += full_assemblers[index][i]()
    tf = time()
    print(f"Obtained {names[index]} matrix!")
    print(f"Time (with compilation): {tf-t0}s")
    print("Shape A:\t", A.shape)
    print()

    # Random vector:
    print("Creating random vector...")
    b = b_full[b_slice]
    print("Shape b:\t", b.shape)
    t0 = time()
    result = A @ b
    tf = time()
    print(f"Time of matvec (Full matrix): {tf-t0} s")
    print()
    dense_result[result_slice] += result

    # Delete matrix to save RAM:
    del A

    # Tree and assembler:
    tree_3d = trees[index]
    numba_assembler = numba_assemblers[index]
    print("Shape Tree3D:\t", tree_3d.shape)
    print()

    print(f"[COMPRESSIONS {names[index]} block]")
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
            numba_assembler,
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
        ACAPP_results[i, result_slice] += aux_result3

        set_parallel_chunksize(
            1
        )  # Dynamic scheduling for compression # NOTE: 0 is faster for smaller examples
        t0 = time()
        tree_3d.add_compressed_matrix_numba(
            info,
            numba_assembler,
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
        ACAPP_DCC_results[i, result_slice] += aux_result4

        set_parallel_chunksize(
            1
        )  # Dynamic scheduling for compression # NOTE: 0 is faster for smaller examples
        t0 = time()
        tree_3d.add_compressed_matrix_numba(
            info,
            numba_assembler,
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
        ACAPPPlus_results[i, result_slice] += aux_result5

        set_parallel_chunksize(
            1
        )  # Dynamic scheduling for compression # NOTE: 0 is faster for smaller examples
        t0 = time()
        tree_3d.add_compressed_matrix_numba(
            info,
            numba_assembler,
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
        ACAPPPlus_DCC_results[i, result_slice] += aux_result6

        # ==================================================================

        # Save results:
        np.save(f"{directory}/{names[index]}/used_storages.npy", used_storages)
        np.save(f"{directory}/{names[index]}/types.npy", types)

        # Save vectors:
        np.save(f"{directory}/dense_result.npy", dense_result)
        np.save(f"{directory}/ACAPP_results.npy", ACAPP_results)
        np.save(f"{directory}/ACAPP_DCC_results.npy", ACAPP_DCC_results)
        np.save(f"{directory}/ACAPPPlus_results.npy", ACAPPPlus_results)
        np.save(f"{directory}/ACAPPPlus_DCC_results.npy", ACAPPPlus_DCC_results)

        # Results summary:
        print(f"Relative errors for epsilon: {formatted_epsilons[i]}")
        print("Relative error (numba assembly ACAPP):        ", errors1[-1])
        print("Relative error (numba assembly ACAPP_CCC):    ", errors2[-1])
        print("Relative error (numba assembly ACAPlusPP):    ", errors3[-1])
        print("Relative error (numba assembly ACAPlusPP_CCC):", errors4[-1])

        # Clear compression and continue:
        tree_3d.clear_compression()

    print(f"\n{'='*100}\n")
