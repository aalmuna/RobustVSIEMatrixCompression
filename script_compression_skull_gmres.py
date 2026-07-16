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
    mass_matrix_sp,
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
from vsie.operators.potential import (
    single_layer_potential,
    double_layer_potential,
    ad_double_layer_potential,
)
from numba import njit
from scipy.sparse.linalg import gmres
from functools import partial
from time import time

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

MyHM.numba.aca.N_CONSECUTIVE_ENDS = 2  # NOTE: Change between 2 and 3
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

# ==== ASSEMBLY ====
for index in range(len(trees)):
    np.random.seed(0)
    print(f"{index}) {names[index]}\n")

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
    # Delete matrix to save RAM:
    del A

    # Tree and assembler:
    tree_3d = trees[index]
    numba_assembler = numba_assemblers[index]
    print("Shape Tree3D:\t", tree_3d.shape)
    print()

    # Compression:
    epsilon = 10 ** (-5)
    print("Epsilon:", epsilon)
    print("ACAPP+ CCC")
    total_storage_without_compression = (
        tree_3d.calculate_matrix_storage_without_compression()
    )
    set_parallel_chunksize(
        1
    )  # Dynamic scheduling for compression # NOTE: 0 is faster for smaller examples
    t0 = time()
    tree_3d.add_compressed_matrix_numba(
        info,
        numba_assembler,
        ACAPlusPP_CCC_numba,
        epsilon,
        show_progress=True,
        update_interval=10 * 60,
    )
    tf = time()
    print(f"Time of compression (numba assembly ACAPlusPP_CCC): {tf-t0} s")
    set_parallel_chunksize(0)
    print("Used storage:", tree_3d.calculate_compressed_matrix_storage())
    print(
        "Compression rate:",
        tree_3d.calculate_compressed_matrix_storage()
        / total_storage_without_compression
        * 100,
        "%",
    )
    print()

    print(f"\n{'='*100}\n")

# Assemble mass matrices:
mass_op_surf_sp = mass_matrix_sp(info.surf_grid, info.alpha_g)
mass_op_int_sp = mass_matrix_sp(info.int_grid, info.int_alpha)

# ==== BLOCKED OPERATOR ====
# Build blocked operator from trees and mass matrices:
print("\nBlocked operator...")
t0 = time()
blocked_tree = stt.BlockedTree(
    (size_surf, size_int), (size_surf, size_int), dtype=np.complex128
)
blocked_tree.add(mass_op_surf_sp, (0, 0), 1.0)
blocked_tree.add(tree_3d_surf_surf, (0, 0), 1.0)
blocked_tree.add(tree_3d_surf_int, (0, 1), 1.0)
blocked_tree.add(tree_3d_int_surf, (1, 0), 1.0)
blocked_tree.add(mass_op_int_sp, (1, 1), 1.0)
blocked_tree.add(tree_3d_int_int, (1, 1), 1.0)
linear_op = blocked_tree.linearoperator()
tf = time()
print(f"Blocked operator construction time: {tf-t0} s")

# ======================== GMRES ========================
# Right-hand side vector:
uinc_bowl = np.load("grids/Voxels data v2/Incident fields/bowl-surf_int_skullslab_moved.npy")
rhs_vector = uinc_bowl
print("\nIncident field:", "bowl_source(0,-1,0)")

# GMRES:
iteration_count = 0
residues = []


def counter(r):
    global iteration_count
    global residues
    iteration_count += 1
    residues.append(r)

    if iteration_count % 1000 == 0:
        print("GMRES current iteration:", iteration_count, "| r =", r)


print("\nStarting GMRES...")
print(f"- No preconditioner:")
t0 = time()
sol2, information = gmres(
    linear_op,
    rhs_vector,
    rtol=1e-5,
    callback=counter,
    callback_type="pr_norm",
    restart=2000,
    maxiter=100,
)
tf = time()
print(f"GMRES time: {tf-t0} s")
print("GMRES iterations:", iteration_count)
np.save(f"{directory}/sol_gmres.npy", sol2)

# ======================== TOTAL FIELD CALCULATION ========================
# Calculate total field:

# # NOTE: Load GMRES solution to skip the previous calculations.
# sol2 = np.load("Results/VSIE/skullslab/GMRES/sol_gmres.npy")


print("\nCalculating total field...")
t0 = time()

# SKULL SLAB V2 1-1280-720:
zlim = max(np.abs(np.min(points, axis=1)[2]), np.abs(np.max(points, axis=1)[2]))
xmin, xmax = 0, 0
ymin, ymax = -0.12, 0
zmin, zmax = -zlim * 1.1, zlim * 1.1
len_x, len_y, len_z = 1, 1280, 720
x_range = np.linspace(xmin, xmax, len_x)
y_range = np.linspace(ymin, ymax, len_y)
z_range = np.linspace(zmin, zmax, len_z)
x, y, z = np.meshgrid(x_range, y_range, z_range, indexing="ij")
x_flat = x.ravel()
y_flat = y.ravel()
z_flat = z.ravel()
coords = np.column_stack((x_flat, y_flat, z_flat))  # n x 3

from numba import njit, prange


@njit(parallel=True)
def total_density(coords, points, vox_size, densities, info):
    coords_densities = np.ones(len(coords), dtype=np.float64) * info.rho_0
    for index in prange(len(coords)):
        coord = coords[index]
        for i in range(points.shape[1]):
            if np.all(np.abs(coord - points[:, i]) < vox_size / 2):
                coords_densities[index] = densities[i]
                break
    return coords_densities


print("Obtaining incident field of total field...")
# SKULL SLAB V2:
incident_field = np.load(
    "grids/Voxels data v2/Incident fields/bowl-totalfield_skullslab_moved_1-1280-720.npy"
)
print("Obtained incident field!")
tf = time()
print(f"Checkpoint! Time: {tf-t0} s")

print("Calculating potentials of total field...")
sol_volume = sol2[size_surf:]
sol_surf = sol2[:size_surf]
sl_potential = single_layer_potential(
    coords,
    info.int_grid,
    info.int_w,
    sol_volume,
    info.int_alpha,
    info.int_beta,
    info.kappa,
)
print("Single layer done!")
tf = time()
print(f"Checkpoint! Time: {tf-t0} s")
dl_potential = double_layer_potential(
    coords,
    info.surf_grid,
    info.normals,
    info.surf_w,
    sol_surf,
    info.diff_alpha,
    info.kappa,
)
print("Double layer done!")
tf = time()
print(f"Checkpoint! Time: {tf-t0} s")
adl_potential = ad_double_layer_potential(
    coords, info.int_grid, info.int_w, sol_volume, info.int_grad_alpha, info.kappa
)
print("Adjoint double layer done!")
tf = time()
print(f"Checkpoint! Time: {tf-t0} s")

print("Calculating total_density_values...")
total_density_values = total_density(coords, points, vox_size, densities, info)
print("Total density done!")
tf = time()
print(f"Checkpoint! Time: {tf-t0} s")

total_field = incident_field + sl_potential - dl_potential - adl_potential
total_field = total_field * total_density_values / info.rho_0
total_field = total_field.reshape(x.shape)

tf = time()
print(f"Total field calculation time: {tf-t0} s")

print("Saving solution...")
np.save(f"{directory}/sol_total_field.npy", total_field)
print("Saved solution!")
