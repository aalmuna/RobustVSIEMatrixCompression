import numpy as np
from numba import njit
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
import MyHM.structures as stt

from time import time

# Number of consecutive ends for the ACA algorithms (sustained convergence check):
import MyHM.numba.aca

MyHM.numba.aca.N_CONSECUTIVE_ENDS = 1  # NOTE: This value can be changed.
from MyHM.numba.aca import N_CONSECUTIVE_ENDS

print("N_CONSECUTIVE_ENDS:", N_CONSECUTIVE_ENDS)

# NOTE: The script uses the Multiprocessing library to build the Tree3D and compress the matrix.
# That is why we need to call it from inside __name__ == '__main__'.

if __name__ == "__main__":
    from numba import set_num_threads

    # set_num_threads(24) # Recommended to lower the number of threads if RAM is limited
    from numba import get_num_threads

    print("Numba number of threads:", get_num_threads())

    from numba import set_parallel_chunksize, threading_layer

    print("Numba threading layer:", threading_layer())
    set_parallel_chunksize(
        1
    )  # NOTE: Dynamic scheduling in prange (NOT chunksize = n_jobs / n_threads => static scheduling)

    directory = "Results"
    print("Results directory:", directory)

    def create_cube(n, length):
        """
        Create voxelized grid of a cube with n^3 voxels
        """
        voxel_size = length / n
        x_range = np.linspace(0 + voxel_size / 2, length - voxel_size / 2, n)
        y_range = np.linspace(0 + voxel_size / 2, length - voxel_size / 2, n)
        z_range = np.linspace(0 + voxel_size / 2, length - voxel_size / 2, n)

        x, y, z = np.meshgrid(x_range, y_range, z_range, indexing="ij")
        x_flat, y_flat, z_flat = x.ravel(), y.ravel(), z.ravel()
        coords = np.row_stack((x_flat, y_flat, z_flat))
        return coords

    def calc_frequency(voxel_size, voxels_per_wavelength, wavespeed):
        wavelength = voxel_size * voxels_per_wavelength
        frequency = wavespeed / wavelength
        return frequency

    def calc_vpw(voxel_size, frequency, wavespeed):
        wavelength = wavespeed / frequency
        voxels_per_wavelength = wavelength / voxel_size
        return voxels_per_wavelength

    sizes = []
    used_storages = []
    biggest_adm_leaf = []

    first_iter = True

    iterator = (2**i for i in range(2, 9))

    for i, n in enumerate(iterator, start=2):
        length = 0.01  # Cubo de 1 cm de lado
        voxel_size = length / n

        points = create_cube(n, length)
        density_skull = 1786.6798593650165
        densities = density_skull * np.ones(points.shape[1])  # Density like Skull slab
        wavespeed_skull = 2646.1372032940253
        speeds = wavespeed_skull * np.ones(points.shape[1])  # Wavespeed like Skull slab

        print(f"{i}) n = {n} (voxels per side) ============================")
        print("Points shape (total voxels):", points.shape)
        print(
            "Estimated full RAM usage:",
            (points.shape[1] * points.shape[1]) * 128 / 8 * 1e-9,
            "GB",
        )
        print()

        # Important formulas:
        # wavelength = wavespeed / frequency
        # voxel_size = length / n
        # voxels_per_wavelength = wavelength / voxel_size

        # NOTE: Choose which case to run:
        # ==========================================================================================
        # # Case 1: constant frequency, varying n and voxels_per_wavelength:
        # if first_iter:
        #     voxels_per_wavelength = 3
        #     frequency = calc_frequency(voxel_size, voxels_per_wavelength, wavespeed_skull)
        #     wavelength = wavespeed_skull / frequency
        #     first_iter = False
        # voxels_per_wavelength = calc_vpw(voxel_size, frequency, wavespeed_skull)
        # ==========================================================================================
        # Case 2: constant voxels_per_wavelength, varying n and frequency
        voxels_per_wavelength = 6
        frequency = calc_frequency(voxel_size, voxels_per_wavelength, wavespeed_skull)
        wavelength = wavespeed_skull / frequency
        # ==========================================================================================

        print("Voxel size:", voxel_size, "m")
        print("Frequency:", frequency, "Hz")
        print("Wavelength:", wavelength, "m")
        print("Voxels per wavelength:", voxels_per_wavelength)
        print()

        # Build VIE system:
        t0 = time()
        info, vox_size = build_system_VSIE(
            points, densities, speeds, frequency=frequency
        )
        print(f"Time of VSIE system's construction: {time()-t0} s")
        print()

        # Sizes:
        size_surf = np.int64(info.surf_grid.shape[0])
        size_int = np.int64(info.int_grid.shape[0])
        print("Size interior:", size_int)
        print("Size surface:", size_surf)
        print()

        # Vertices:
        vertices = info.int_grid
        print("Shape vertices:", vertices.shape)

        # Bbox:
        mins = np.min(vertices, axis=0)
        maxs = np.max(vertices, axis=0)
        bbox_space = np.array([mins - (vox_size / 2), maxs + (vox_size / 2)]).T
        print(f"Bbox space:\n{bbox_space}")

        # DOF indices:
        dof_indices = list(range(vertices.shape[0]))
        print("DOF indices:", len(dof_indices))

        # Octree:
        maximum_element_diameter = np.sqrt(3) * vox_size[0]
        octree = stt.Octree(
            vertices, dof_indices, bbox_space, maximum_element_diameter, stop_size=10
        )  # NOTE: This value can be changed
        ti = time()
        octree.generate_tree()
        tf = time()
        print(f"Generate Octree time: {tf-ti}")
        print("Deepest level octree:", octree.deepest_level)
        print("Check valid Octree:", octree.check_valid_tree())

        # Admisibility tree:
        tree_3d = stt.Tree3D(octree, octree)

        # NORMAL IMPLEMENTATION:
        # ================================================================
        # t0 = time()
        # # tree_3d.generate_adm_tree(show_progress=True)
        # tree_3d.generate_adm_tree_mp(n_processes=4) # NOTE: Number of parallel workers for multiprocessing
        # print(f"Generate Tree3D time: {time()-t0} s")
        # print("Deepest level Tree3D:", tree_3d.deepest_level)
        # print("Check valid Tree3D:", tree_3d.check_valid_tree())
        # print(f"Stats Tree3D:\n{tree_3d.stats}")
        # print()

        # # Compression:
        # print("Compression:")
        # print(f"Full system shape: {tree_3d.shape}")
        # numba_assembler = njit(lambda rows, cols, info, dtype: -single_layer_partial_nb(rows, cols, info, dtype) + ad_double_layer_partial_nb(rows, cols, info, dtype))
        # epsilon = 1e-1 # NOTE: Choose epsilon value (1e-1 or 1e-4)
        # print("Epsilon:", epsilon)
        # t0 = time()
        # # Compression version that not saves the result and only calculates the storage used:
        # tree_3d.add_compressed_matrix_numba_debug(info, numba_assembler, ACAPlusPP_CCC_numba, epsilon)
        # tf = time()
        # print(f"Time of compression (numba assembly ACAPlusPP_CCC): {tf-t0} s")

        # used_storage = tree_3d.calculate_compressed_matrix_storage()
        # biggest_value = 0
        # for leaf in tree_3d.adm_leaves:
        #     if leaf.stats["compression_storage"] > biggest_value:
        #         biggest_value = leaf.stats["compression_storage"]
        # ================================================================

        # IMPLEMENTATION BY CHUNKS:
        # ================================================================
        numba_assembler = njit(
            lambda rows, cols, info, dtype: -single_layer_partial_nb(
                rows, cols, info, dtype
            )
            + ad_double_layer_partial_nb(rows, cols, info, dtype)
        )
        epsilon = 1e-1  # NOTE: Choose epsilon value (1e-1 or 1e-4)
        print("Epsilon:", epsilon)
        numba_compressor = ACAPlusPP_CCC_numba
        n_chunks = 8  # NOTE: Number of chunks into which the entire workload is divided. Useful when RAM is limited.
        n_processes = 4  # NOTE: Number of parallel workers for multiprocessing
        used_storage, biggest_value = tree_3d.DEBUG_generate_tree_and_compress(
            n_chunks,
            info,
            numba_assembler,
            numba_compressor,
            epsilon,
            n_processes=n_processes,
        )
        print("Deepest level Tree3D:", tree_3d.deepest_level)
        print(f"Stats Tree3D:\n{tree_3d.stats}\n")
        # ================================================================

        print(
            f"Used storage by compression: {used_storage} fp units = {used_storage * 128/8 * 1e-9} GB"
        )
        print(
            f"Storage ratio:\n{used_storage * 128/8 * 1e-9} / {(size_int**2) * 128 / 8 * 1e-9} GB = {used_storage / (size_int**2) * 100} %"
        )
        print(
            f"Biggest storage in an adm leaf:\n{np.int64(biggest_value) * 128/8 * 1e-9} / {(size_int**2) * 128 / 8 * 1e-9} GB = {np.int64(biggest_value) / (size_int**2) * 100} %"
        )
        print()

        sizes.append(size_int)
        used_storages.append(used_storage)
        biggest_adm_leaf.append(biggest_value)

        np.save(f"{directory}/sizes.npy", sizes)
        np.save(f"{directory}/used_storages.npy", used_storages)
