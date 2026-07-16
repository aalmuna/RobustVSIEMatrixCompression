import numpy as np
from MyHM.numba.VSIE.info_class import Info_VSIE


def points_to_3D(nx, ny, nz, bbox, vox_size, points, points_tol):
    # Sort the point in (x,y,z) order:
    indices = np.lexsort((points[2, :], points[1, :], points[0, :]))

    # Create 3D arrays and masks:
    space3D = np.empty((nx, ny, nz, 3), dtype=np.float64)
    mask_ones3D = np.zeros(
        (nx + 2, ny + 2, nz + 2), dtype=np.float64
    )  # Useful for finding the surface grid
    mask_to_3d = np.zeros((3, points.shape[1]), dtype=int)

    # Traverse all points and find their position on the 3D mesh:
    pos_index = 0
    x = np.linspace(bbox[0, 0] + vox_size[0] / 2, bbox[0, 1] - vox_size[0] / 2, nx)
    y = np.linspace(bbox[1, 0] + vox_size[1] / 2, bbox[1, 1] - vox_size[1] / 2, ny)
    z = np.linspace(bbox[2, 0] + vox_size[2] / 2, bbox[2, 1] - vox_size[2] / 2, nz)
    vec = np.empty(3, dtype=np.float64)
    for i in range(nx):
        vec[0] = x[i]
        for j in range(ny):
            vec[1] = y[j]
            for k in range(nz):
                vec[2] = z[k]
                if (
                    pos_index < points.shape[1]
                    and np.linalg.norm(vec - points[:, indices[pos_index]]) < points_tol
                ):
                    space3D[i, j, k] = points[:, indices[pos_index]]
                    mask_ones3D[i + 1, j + 1, k + 1] = 1
                    mask_to_3d[0, indices[pos_index]] = i
                    mask_to_3d[1, indices[pos_index]] = j
                    mask_to_3d[2, indices[pos_index]] = k
                    pos_index += 1
                else:
                    space3D[i, j, k] = vec

    assert (
        pos_index == points.shape[1]
    ), "Bad execution: not every point was found in the 3D space. Please try with another value of points_tol."
    return space3D, mask_ones3D, mask_to_3d


def data_grad(dom, dom_density, density_dx, density_dy, density_dz, ext_density):
    num_voxels = dom.shape[0]
    grad_alpha = np.zeros((num_voxels, 3), dtype=np.float64)
    grad_alpha[:, 0] = -ext_density * density_dx / (dom_density) ** 2
    grad_alpha[:, 1] = -ext_density * density_dy / (dom_density) ** 2
    grad_alpha[:, 2] = -ext_density * density_dz / (dom_density) ** 2

    return grad_alpha


def data_physical_functions(wavenumber, ext_density, dom_wave, dom_density, dom):
    alpha = ext_density / dom_density - 1
    beta = ext_density * dom_wave**2 / dom_density - wavenumber**2

    return alpha, beta


def build_system_VSIE(
    voxel_centers,
    densities,
    speeds,
    frequency=500e3,
    ext_density=1000,
    ext_wavespeed=1500,
    points_tol=1e-15,
):
    assert 3 in voxel_centers.shape, "No 3-dimensional shape of voxel_centers found."
    if voxel_centers.shape[0] != 3:
        voxel_centers = voxel_centers.T
    assert (
        voxel_centers.shape[1] == densities.shape[0]
        and densities.shape[0] == speeds.shape[0]
    ), "Received arrays are of different sizes."
    print("Points shape:", voxel_centers.shape)
    print("Frequency:", frequency)
    print("Exterior density:", ext_density)
    print("Exterior wavespeed:", ext_wavespeed)

    # Calculate size of voxel: (Voxels must be of same size)
    dx = np.min(
        np.abs(np.diff(voxel_centers[0, :]))[np.abs(np.diff(voxel_centers[0, :])) > 0]
    )
    dy = np.min(
        np.abs(np.diff(voxel_centers[1, :]))[np.abs(np.diff(voxel_centers[1, :])) > 0]
    )
    dz = np.min(
        np.abs(np.diff(voxel_centers[2, :]))[np.abs(np.diff(voxel_centers[2, :])) > 0]
    )
    vox_size = np.array([dx, dy, dz])
    print("Vox size:", vox_size)

    # Calculate bounding box of voxel_centers:
    mins = np.min(voxel_centers, axis=1)
    maxs = np.max(voxel_centers, axis=1)
    bbox = np.array([mins - (vox_size / 2), maxs + (vox_size / 2)]).T
    print("Bounding box:")
    print(bbox)

    # Get number of voxels in the bbox:
    # nx, ny, nz = np.ceil((bbox[:,1] - bbox[:,0]) / vox_size)
    nx, ny, nz = np.round((bbox[:, 1] - bbox[:, 0]) / vox_size)
    nx, ny, nz = int(nx), int(ny), int(nz)
    print(
        "(nx, ny, nz):",
        ((bbox[:, 1] - bbox[:, 0]) / vox_size)[0],
        ((bbox[:, 1] - bbox[:, 0]) / vox_size)[1],
        ((bbox[:, 1] - bbox[:, 0]) / vox_size)[2],
    )
    print(f"Voxels in each dimension: {nx} * {ny} * {nz} = {nx*ny*nz}")

    # Create 3D arrays and masks from data:
    space3D, mask_ones3D, mask_to_3d = points_to_3D(
        nx, ny, nz, bbox, vox_size, voxel_centers, points_tol
    )
    densities3D = np.zeros((nx, ny, nz), dtype=np.float64)
    densities3D[mask_to_3d[0], mask_to_3d[1], mask_to_3d[2]] = densities
    speeds3D = np.zeros((nx, ny, nz), dtype=np.float64)
    speeds3D[mask_to_3d[0], mask_to_3d[1], mask_to_3d[2]] = speeds

    # Identify borders of geometry:
    # Has value 0 if in that direction stays in the same space.
    # Has value 1 if that face contains the change from external space to internal space
    # Has value -1 if that face contains the change from internal space to external space
    diff0 = np.diff(mask_ones3D, axis=0)
    diff1 = np.diff(mask_ones3D, axis=1)
    diff2 = np.diff(mask_ones3D, axis=2)
    diff0_surf_left = (diff0 == 1)[:-1, 1:-1, 1:-1]
    diff0_surf_right = (diff0 == -1)[1:, 1:-1, 1:-1]
    diff1_surf_left = (diff1 == 1)[1:-1, :-1, 1:-1]
    diff1_surf_right = (diff1 == -1)[1:-1, 1:, 1:-1]
    diff2_surf_left = (diff2 == 1)[1:-1, 1:-1, :-1]
    diff2_surf_right = (diff2 == -1)[1:-1, 1:-1, 1:]

    # Define surface and interior mask:
    surface = (
        diff0_surf_left
        + diff0_surf_right
        + diff1_surf_left
        + diff1_surf_right
        + diff2_surf_left
        + diff2_surf_right
    )
    interior = densities3D != 0
    interior[surface] = False

    # Calculate gradients:
    gradients = []

    # - x gradients:
    A_padded = np.pad(densities3D, [(1, 1), (1, 1), (1, 1)], mode="constant")
    mask = np.logical_xor(densities3D != 0, A_padded[:-2, 1:-1, 1:-1] != 0)
    mask[
        mask.nonzero()[0][densities3D[mask] == 0],
        mask.nonzero()[1][densities3D[mask] == 0],
        mask.nonzero()[2][densities3D[mask] == 0],
    ] = False
    A_padded[:-2, 1:-1, 1:-1][mask] = densities3D[mask]
    mask = np.logical_xor(densities3D != 0, A_padded[2:, 1:-1, 1:-1] != 0)
    mask[
        mask.nonzero()[0][densities3D[mask] == 0],
        mask.nonzero()[1][densities3D[mask] == 0],
        mask.nonzero()[2][densities3D[mask] == 0],
    ] = False
    A_padded[2:, 1:-1, 1:-1][mask] = densities3D[mask]
    gradients.append(np.gradient(A_padded, dx, axis=0, edge_order=2)[1:-1, 1:-1, 1:-1])

    # - y gradients:
    A_padded = np.pad(densities3D, [(1, 1), (1, 1), (1, 1)], mode="constant")
    mask = np.logical_xor(densities3D != 0, A_padded[1:-1:, :-2, 1:-1] != 0)
    mask[
        mask.nonzero()[0][densities3D[mask] == 0],
        mask.nonzero()[1][densities3D[mask] == 0],
        mask.nonzero()[2][densities3D[mask] == 0],
    ] = False
    A_padded[1:-1:, :-2, 1:-1][mask] = densities3D[mask]
    mask = np.logical_xor(densities3D != 0, A_padded[1:-1:, 2:, 1:-1] != 0)
    mask[
        mask.nonzero()[0][densities3D[mask] == 0],
        mask.nonzero()[1][densities3D[mask] == 0],
        mask.nonzero()[2][densities3D[mask] == 0],
    ] = False
    A_padded[1:-1:, 2:, 1:-1][mask] = densities3D[mask]
    gradients.append(np.gradient(A_padded, dy, axis=1, edge_order=2)[1:-1, 1:-1, 1:-1])

    # - z gradients:
    A_padded = np.pad(densities3D, [(1, 1), (1, 1), (1, 1)], mode="constant")
    mask = np.logical_xor(densities3D != 0, A_padded[1:-1:, 1:-1, :-2] != 0)
    mask[
        mask.nonzero()[0][densities3D[mask] == 0],
        mask.nonzero()[1][densities3D[mask] == 0],
        mask.nonzero()[2][densities3D[mask] == 0],
    ] = False
    A_padded[1:-1:, 1:-1, :-2][mask] = densities3D[mask]
    mask = np.logical_xor(densities3D != 0, A_padded[1:-1:, 1:-1, 2:] != 0)
    mask[
        mask.nonzero()[0][densities3D[mask] == 0],
        mask.nonzero()[1][densities3D[mask] == 0],
        mask.nonzero()[2][densities3D[mask] == 0],
    ] = False
    A_padded[1:-1:, 1:-1, 2:][mask] = densities3D[mask]
    gradients.append(np.gradient(A_padded, dz, axis=2, edge_order=2)[1:-1, 1:-1, 1:-1])

    # gradients[i][(interior + surface)] # => gradients of the densities with i \in {x, y, z}
    # densities3D[(interior + surface)] # => densities in 3D
    # speeds3D[(interior + surface)] # => wavespeeds in 3D

    # Avoid division by 0:
    densities3D[~(interior + surface)] = 1
    speeds3D[~(interior + surface)] = 1

    # Some physical properties:
    lambda_ext = ext_wavespeed / frequency  # Exterior wavelength
    kappa = 2 * np.pi / lambda_ext  # Exterior wavenumber
    W = 2 * np.pi * frequency / speeds3D  # Interior wavenumber

    # Get VSIE important remaining variables:
    int_w = np.array([dx * dy * dz] * (interior.sum() + surface.sum()))
    int_grid = space3D[interior + surface]
    int_grad_alpha = data_grad(
        int_grid,
        densities3D[(interior + surface)],
        gradients[0][(interior + surface)],
        gradients[1][(interior + surface)],
        gradients[2][(interior + surface)],
        ext_density,
    )
    int_alpha3D, int_beta3D = data_physical_functions(
        kappa, ext_density, W, densities3D, int_grid
    )
    int_alpha, int_beta = (
        int_alpha3D[(interior + surface)],
        int_beta3D[(interior + surface)],
    )

    # Calculate surface arrays:
    normals = []
    surf_grid = []
    surf_w = []
    diff_alpha = []

    # diff0_surf_left
    normals.extend([np.array([-1.0, 0.0, 0.0]) for i in range(diff0_surf_left.sum())])
    surf_grid.extend(space3D[diff0_surf_left] + np.array([-dx / 2, 0, 0]))
    surf_w.extend([dy * dz for i in range(diff0_surf_left.sum())])
    diff_alpha.extend(int_alpha3D[diff0_surf_left])

    # diff0_surf_right
    normals.extend([np.array([1.0, 0.0, 0.0]) for i in range(diff0_surf_right.sum())])
    surf_grid.extend(space3D[diff0_surf_right] + np.array([dx / 2, 0, 0]))
    surf_w.extend([dy * dz for i in range(diff0_surf_right.sum())])
    diff_alpha.extend(int_alpha3D[diff0_surf_right])

    # diff1_surf_left
    normals.extend([np.array([0.0, -1.0, 0.0]) for i in range(diff1_surf_left.sum())])
    surf_grid.extend(space3D[diff1_surf_left] + np.array([0, -dy / 2, 0]))
    surf_w.extend([dx * dz for i in range(diff1_surf_left.sum())])
    diff_alpha.extend(int_alpha3D[diff1_surf_left])

    # diff1_surf_right
    normals.extend([np.array([0.0, 1.0, 0.0]) for i in range(diff1_surf_right.sum())])
    surf_grid.extend(space3D[diff1_surf_right] + np.array([0, dy / 2, 0]))
    surf_w.extend([dx * dz for i in range(diff1_surf_right.sum())])
    diff_alpha.extend(int_alpha3D[diff1_surf_right])

    # diff2_surf_left
    normals.extend([np.array([0.0, 0.0, -1.0]) for i in range(diff2_surf_left.sum())])
    surf_grid.extend(space3D[diff2_surf_left] + np.array([0, 0, -dz / 2]))
    surf_w.extend([dx * dy for i in range(diff2_surf_left.sum())])
    diff_alpha.extend(int_alpha3D[diff2_surf_left])

    # diff2_surf_right
    normals.extend([np.array([0.0, 0.0, 1.0]) for i in range(diff2_surf_right.sum())])
    surf_grid.extend(space3D[diff2_surf_right] + np.array([0, 0, dz / 2]))
    surf_w.extend([dx * dy for i in range(diff2_surf_right.sum())])
    diff_alpha.extend(int_alpha3D[diff2_surf_right])

    normals, surf_grid, surf_w, diff_alpha = (
        np.array(normals),
        np.array(surf_grid),
        np.array(surf_w),
        np.array(diff_alpha),
    )
    alpha_g = diff_alpha / 2

    # Return:
    info = Info_VSIE(
        ext_density,
        kappa,
        int_grid,
        surf_grid,
        int_alpha,
        int_beta,
        int_w,
        surf_w,
        normals,
        alpha_g,
        diff_alpha,
        int_grad_alpha,
    )

    return info, vox_size
