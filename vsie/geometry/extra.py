import numpy as np


def ellipsoid(a, b, c, wavelength, vox_per_wave):
    # Calculate desired vox_length:
    vox_length = wavelength / vox_per_wave

    # Calculate number of voxels in each axis:
    n_vox_x = int(np.ceil(2 * a / vox_length))
    n_vox_y = int(np.ceil(2 * b / vox_length))
    n_vox_z = int(np.ceil(2 * c / vox_length))
    if n_vox_x % 2 == 0:
        n_vox_x += 1
    if n_vox_y % 2 == 0:
        n_vox_y += 1
    if n_vox_z % 2 == 0:
        n_vox_z += 1

    # Meshgrid
    x = np.linspace(-a + 2 * a / (2 * n_vox_x), a - 2 * a / (2 * n_vox_x), num=n_vox_x)
    y = np.linspace(-b + 2 * b / (2 * n_vox_y), b - 2 * b / (2 * n_vox_y), num=n_vox_y)
    z = np.linspace(-c + 2 * c / (2 * n_vox_z), c - 2 * c / (2 * n_vox_z), num=n_vox_z)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    space = np.stack((X.ravel(), Y.ravel(), Z.ravel()), axis=1)
    vox_length_x = abs(x[1] - x[0])
    vox_length_y = abs(y[1] - y[0])
    vox_length_z = abs(z[1] - z[0])
    # print("Vox lengths:", vox_length_x, vox_length_y, vox_length_z)

    # Interior and exterior masks:
    idx_int = (
        space[:, 0] ** 2 / a**2 + space[:, 1] ** 2 / b**2 + space[:, 2] ** 2 / c**2 <= 1
    )
    idx_ext = (
        space[:, 0] ** 2 / a**2 + space[:, 1] ** 2 / b**2 + space[:, 2] ** 2 / c**2 > 1
    )

    return space, idx_int, idx_ext
