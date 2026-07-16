"""
Functions to graph the solution
"""

import numpy as _np
from scipy.interpolate import griddata
from matplotlib import pyplot as _plt


def array_to_imshow(array_in):
    """
    Gives array in correct configuration to plot.
    """
    return _np.flipud(array_in.T)


def create_slice(
    domain,
    sol,
    plane="xy",
    value_slice=None,
    interpolate=True,
    plot_info=[],
    interactive=False,
):
    """
    Finds a slice of the solution.

    Parameters
    -----------
    domain: np.ndarray
        The domain of the solution.
        The shape is Nx3, with N the number of voxels in the domain. (LxMxNx3) voxel centers in a 3-dimensional grid
    sol: np.ndarray
        The solution of the problem.
        The shape is Nx3, with N the number of voxels in the domain. (LxMxN) solution in the same 3-dimensional grid as the voxel centers (0 outside the domain of interest)
    plane: str
        The plane in which we want to plot the solution.
        Accepted values are 'xy', 'xz', 'yz'.
        Default is 'xy'.
    value_slice: float
        The value at which the extra variable is evaluated.
        It must be inside the domain.
        Default is 0. None (which takes the first possible plane)
    interpolate: bool
        It determines to use interpolation in the solution.
    """

    # We get the solicited slice.
    # N = domain.shape[0]
    # n = round(N**(1/3))
    # domain = domain.reshape((n,n,n,3))
    # sol = sol.reshape((n,n,n))
    if plane == "xy":
        points = domain[0, 0, :, 2]
        xmin, xmax = domain[0, 0, 0, 0], domain[-1, 0, 0, 0]
        ymin, ymax = domain[0, 0, 0, 1], domain[0, -1, 0, 1]
        dom_slice = domain[:, :, 0]
        ind = (0, 1)
    elif plane == "xz":
        points = domain[0, :, 0, 1]
        xmin, xmax = domain[0, 0, 0, 0], domain[-1, 0, 0, 0]
        ymin, ymax = domain[0, 0, 0, 2], domain[0, 0, -1, 2]
        dom_slice = domain[:, 0, :]
        ind = (0, 2)
    else:
        points = domain[:, 0, 0, 0]
        xmin, xmax = domain[0, 0, 0, 1], domain[0, -1, 0, 1]
        ymin, ymax = domain[0, 0, 0, 2], domain[0, 0, -1, 2]
        dom_slice = domain[0, :, :]
        ind = (1, 2)

    if value_slice is None:
        value_slice = points[0]

    # dom_slice = dom_slice.reshape((n**2, 3))
    dom_slice = dom_slice.reshape((-1, 3))
    x1, x2 = dom_slice[:, ind[0]], dom_slice[:, ind[1]]

    i = 0
    while points[i] < value_slice:
        i += 1

    if abs(points[i] - value_slice) < 1e-3:
        slice = _idx_sol(sol, i, plane)
    else:  # Linear interpolation
        up_slice = _idx_sol(sol, i, plane)
        dw_slice = _idx_sol(sol, i - 1, plane)
        m = (up_slice - dw_slice) / (points[i] - points[i - 1])
        slice = m * (value_slice - points[i - 1]) + dw_slice

    # Interpolate slice
    if interpolate:
        # values = slice.reshape(n**2)
        values = slice.reshape(-1)
        grid_x, grid_y = _np.mgrid[xmin:xmax:200j, ymin:ymax:200j]
        slice = griddata((x1, x2), values, (grid_x, grid_y), method="cubic")

    else:
        # grid_x = x1.reshape((n,n))
        # grid_y = x2.reshape((n,n))
        grid_x = x1.reshape((domain.shape[ind[0]], domain.shape[ind[1]]))
        grid_y = x2.reshape((domain.shape[ind[0]], domain.shape[ind[1]]))

    # Plot
    if plot_info:
        extent = [xmin, xmax, ymin, ymax]
        fig, ims = plot_slice(grid_x, grid_y, slice, plot_info, interpolate, extent)
        if interactive:
            from ipywidgets import interact, SelectionSlider

            def update(value_slice=value_slice):
                slice = create_slice(
                    domain,
                    sol,
                    plane=plane,
                    value_slice=value_slice,
                    interpolate=interpolate,
                )
                for i, (title, fun, clims, cpm, artists, labels) in enumerate(
                    plot_info[:-1]
                ):
                    if interpolate:
                        plot_me = fun(array_to_imshow(slice))
                        ims[i].set_data(plot_me)
                    else:
                        ims[i].set_array(fun(slice))
                fig.canvas.draw_idle()

            # interact(update, value_slice=points);
            interact(
                update,
                value_slice=SelectionSlider(
                    options=points, value=value_slice, description="value_slice:"
                ),
            )

    return slice


def create_slice_orig(
    domain, sol, plane="xy", value_slice=None, interpolate=True, plot_info=[]
):
    """
    Finds a slice of the solution.

    Parameters
    -----------
    domain: np.ndarray
        The domain of the solution.
        The shape is Nx3, with N the number of voxels in the domain.
    sol: np.ndarray
        The solution of the problem.
        The shape is Nx3, with N the number of voxels in the domain.
    plane: str
        The plane in which we want to plot the solution.
        Accepted values are 'xy', 'xz', 'yz'.
        Default is 'xy'.
    value_slice: float
        The value at which the extra variable is evaluated.
        It must be inside the domain.
        Default is 0.
    interpolate: bool
        It determines to use interpolation in the solution.
    """

    # We get the solicited slice.
    N = domain.shape[0]
    n = round(N ** (1 / 3))
    domain = domain.reshape((n, n, n, 3))
    sol = sol.reshape((n, n, n))
    if plane == "xy":
        points = domain[0, 0, :, 2]
        xmin, xmax = domain[0, 0, 0, 0], domain[-1, 0, 0, 0]
        ymin, ymax = domain[0, 0, 0, 1], domain[0, -1, 0, 1]
        dom_slice = domain[:, :, 0]
        ind = (0, 1)
    elif plane == "xz":
        points = domain[0, :, 0, 1]
        xmin, xmax = domain[0, 0, 0, 0], domain[-1, 0, 0, 0]
        ymin, ymax = domain[0, 0, 0, 2], domain[0, 0, -1, 2]
        dom_slice = domain[:, 0, :]
        ind = (0, 2)
    else:
        points = domain[:, 0, 0, 0]
        xmin, xmax = domain[0, 0, 0, 1], domain[0, -1, 0, 1]
        ymin, ymax = domain[0, 0, 0, 2], domain[0, 0, -1, 2]
        dom_slice = domain[0, :, :]
        ind = (1, 2)

    if value_slice is None:
        value_slice = points[0]

    dom_slice = dom_slice.reshape((n**2, 3))
    x1, x2 = dom_slice[:, ind[0]], dom_slice[:, ind[1]]

    i = 0
    while points[i] < value_slice:
        i += 1

    if abs(points[i] - value_slice) < 1e-3:
        slice = _idx_sol(sol, i, plane)
    else:  # Linear interpolation
        up_slice = _idx_sol(sol, i, plane)
        dw_slice = _idx_sol(sol, i - 1, plane)
        m = (up_slice - dw_slice) / (points[i] - points[i - 1])
        slice = m * (value_slice - points[i - 1]) + dw_slice

    # Interpolate slice
    if interpolate:
        values = slice.reshape(n**2)
        grid_x, grid_y = _np.mgrid[xmin:xmax:200j, ymin:ymax:200j]
        slice = griddata((x1, x2), values, (grid_x, grid_y), method="cubic")

    else:
        grid_x = x1.reshape((n, n))
        grid_y = x2.reshape((n, n))

    # Plot
    if plot_info:
        extent = [xmin, xmax, ymin, ymax]
        fig, ims = plot_slice(grid_x, grid_y, slice, plot_info, interpolate, extent)

    return slice


def _idx_sol(array, idx, plane):
    if plane == "xy":
        points = array[:, :, idx]
    elif plane == "xz":
        points = array[:, idx, :]
    else:
        points = array[idx, :, :]
    return points


def plot_slice(X, Y, slice, plot_info, interpolated, extent):
    info_plot = plot_info[:-1]
    # axs = (_plt.figure(figsize=plot_info[-1]).subplots(nrows=1, ncols=len(info_plot)))
    fig, axs = _plt.subplots(1, len(info_plot), figsize=plot_info[-1])
    ims = []

    for i, (title, fun, clims, cpm, artists, labels) in enumerate(info_plot):
        axs[i].set_title(title)
        if interpolated:
            plot_me = fun(array_to_imshow(slice))
            im = axs[i].imshow(
                plot_me,
                cmap=cpm,
                extent=extent,
                clim=clims,
                #    interpolation='nearest',
            )
        else:
            im = axs[i].pcolormesh(
                X,
                Y,
                fun(slice),
                cmap=cpm,
                # shading='gouraud',
                clim=clims,
            )
        ims.append(im)
        for artist in artists:
            axs[i].add_artist(artist)
        axs[i].set_xlabel(labels[0])
        axs[i].set_ylabel(labels[1])
        # axs[i].axis('equal')

        label_colorbar = None
        if len(labels) > 2:
            label_colorbar = labels[2]
        axs[i].figure.colorbar(im, ax=axs[i], label=label_colorbar)
    fig.tight_layout()

    return fig, ims


def refine_mesh(new_mesh, old_mesh, sol):
    """
    Function that extends the solutions to a finer mesh. Used to compare solutions.
    Parameters
    ----------
    new_mesh: np.ndarray
        Refined mesh.
    old_mesh: np.ndarray
        Original mesh.
    sol: np.ndarray
        Solution obtained in the original mesh.

    Returns
    ----------
    ext_sol: np.ndarray
        Solution extended to the new mesh.
    """

    N_old = old_mesh.shape[0]
    N = new_mesh.shape[0]
    dx = abs(old_mesh[0][1] - old_mesh[1][1])

    ext_sol = _np.zeros((N), dtype=_np.complex128)

    for i in range(N_old):
        for j in range(N):
            abs_x = abs(old_mesh[i][0] - new_mesh[j][0])
            abs_y = abs(old_mesh[i][1] - new_mesh[j][1])
            if abs_x <= dx and abs_y <= dx:
                ext_sol[j] = sol[i]

    return ext_sol
