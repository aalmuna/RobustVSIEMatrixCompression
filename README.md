# Robust Hierarchical Matrix Compression of Acoustic Volume and Boundary Integral Operators

---

## Overview

This repository provides Python code for hierarchical matrix compression of integral operators in acoustic wave propagation. These operators can be surface-based, using the Boundary Element Method (BEM), or volumetric, using the Volume-Surface Integral Equations (VSIE) method. The compression algorithm is based on Adaptive Cross Approximations (ACA). The compression methodology is parallelised and accelerated using the Numba library.

The compression results were validated against dense matrix counterparts calculated using the bempp-cl library ([github.com/bempp/bempp-cl](https://github.com/bempp/bempp-cl)) and a VSIE library ([github.com/daniloaballayf/BenchmarkingVSIEAcoustics](https://github.com/daniloaballayf/BenchmarkingVSIEAcoustics)).

This repository accompanies the manuscript "*Robust Hierarchical Matrix Compression of Acoustic Volume and Boundary Integral Operators*". A preprint can be found on arXiv.

---

## Installation

The repository requires a standard Python installation with the following libraries:

    numpy
    bempp-cl == 0.4.2
    numba
    scipy
    tqdm
    matplotlib
    pandas
    plotly
    seaborn
    notebook
    ipywidgets
    trimesh
    numba-progress
    rtree

It is recommended to set up a separate Anaconda environment for the experiments that require the `bempp-cl` library, as it depends on specific library versions.
Both environments can be set up with `conda`, using the `conda-forge` and `conda-pypi` channels, as follows:
```bash
# VSIE:
conda create -n hmat-vsie numpy numba scipy tqdm matplotlib pandas plotly seaborn notebook ipywidgets trimesh numba-progress rtree
conda activate hmat-vsie

# Bempp-cl:
conda create -n hmat-bempp bempp-cl numpy numba scipy tqdm matplotlib pandas plotly seaborn notebook ipywidgets trimesh numba-progress rtree gmsh
conda activate hmat-bempp
```
Alternatively, `bempp-cl` can also be installed using `pip` (`pip install bempp-cl`) in the `hmat-bempp` environment.

---

## Usage

The library's main code is located in the ```MyHM``` folder, which contains the compression structures, algorithms, and kernels.
The ```vsie``` folder contains the code from the [github.com/daniloaballayf/BenchmarkingVSIEAcoustics](https://github.com/daniloaballayf/BenchmarkingVSIEAcoustics) repository, with minor modifications. It is used to compute the dense matrices associated with VSIE. 
The ```grids``` folder contains surface and volumetric grids used in experiments.
The Python scripts ```script_xxx.py``` compute the compression results for the various integral operators and grids.
Due to the high RAM requirements for some experiments, we recommend executing them on a powerful compute node or adjust the parameters.
For ease of use, precomputed outputs are provided in the ```Results``` folder and can be plotted with the notebooks ```plot_xxx.ipynb```.

---

## Acknowledgements

- This work was financially supported by the Agencia Nacional de Investigación y Desarrollo (ANID), Chile, through FONDECYT 1230642 and DOCTORADO BECAS CHILE 72250237.
- Compute resources were provided by the Pontificia Universidad Católica de Chile.
- The numerical kernels used for the compression of BEM and VSIE operators are based on the libraries [github.com/bempp/bempp-cl](https://github.com/bempp/bempp-cl) and [github.com/daniloaballayf/BenchmarkingVSIEAcoustics](https://github.com/daniloaballayf/BenchmarkingVSIEAcoustics), respectively.
- The skull experiments were carried out using the same methodology as described in [doi.org/10.1016/j.ultras.2026.107954](https://doi.org/10.1016/j.ultras.2026.107954).

---

## Authors

- Alberto Almuna-Morales ([@aalmuna](https://github.com/aalmuna))
- Elwin van 't Wout ([@evantwout](https://github.com/evantwout))

---
