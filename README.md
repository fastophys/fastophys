<h1 align="center">FastOphys</h1>

<p align="center">
  <em>GPU-accelerated analysis of calcium, voltage and glutamate imaging, from raw movie to curated signals.</em>
</p>

<p align="center">
  <a href="#installation"><strong>Installation</strong></a> ·
  <a href="cli_usage.md"><strong>Command line</strong></a> ·
  <a href="notebooks"><strong>Notebooks</strong></a> ·
  <a href="#data-formats"><strong>Data formats</strong></a> ·
  <a href="#paper"><strong>Paper</strong></a>
</p>

<p align="center">
  <img alt="Python 3.11 to 3.13" src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-CUDA-ee4c2c">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/github/license/fastophys/fastophys"></a>
  <a href="https://www.biorxiv.org/content/10.1101/2023.09.14.557777v1"><img alt="bioRxiv" src="https://img.shields.io/badge/bioRxiv-2023.09.14.557777-b31b1b"></a>
</p>

<p align="center">
  <img src="docs/images/viewer_demixing.gif" width="100%" alt="The fastophys viewer: select, merge and delete signals, draw an ROI and re-demix in place">
</p>

| | |
|---|---|
| **Motion correction** | rigid and piecewise-rigid registration on the GPU |
| **Compression and denoising** | blockwise randomized SVD with a self-supervised temporal denoiser |
| **Signal demixing** | multipass detection and demixing of overlapping signals |
| **Visualization** | raw, denoised and residual movies side by side; merge, delete, draw ROIs and re-demix in place |

```bash
uv pip install git+https://github.com/fastophys/fastophys.git@main
fastophys run --pipeline two-photon-calcium --help
fastophys view RESULTS.hdf5
```

## Installation
 
Tests are run against Python 3.12 and 3.13, on Linux and Windows using `pip` and `miniforge3`.

### Download the repository

Until the package is published to PyPI, you have a few options to download the software:
1. `git clone` (recommended)
2. Download directly from [GitHub (code -> Download ZIP)](https://github.com/fastophys/fastophys)
3. Install directly from a branch (see [Skip the cloning step](https://github.com/fastophys/fastophys#skip-the-cloning-step))

```bash
git clone https://github.com/fastophys/fastophys.git
cd fastophys
```

### pip

Virtual environments are outside the scope of this README, but in general we recommend:
- [UV](https://docs.astral.sh/uv/) (strongly recommended, prepend `uv` to all `pip` commands)
```bash
uv pip install .
```
- [venv](https://docs.python.org/3/library/venv.html#creating-virtual-environments)
```bash
pip install .
```

### miniforge3

The only tested and supported flavor of `anaconda` is [miniforge3](https://github.com/conda-forge/miniforge?tab=readme-ov-file#requirements-and-installers):

```bash
conda create -n fastophys -c conda-forge python=3.12
pip install .
```

### Skip the cloning step

If your environment is already set up, you can skip the cloning step and install directly from a branch of the repository:

```bash
# with standard venvs 
$ pip install git+https://github.com/fastophys/fastophys.git@main
# or with UV
$ uv pip install git+https://github.com/fastophys/fastophys.git@main

Installed 1 package in 0.63ms
 - fastophys==0.1.0 
 + fastophys==0.1.0 
```

## GPU Dependencies

The default installation of PyTorch will not have cuda enabled.
To get the cuda-enabled PyTorch installation

Find which Cuda version you're using (e.g. cuda_12.6)

```bash
nvcc --version
% or
nvidia-smi
```

Windows should have `nvcc` available in the command prompt if you have installed the CUDA toolkit.

If not, you can find it in the CUDA installation directory:

- Windows:`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin`
- Linux/Unix: `/usr/local/cuda/bin/nvcc`

```bash
$ nvcc --version
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2024 NVIDIA Corporation
Built on Thu_Sep_12_02:55:00_Pacific_Daylight_Time_2024
Cuda compilation tools, release 12.6, V12.6.77
Build cuda_12.6.r12.6/compiler.34841621_0
```

Install the version of PyTorch that matches your cuda and operating system [on the PyTorch Getting Started](https://pytorch.org/get-started/locally/).

## API
See the notebooks folder for demos on how to use the motion correction, compression, and demixing APIs.

## Data Formats
Support currently provided for 
- multipage .tiff files 
- hdf5 files. 

Support for other formats can be easily added by defining a data loader class that implements LazyDataLoader. 

## Paper

If you use this method, please cite the accompanying [paper](https://www.biorxiv.org/content/10.1101/2023.09.14.557777v1)

> _maskNMF: A denoise-sparsen-detect approach for extracting neural signals from dense imaging data_. (2023). A. Pasarkar\*, I. Kinsella, P. Zhou, M. Wu, D. Pan, J.L. Fan, Z. Wang, L. Abdeladim, D.S. Peterka, H. Adesnik, N. Ji, L. Paninski.
