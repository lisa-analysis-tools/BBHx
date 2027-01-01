# BBHx

[![Documentation](https://img.shields.io/badge/docs-bbhx-brightgreen)](https://lisa-analysis-tools.github.io/BBHx/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.5730687.svg)](https://doi.org/10.5281/zenodo.5730687)

`bbhx` computes what LISA, the space-based gravitational-wave detector, measures from pairs of black holes: *massive*
ones from the centres of galaxies, and *stellar-mass* ones like those that LIGO and Virgo see. It has the waveforms,
the response of the detector, and fast likelihoods for measuring the parameters. It runs on a CPU and on NVIDIA GPUs.

```python
import numpy as np
from bbhx.waveformbuild import BBHWaveformFD
from lisatools.detector import EqualArmlengthOrbits
from lisatools.sensitivity import get_sensitivity

orbits = EqualArmlengthOrbits(force_backend="cpu")
wave_gen = BBHWaveformFD(response_kwargs=dict(orbits=orbits), force_backend="cpu")
f = np.logspace(-4, -1.4, 5000)  # Hz
# two masses (Sun), two spins, distance (m), phase, 0, inclination,
# ecliptic longitude and latitude, polarisation, time of the merger (s)
binary = (1e6, 5e5, 0.2, 0.4, 5.6e26, 0.0, 0.0, 1.0, 0.6, 0.8, 0.5, 1.6e7)
A, E, T = wave_gen(*binary, freqs=f, length=1024, fill=True)[0]
noise = get_sensitivity(f, sens_fn="A1TDISens", stochastic_params=(3.15e7,))  # one year
snr = np.sqrt(4 * np.trapezoid((abs(A) ** 2 + abs(E) ** 2) / noise, f))
print(f"signal-to-noise ratio: {snr:.0f}")
```

This prints 2938, and needs 1 GB of memory.

**Did you use `BBHWaveformFD` or `LISATDIResponse` of a version from 1.1.0 to 1.2.5?** Their response of LISA was
wrong: the arms were exchanged, and the light travel time between the Sun and LISA was counted twice. Results from data
of another code need a new analysis. Here it is corrected: see the
[changelog](https://github.com/lisa-analysis-tools/BBHx/blob/dev/CHANGELOG.md).

## The packages

`bbhx` is one of a family for the analysis of data from LISA. Most people install
`lisaanalysistools` with a few extras and get the others with it.

| Package | Import | What it is for | Install it yourself? |
|---|---|---|---|
| [lisaanalysistools](https://lisa-analysis-tools.github.io/lisa-analysis-tools/) | `lisatools` | detector, noise, signals, likelihoods, global fit | **yes** |
| [gbgpu](https://lisa-analysis-tools.github.io/GBGPU/) | `gbgpu` | waveforms of galactic binaries | comes with the extra `gb` |
| **bbhx** (this one) | `bbhx` | waveforms of black hole binaries | comes with the extra `mbhb` |
| [eryn](https://lisa-analysis-tools.github.io/Eryn/) | `eryn` | the sampler: tempering, changing numbers of sources | comes along. Useful on its own, also outside LISA |
| [gpubackendtools](https://lisa-analysis-tools.github.io/GPUBackendTools/) | `gpubackendtools` | the CPU and GPU code that all of them share | comes along |
| [FastEMRIWaveforms](https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms) | `few` | waveforms of extreme mass-ratio inspirals; a separate project | only for EMRIs |
| [LATW](https://github.com/lisa-analysis-tools/LATW) | | the tutorials, as notebooks | to work through them |

## Install

Version 2.0, which this page describes, is not on PyPI yet. Until then, install the whole family from source, on Linux
or macOS, in a new folder. You need [conda](https://conda-forge.org/download/):

```sh
conda create -n lisatools -c conda-forge --override-channels \
    python=3.12 cxx-compiler fortran-compiler cmake ninja pkgconfig \
    conda-forge/label/lapack_rc::liblapacke
conda activate lisatools
git clone -b dev https://github.com/lisa-analysis-tools/lisa-analysis-tools.git LISAanalysistools
bash LISAanalysistools/install.sh
```

This takes some minutes. [Install](https://lisa-analysis-tools.github.io/lisa-analysis-tools/start/install.html) in the
documentation of `lisatools` has the rest: Windows, Macs with an Intel processor, small laptops, and the coming beta for
pip and uv. `pip install bbhx` gives you version 1.2.3, which has the wrong response.

Waveforms in the time domain (`bbhx.mbhtdionfly`) need the package [phentax](https://github.com/asantini29/phentax).
`install.sh` installs it. It is not on PyPI: `pip install git+https://github.com/asantini29/phentax.git`.

**On a GPU** from NVIDIA, on Linux, `install.sh` compiles the code for it when it finds the compiler `nvcc`. You also
need CuPy for your version of CUDA, for example `pip install cupy-cuda12x`. Then ask for it with
`force_backend="cuda12x"` or `"cuda13x"` where the examples have `"cpu"`. If something is missing, this says what:

<!-- not run: needs a GPU -->
```python
import bbhx

bbhx.get_backend("cuda12x")
```

## Learn

- [First tutorial](https://github.com/lisa-analysis-tools/BBHx/blob/dev/examples/bbhx_tutorial.ipynb): a massive black
  hole binary as a function of frequency, its likelihood, and the coordinates of LISA.
- [In the time domain](https://github.com/lisa-analysis-tools/BBHx/blob/dev/examples/mbh_tdionfly_tutorial.ipynb), with
  arms that change their length.
- [Stellar-mass binaries](https://github.com/lisa-analysis-tools/BBHx/blob/dev/examples/sobbh_tutorial.ipynb) and their
  fast likelihood.
- [Documentation](https://lisa-analysis-tools.github.io/BBHx/): all classes and functions. Read the page "Conventions"
  before you compare with another code.
- [Tutorials of the family](https://github.com/lisa-analysis-tools/LATW/tree/dev/tutorials): the workshop notebooks.

## Get help, and help

Questions, bugs and ideas: open an [issue](https://github.com/lisa-analysis-tools/BBHx/issues).
If you want to change something, read
[CONTRIBUTING.md](https://github.com/lisa-analysis-tools/BBHx/blob/dev/CONTRIBUTING.md). Pull requests go to the branch
`dev`.

## Cite

Please cite the software on [Zenodo](https://doi.org/10.5281/zenodo.5730687),
[Katz et al. 2020](https://arxiv.org/abs/2005.01827), [Katz 2021](https://arxiv.org/abs/2111.01064), and the papers
behind the waveform and the response that you use. Every class lists its papers as BibTeX: `print(wave_gen.citation)`.

## Change the code

`install.sh` puts the package next to the others, in the folder `BBHx`, and installs a link to it. A change in a
Python file is active the next time you start Python. After a change in a C++ or CUDA file, compile the package again,
in its folder:

```sh
export PIP_CONSTRAINT="path/to/LISAanalysistools/constraints/sprint.txt"
pip install --no-build-isolation -e . \
    --config-settings=cmake.define.GBT_LAPACKE_DETECT_WITH=PKGCONFIG
```

The constraint file keeps `nanobind` at one version in all packages. Further options go in the same way, each with
`--config-settings=cmake.define.NAME=VALUE`:

| Option | Meaning |
|---|---|
| `BBHX_WITH_GPU` | `AUTO` (default) compiles the code for the GPU if the CUDA compiler `nvcc` is there; `ON`, `OFF`; `ONLY` leaves out the CPU |
| `BBHX_CUDA_ARCH` | the kinds of GPU, default `70;75;80;86;90` |
| `GBT_LAPACKE_DETECT_WITH` | how to find the library LAPACKE: `AUTO`, `PKGCONFIG`, `CMAKE`, or `DISABLE` |
| `GBT_LAPACKE_FETCH` | `ON` or `AUTO`: download and compile LAPACKE if it is not found |

The tests are in `tests/`: `python -m unittest discover`. Those for a GPU are skipped without one. The documentation is
in `docs/source/`. To build it, install `pandoc`, then:

```sh
pip install -e '.[doc]' --no-build-isolation
sphinx-build -M html docs/source docs/build --define nbsphinx_execute=never
```

## Contributors

Michael Katz, Christian Chapman-Bird, and [others](https://github.com/lisa-analysis-tools/BBHx/graphs/contributors).
Large parts of the fast response come from Sylvain Marsat.

This research was supported by the National Science Foundation under grant DGE-0948017 and the Chateaubriand Fellowship
from the Office for Science & Technology of the Embassy of France in the United States. It was also supported in part
through the computational resources and staff contributions provided for the Quest/Grail high performance computing
facility at Northwestern University.

## License

GNU General Public License, version 3 or later, see
[LICENSE](https://github.com/lisa-analysis-tools/BBHx/blob/dev/LICENSE). The other packages of the family have the
Apache License 2.0.
