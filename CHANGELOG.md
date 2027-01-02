# Changelog

What changed for users of `bbhx`, newest first. Add a line under "Unreleased" in the pull request
that makes the change. Write what a user will notice, not how it was done. The number in brackets is
the pull request or issue. The names are those of the people outside the core team whose change it
is, as on GitHub.

## Unreleased: 2.0.0

### Before you upgrade

- **Did you use `BBHWaveformFD` or `LISATDIResponse` of version 1.1.0 or later?** The channels were
  wrong, and they are different now. The arms of LISA were exchanged, and the light travel time between
  the Sun and LISA was counted twice, so that the merger arrived up to 500 s too early or too late.
  Sky positions and arrival times from data of another code need a new analysis. The channels agree
  with the time-domain response of lisatools now. (#27)
- **Did you use `HeterodynedLikelihood` on a CPU, with data that end inside the signal?** The last
  frequency bin was missing. The log-likelihood had an offset, and lost the information in that bin.
- **Did you use `TDItag="XYZ"` with `tdi2=True`?** The result was TDI 1, without a message. It is TDI 2
  now. Check earlier results. This correction is in 1.2.6 as well. (#24, proposed by `nnrui`)
- **`phase_marginalize` is now `phase_maximize`,** in the likelihoods. That is what it does: it takes
  the best phase.
- **The cubic splines have moved:** `gpubackendtools.interpolate.CubicSplineInterpolant` replaces
  `bbhx.utils.interpolate`.
- **The constants come from `lisaconstants` 2.0.2.** Waveforms change in the last digits: the
  product of G and the mass of the Sun differs by 2 parts in a hundred million.
- **Upgrade the whole family together.** The compiled modules moved from Cython to nanobind.
  gpubackendtools, lisaanalysistools and GBGPU have to come from the same generation of releases.

### Added

- `bbhx.mbhtdionfly.MBHTDIonFly`: the TDI channels of a massive black hole binary in the time domain,
  from the modes of phentax. `call_batch` evaluates several binaries in one launch. (#30, `Majoburo`)
- `bbhx.sobbhtdionfly.SOBBHTDIonFly`: the same for stellar-mass black hole binaries, and
  `bbhx.sobbhcomps.SOBBHWDMComputations` for their likelihood in the wavelet domain. The notebooks
  `examples/sobbh_tutorial.ipynb` and `examples/mbh_tdionfly_tutorial.ipynb` show how.
- `HeterodynedLikelihood`: a buffer around the band of the reference (`outer_buffer`) for templates
  that reach a little further.
- Backends for CUDA 13.
- A backend for JAX, for stellar-mass black hole binaries: `SOBBHWDMComputations(..., force_backend="jax")`. It has
  the likelihood in the wavelet domain, and its gradient and second derivatives (`get_ll_grad_wdm`, `hessian_wdm`).
  `import bbhx` does not load JAX.
- If the installed lisatools has other C++ headers than those of the build, an error says so. It gave
  wrong numbers or a crash. (#40)
- `bbhx.get_first_backend(["cuda12x", "cpu"])` takes a list, and `bbhx.has_backend` answers for
  `"cuda"` and `"gpu"`.

### Changed

- A new README. The three tutorials are written anew: each says what you learn, how long it takes, and
  what to see in every figure. They need 2 GB of memory at most.
- The arrays that you pass stay as they are. If `m1 < m2`, the masses and spins used to be swapped in
  your own arrays.
- `import bbhx` prints nothing when CuPy is missing. Messages go to the loggers under `bbhx`.
- The closed-form waveform of stellar-mass binaries takes half the time on a CPU. Its phase, some ten
  million radians, can change by 1e-7.

### Removed

- `bbhx.mbhphentax`, two ways from the phentax waveforms to the TDI channels. Use
  `lisatools.sources.bbh.PhenomTHMTDIWaveform`, or `bbhx.mbhtdionfly.MBHTDIonFly`, which stays.
- `bbhx.utils.utility` and the exception classes for files and configurations in
  `bbhx.utils.exceptions`. Nothing used them.

### Fixed

- `bbhx.jax.sources.JaxSOBBHSource` counts the time from `t_ref`, as the C++ code does, and no longer needs a file that
  is not in the package.
- `mbh_sky_mode_transform` gives the modes of each binary in the right rows when it gets several
  binaries at once.
- The `citation` of each class works again. It raised a `NameError`.
- Heterodyned likelihoods no longer share their default keyword arguments. A change to
  `template_gen_kwargs` of one object changed the others. This correction is in 1.2.6 as well.
  (#18, reported by `mj-will`)
- `BBHWaveformFD` says clearly that `t_obs_start` and `t_obs_end` cannot be CuPy arrays. Also in
  1.2.6. (#26, reported by `NataliaKor`)
- `HeterodynedLikelihood` works with its default reference, and with `phase_maximize=True` a template
  outside the buffer is rejected.
- `HeterodynedLikelihood` takes data that start at a higher frequency than one step, for example at 0.1 mHz, and data
  that begin and end inside the signal. It stopped with an error about shapes, or a division by zero. Rounding of the
  frequencies could have the same effect.
- `HeterodynedLikelihood` rejects a template beyond the buffer only where the data go on. At the end of the data it
  could reject a template that only began a little earlier than the reference.
- `Likelihood` and `HeterodynedLikelihood` both take the noise as a noise matrix of lisatools or as an array with the
  spectral density. Each took only one of the two. An array with the inverse is refused.
- `HeterodynedLikelihood` without `sens_mat` warns that it takes the noise model `sangria`. It did so without a word.
- Errors say what to do when a likelihood gets its parameters or its noise in the wrong shape, when the frequencies
  are missing, and when the time of the merger is not in seconds.
- Errors of cuBLAS on a GPU raise in Python. They ended the program with the exit code of a success.
- 64-bit Windows: the CPU code compiles, and pointers have the right size. (#32, #33, `pandoranp`)
- The licence in the package information is GPLv3 or later, as in the `LICENSE` file. It said MIT.
  (#31, reported by `GarethCabournDavies`)

### Known issues

- The page "Open TODOs" of the documentation has the numbers, and what else is not settled.

## 1.2.3 and earlier

See the [tags](https://github.com/lisa-analysis-tools/BBHx/tags).
