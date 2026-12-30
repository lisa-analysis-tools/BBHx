Open TODOs
==========

Things in BBHx that are known and not finished. This is a list for developers.

Each entry says where it is, what is known, what would settle it, and since when it is open. When you
add a TODO to the code, add it here too, and name this page in the comment. When one is settled,
remove both. Last reviewed: 30 December 2026.

Physics and accuracy
--------------------

**The frequency-domain response exchanges the arms and counts the orbital delay twice.**
``BBHWaveformFD`` and ``LISATDIResponse`` do not give the channels of the time-domain response of lisatools.
There are two errors in ``cutils/Response.cu``, both since version 1.1.0, when the orbits came in:

- ``d_EvaluateGslr`` needs ``n1`` from spacecraft 2 to 3, ``n2`` from 3 to 1 and ``n3`` from 1 to 2. These are the links
  32, 13 and 21. It reads 12, 23 and 31. At low frequencies this only renumbers the spacecraft: X is what Z should be,
  Y is X, and Z is Y.
- The positions of the spacecraft have to be relative to the point ``p0`` whose delay goes into the phase. They are
  measured from the Sun, so the delay between the Sun and LISA is counted twice. The merger arrives too early or too
  late by that delay, which is up to 500 s and depends on the sky position. This is issue 27.

Measured in A and E with ``pyResponseTDI``, for four kinds of binaries from 1.5e5 to 6e6 solar masses, with equal arms and
with ``ESAOrbits``: the mismatch is of order one. With the best shift in time and phase it is 0.002 to 0.5. The SNR is wrong
by up to 6 per cent. With both corrections the mismatch is below 1e-4 for the lightest binary and below 1e-5 for the others.
A study that makes its data and its templates with this response is consistent with itself, except for what it
says about real positions on the sky.
*To settle it:* the correction is known, but it changes every result of these two classes, so the maintainer decides.
*Open since February 2024.*

**On a CPU, the heterodyned likelihood leaves out the last frequency bin.**
The loop of ``hdynLikelihood`` in ``cutils/Likelihood.cu`` ends at ``data_length - 1`` in the CPU version. The constants of the
bins are at the positions 1 to ``data_length - 1``, so the last bin is missing. The GPU version has it, and so has
``NewHeterodynedLikelihood``. It does not matter if the data go on beyond the ringdown. If they end inside the
signal, the log-likelihood gets a large offset and the information of that bin is lost. Measured with 1e6 and 5e5
solar masses and 128 points: nothing for data to 50 mHz, an offset of -0.24 for 20 mHz, and of -2e4 for 10 mHz, where
the bin has 2 per cent of the squared SNR (5 per cent for 3 mHz).
*To settle it:* let the loop end at ``data_length``. This changes results, so the maintainer decides.
*Open since December 2026.*

**When is a template too loud at the end of the buffer?**
``HeterodynedLikelihood.get_ll`` rejects a template if the last frequency of the outer buffer still adds
more than 0.001 to an inner product (``likelihood.py``). The number is a guess, and the largest sum that
can be lost beyond the buffer is not known.
*To settle it:* relate the threshold to the length of the buffer. *Open since June 2025.*

Checks of the input
-------------------

**Nothing checks** ``t_obs_start``, ``t_obs_end`` **and** ``out_buffer``.
A wrong time range gives a waveform that is zero (``BBHWaveformFD.__call__``). A buffer that is too small
is written beyond its end (``PhenomHMAmpPhase.run_wave``); ``LISATDIResponse`` does check its buffer.
*To settle it:* raise a ``ValueError`` in both places. *Open since 2021.*

**A final spin outside the table.**
The kernel for the PhenomD ringdown frequencies prints a line and leaves the frequency at zero
(``cutils/PhenomHMWaveform.cu``). The Python code looks for negative values only. The table covers all
spins, so this should not happen.
*To settle it:* return an error to Python in place of the line. *Open since May 2025.*

Code
----

**Can** ``bbhx.mbhphentax`` **go?**
lisatools has newer copies of these adapters in ``globalfit/stock/erebor/wrappers.py``. One old settings
file of lisatools still imports this module: ``global_fit_input/mbh_phentax_only_global_fit_settings.py``.
The order of the parameters in ``make_mbh_tdionfly_transform_container`` is not the one that
``MBHTDIonFlyWaveWrap`` expects.
*To settle it:* the maintainer decides. *Open since July 2026.*

**The signal heterodyne for stellar-mass binaries on a GPU.**
The kernels ``sobbh_signal_het_*`` have a GPU version that was never run, and no class of the package
uses them (``cutils/sobbh_tdi_on_the_fly.cu``).
*To settle it:* run them against the CPU version, or remove them. *Open since June 2026.*

**The direct likelihood on a GPU does one binary after the other.**
OpenMP over the streams caused errors (``direct_like`` in ``cutils/Likelihood.cu``).
*To settle it:* measure whether it matters. *Open since November 2021.*
