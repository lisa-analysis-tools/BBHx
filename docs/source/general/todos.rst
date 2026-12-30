Open TODOs
==========

Things in BBHx that are known and not finished. This is a list for developers.

Each entry says where it is, what is known, what would settle it, and since when it is open. When you
add a TODO to the code, add it here too, and name this page in the comment. When one is settled,
remove both. Last reviewed: 30 December 2026.

Physics and accuracy
--------------------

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

**Merge** ``bbhx.mbhphentax`` **with the merger waveforms of lisatools.**
The module stays for now. It offers two ways from phentax to the TDI channels without a global fit: *direct*
(the two polarisations on a uniform grid, then the response) and *on the fly* (amplitude and phase of each
mode on a coarse grid, and the response on their splines). lisatools has both as well: ``sources.bbh`` has the
direct one, which its fits use, and ``globalfit/stock/erebor/wrappers.py`` has a newer copy of the builder and
of the adapter for the other. For one merger (1.2e6 and 8e5 solar masses, four days) the on-the-fly signal
agrees with the direct one of lisatools to a mismatch of 1e-10. The direct one of this module assumes a time
grid that phentax 0.1.1 no longer returns, and raises an error there.
*Proposal:* one entry in ``lisatools.sources.bbh`` with the response as an option (``"direct"`` or
``"on_the_fly"``), one order of the parameters, any output domain, batches and GPU arrays, usable without a
global fit. The builders and adapters move there from ``globalfit``. This module then keeps its names and
forwards them, with a deprecation warning, and ``MBHTDIonFly`` stays in BBHx.
*To settle it:* agree with the maintainers of ``l2d-dev``, whose own merger block already uses the class of
lisatools. A few older settings files still import this module, on both branches. A test compares both
responses first. The order of the parameters in ``make_mbh_tdionfly_transform_container`` is not the one that
``MBHTDIonFlyWaveWrap`` expects; that ends with the merge.
*Open since July 2026.*

**The signal heterodyne for stellar-mass binaries on a GPU.**
The kernels ``sobbh_signal_het_*`` have a GPU version that was never run, and no class of the package
uses them (``cutils/sobbh_tdi_on_the_fly.cu``).
*To settle it:* run them against the CPU version, or remove them. *Open since June 2026.*

**The direct likelihood on a GPU does one binary after the other.**
OpenMP over the streams caused errors (``direct_like`` in ``cutils/Likelihood.cu``).
*To settle it:* measure whether it matters. *Open since November 2021.*
