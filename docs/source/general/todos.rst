Open TODOs
==========

Things in BBHx that are known and not finished. This is a list for developers.

Each entry says where it is, what is known, what would settle it, and since when it is open. When you
add a TODO to the code, add it here too, and name this page in the comment. When one is settled,
remove both. Last reviewed: 30 December 2026.

Physics and accuracy
--------------------

**When is a template too loud at the end of the buffer?**
``HeterodynedLikelihood.get_ll`` rejects a template if the last frequency of the outer buffer still adds
more than 0.001 to an inner product (``likelihood.py``). The number is a guess, and the largest sum that
can be lost beyond the buffer is not known.
*To settle it:* relate the threshold to the length of the buffer. *Open since June 2025.*

**Does** ``NewHeterodynedLikelihood`` **take the noise or its inverse?**
Its GPU kernels multiply by ``psd`` ("inverse actually" in ``cutils/Likelihood.cu``), and lisatools passes
the inverse. The docstring says that it is the noise, and the inner product of the data with themselves
divides by it (``reference_d_d`` in ``likelihood.py``). One of the two is wrong. By reading, that gives the
log-likelihood a wrong offset, the same for all templates of a data set. Only a move of lisatools that no
fit uses calls this class.
*To settle it:* compare it with ``Likelihood`` on a GPU, and use ``psd`` in the same way in both places.
*Open since May 2025.*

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

**The signal heterodyne for stellar-mass binaries on a GPU.**
The kernels ``sobbh_signal_het_*`` have a GPU version that was never run, and no class of the package
uses them (``cutils/sobbh_tdi_on_the_fly.cu``).
*To settle it:* run them against the CPU version, or remove them. *Open since June 2026.*

**The direct likelihood on a GPU does one binary after the other.**
OpenMP over the streams caused errors (``direct_like`` in ``cutils/Likelihood.cu``).
*To settle it:* measure whether it matters. *Open since November 2021.*
