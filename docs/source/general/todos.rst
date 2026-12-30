Open TODOs
==========

Things in BBHx that are known and not finished. This is a list for developers.

Each entry says where it is, what is known, what would settle it, and since when it is open. When you
add a TODO to the code, add it here too, and name this page in the comment. When one is settled,
remove both. Last reviewed: 30 December 2026.

Physics and accuracy
--------------------

**When does the merger arrive, at a fixed** ``t_ref`` **and another sky position?**
In the frequency-domain response the arrival does not follow the sky position as in the time-domain
response of lisatools (``BBHWaveformFD.__call__`` in ``waveformbuild.py``, ``response_modes`` in
``cutils/Response.cu``). Measured with the (2, 2) mode and equal arms: between two sky positions the
arrival moves by about minus two times the true difference of the light travel time to the Sun, where
plus one is expected. ``t_ref`` behaves more like a time at LISA. The suspected cause is that the orbital
delay ``phaseRdelay`` is applied twice, once in the transfer functions and once in the phase. The
transforms between the two frames are correct (``tests/test_frame_transform.py``). See also issue 27.
*To settle it:* decide what ``t_ref`` means, correct the delay, and add a test with two sky positions.
*Open since October 2026.*

**The orbital delay uses a circle, not the orbits in use.**
``Response.cu`` takes the position of LISA for the delay from an analytic circle in the ecliptic, and the
arms from the orbits that were given. The two agree only for orbits in ecliptic coordinates.
*To settle it:* take both from the orbits, together with the entry above. *Open since 2024.*

**Is link 12 the right normal vector for** ``n1`` **?**
``d_EvaluateGslr`` in ``cutils/Response.cu`` takes the direction of ``n1`` from link 12. This was never
checked.
*To settle it:* compare the response of each link with the time-domain response of lisatools, for the
same source and orbits. *Open since February 2024.*

**Is the amplitude of PhenomHM that of LALSimulation?**
``amp0`` in ``cutils/PhenomHMWaveform.cu`` carried the note "check if this is right units". The units are
right by reading: total mass in metres, times total mass in seconds, over the distance in metres. The
number was not compared.
*To settle it:* compare one amplitude with LALSimulation, as an optional test. *Open since 2019.*

**How large is the error of the 500 s at the ends of the orbits?**
``PhenomHMAmpPhase.__call__`` leaves out the frequencies that the signal passes within 500 s of the start
and the end of the orbits, with a linear interpolation (``waveforms/phenomhm.py``).
*To settle it:* vary the 500 s, watch the inner product, and write down the error. *Open since August 2024.*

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
