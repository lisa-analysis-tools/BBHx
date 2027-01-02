Stellar-Origin Black Hole Binaries
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

BBHx holds the SOBBH-specific parts of the LISA Analysis Tools stack: the native PN
source class ``SOBBHTDIonTheFly`` and the kernel group ``SOBBHComputationGroup``
(chunked-heterodyne and signal-heterodyne WDM likelihood kernels). Both are compiled into
``bbhx_backend_<flavor>.cbbhx`` and exposed as ``SOBBHTDIonTheFlyWrap`` /
``SOBBHComputationGroupWrap`` on every BBHx backend. The generic response and WDM
machinery stays in LISA Analysis Tools. Its SOBBH front end
``lisatools.response.tdionfly.SOBBHTDIonTheFly`` runs on a ``bbhx_<flavor>`` backend.

The 11-parameter SOBBH vector of the native kernel is
``(m1, m2, s1, s2, distance, f_low, phi_c, inc, psi, lam, beta)``:

- masses in solar masses;
- distance in parsecs;
- ``f_low`` (Hz) and ``phi_c`` (rad) defined at the reference time ``t_ref``.

See :doc:`conventions` for the units and parameter order of the other classes.

Time-domain TDI on the fly
***************************

:class:`~bbhx.sobbhtdionfly.SOBBHTDIonFly` takes the PN amplitude and phase from
:class:`lisatools.sources.sobbh.waveform.SOBBHWaveform` (distance in Gpc). It passes
them through the LISA Analysis Tools time-domain TDI-on-the-fly response, in the same
way :class:`~bbhx.mbhtdionfly.MBHTDIonFly` does for MBHs.

.. autoclass:: bbhx.sobbhtdionfly.SOBBHTDIonFly
    :members:
    :show-inheritance:
    :inherited-members:

Chunked-heterodyne WDM likelihood
**********************************

:class:`~bbhx.sobbhcomps.SOBBHWDMComputations` only sets the SOBBH routing constants:

- backend family ``bbhx``;
- wrap ``SOBBHComputationGroupWrap``;
- kernel prefix ``sobbh_wdm_het``;
- 11 parameters, with ``f_low`` at index 5.

The constructor and the methods (``fill_global_wdm``, ``get_ll_wdm``,
``get_swap_ll_wdm``, ...) are those of
:class:`lisatools.chunked_het.WDMComputationsBase`. The GB counterpart is
``gbgpu.gbcomps.GBWDMComputations``.

.. autoclass:: bbhx.sobbhcomps.SOBBHWDMComputations
    :show-inheritance:

In JAX, with derivatives
************************

With ``force_backend="jax"`` the likelihood and the templates of
:class:`~bbhx.sobbhcomps.SOBBHWDMComputations` run in JAX, and there are two more methods:
``get_ll_grad_wdm``, the gradient of the log-likelihood by the eleven parameters, and
``hessian_wdm``, the matrix of second derivatives. Both come from automatic differentiation.

.. code-block:: python

    comp = SOBBHWDMComputations(grid, t_ref, orbits=orbits, tdi_config="2nd generation",
                                force_backend="jax")
    log_like = comp.get_ll_wdm(params, analysis)
    gradient = comp.get_ll_grad_wdm(params, analysis)      # (number of binaries, 11)

The page on JAX in the documentation of ``gbgpu`` has a whole example. It is for galactic binaries,
and the methods are the same.

The phase of such a binary is a difference of millions of radians. So the two backends agree to about
1e-8 rad, and the inner products to 1e-7 of the norms, not to the last digits. The signal on the fly
(``lisatools.response.tdionfly.SOBBHTDIonTheFly``) works in JAX too. Everything else raises
``NotImplementedError`` when you use it, for example the F-statistic and the waveforms of massive
black holes. JAX is an optional package, and ``import bbhx`` does not load it.

.. automodule:: bbhx.jax.backend
    :members:
    :show-inheritance:

.. automodule:: bbhx.jax.wrappers
    :members: SOBBHTDIonTheFlyWrapJAX, SOBBHComputationGroupWrapJAX
    :show-inheritance:

.. autoclass:: bbhx.jax.sources.sobbh.JaxSOBBHSource
    :members:
    :show-inheritance:
