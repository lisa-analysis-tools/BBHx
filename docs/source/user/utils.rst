Utility Functions
~~~~~~~~~~~~~~~~~~~~~~~~~~

Interpolation Utilities
************************

.. autoclass:: bbhx.waveformbuild.TemplateInterpFD
    :members:
    :show-inheritance:
    :inherited-members:

.. autoclass:: gpubackendtools.interpolate.CubicSplineInterpolant
    :members:
    :show-inheritance:
    :inherited-members:

.. note::
   ``CubicSplineInterpolant`` is in ``gpubackendtools.interpolate`` since version 2.0. Before,
   it was in ``bbhx.utils.interpolate``.

Useful Transformation Functions
********************************

These transforms are useful when working with MBHBs. They map the sky position,
polarization and time between the SSB ecliptic frame and the LISA constellation frame,
and they generate the other probable LISA-frame sky modes during sampling. The inputs of
:func:`~bbhx.utils.transform.SSB_to_LISA` are SSB-ecliptic angles, so an ICRS sky must
be rotated to the ecliptic first (see :doc:`conventions`).

.. automodule:: bbhx.utils.transform
    :members:
    :show-inheritance:
    :inherited-members:

Constants are documented in :doc:`constants`.
